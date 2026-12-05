import math

import numpy as np
import pandas as pd
import pytest

from bondcal.contracts.rows import CANONICAL_COLS
from bondcal.data.splits import bond_grouped_split
from bondcal.data.validate import validate_frame
from bondcal.errors import ValidationFailed
from bondcal.features.builder import build_features
from bondcal.features.names import FEATURE_INDEX as F
from bondcal.features.tiers import assign_tiers, fit_tier_cuts


def _row(**kw):
    row = dict.fromkeys(CANONICAL_COLS, np.nan)
    row.update(
        bond_id="B",
        trade_price=100.0,
        weight=1.0,
        current_coupon=5.0,
        time_to_maturity=5.0,
        is_callable=0,
        reporting_delay=10.0,
        trade_size=1e5,
        trade_type=3,
        curve_based_price=99.0,
    )
    row.update(kw)
    return row


def hand_row():
    return _row(
        received_time_diff_last1=100.0,
        trade_price_last1=100.5,
        trade_size_last1=2e5,
        trade_type_last1=2,
        curve_based_price_last1=99.5,
        received_time_diff_last2=300.0,
        trade_price_last2=99.0,
        trade_size_last2=1e5,
        trade_type_last2=3,
        curve_based_price_last2=99.5,
    )


def test_hand_computed_features():
    tau = 200.0
    X = build_features(pd.DataFrame([hand_row()]), tau)[0].astype(float)
    assert X[F["res_1"]] == pytest.approx(1.0)
    assert X[F["res_2"]] == pytest.approx(-0.5)
    assert math.isnan(X[F["res_3"]])
    w2 = math.exp(-(300 - 100) / tau)
    assert X[F["res_decay"]] == pytest.approx((1.0 - 0.5 * w2) / (1 + w2), rel=1e-6)
    assert X[F["res_mean"]] == pytest.approx(0.25)
    assert X[F["res_std"]] == pytest.approx(0.75)
    assert X[F["n_hist"]] == 2
    assert X[F["log_dt_last"]] == pytest.approx(math.log1p(100.0))
    assert X[F["mean_log_gap"]] == pytest.approx((math.log1p(100) + math.log1p(200)) / 2, rel=1e-6)
    assert X[F["ref_move"]] == pytest.approx(-0.5)
    assert X[F["last_vs_ref"]] == pytest.approx(1.5)
    assert X[F["side_sign"]] == 1 and X[F["tt_buy"]] == 1 and X[F["last_side"]] == -1
    assert X[F["hist_frac_buy"]] == pytest.approx(0.5)
    assert X.dtype == np.float64  # cast above; builder itself returns float32


def test_no_history_row_is_t0_and_finite_or_nan():
    X = build_features(pd.DataFrame([_row()]), 100.0)
    assert X.dtype == np.float32
    assert not np.isinf(X).any()
    assert X[0, F["n_hist"]] == 0
    assert assign_tiers(X, [1.0, 2.0])[0] == 0


def test_tiers_tertiles():
    rows = [
        _row(
            received_time_diff_last1=float(d),
            trade_price_last1=99.0,
            trade_size_last1=1e5,
            trade_type_last1=4,
            curve_based_price_last1=99.0,
        )
        for d in range(1, 301)
    ]
    X = build_features(pd.DataFrame(rows), 100.0)
    cuts = fit_tier_cuts(X)
    counts = np.bincount(assign_tiers(X, cuts), minlength=4)
    assert counts[0] == 0 and all(abs(c - 100) <= 1 for c in counts[1:])


def test_validate_rejects_bad_rows_with_reasons():
    rows = [
        hand_row(),
        _row(time_to_maturity=-1.0),
        _row(trade_type=9),
        _row(
            received_time_diff_last2=10.0,
            trade_price_last2=99.0,
            trade_size_last2=1e5,
            trade_type_last2=3,
            curve_based_price_last2=99.0,
        ),  # gap: slot 2 without slot 1
        {**hand_row(), "received_time_diff_last2": 50.0},
    ]  # out of order
    df = pd.DataFrame(rows)
    df["unknown_column"] = 1
    valid, rejects = validate_frame(df, require_target=True)
    assert len(valid) == 1 and "unknown_column" not in valid.columns
    reasons = list(rejects["reason"])
    assert reasons[0].startswith("time_to_maturity")
    assert reasons[1].startswith("trade_type")
    assert "gap" in reasons[2] and "ordered" in reasons[3]


def test_validate_missing_required_column():
    with pytest.raises(ValidationFailed):
        validate_frame(pd.DataFrame([{"bond_id": "x"}]))


def test_bond_grouped_split_disjoint_and_deterministic(tiny_df):
    a = bond_grouped_split(tiny_df, (0.6, 0.2, 0.2), seed=1)
    b = bond_grouped_split(tiny_df, (0.6, 0.2, 0.2), seed=1)
    ids = [set(p["bond_id"]) for p in a]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(p) for p in a) == len(tiny_df)
    assert all(x.equals(y) for x, y in zip(a, b, strict=True))


def test_kaggle_loader_maps_schema(tmp_path, tiny_df):
    from bondcal.data.kaggle_loader import load_kaggle

    raw = tiny_df.drop(columns=["ts", "fair_price"]).head(200).copy()
    raw.insert(0, "id", range(len(raw)))
    raw["bond_id"] = raw["bond_id"].str.slice(5).astype(int)  # Kaggle bond_id is numeric
    raw["some_new_column"] = "x"
    path = tmp_path / "train.csv"
    raw.to_csv(path, index=False)
    df = load_kaggle(path)
    assert "id" not in df.columns and "some_new_column" not in df.columns
    assert df["bond_id"].str.startswith("K-").all()
    valid, rejects = validate_frame(df, require_target=True)
    assert len(valid) == 200 and len(rejects) == 0
