"""BLUEPRINT 11.2: the headline invariant suite."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil

import numpy as np
import pytest

from bondcal.conformal.aci import aci_step
from bondcal.conformal.mondrian import MondrianCalibrator
from bondcal.contracts.api import PriceRequest
from bondcal.contracts.rows import HIDDEN_COLS, ID_COL
from bondcal.errors import ArtifactTampered, ModelNotReady
from bondcal.evaluation.report import evaluate
from bondcal.features.builder import build_features
from bondcal.features.names import FEATURE_NAMES
from bondcal.pipeline import train_and_calibrate
from bondcal.pricing.engine import PricingEngine, requests_to_frame, row_to_request_dict
from bondcal.registry.artifacts import load_artifacts
from tests.conftest import SAMPLE_REQUEST, TINY_PARAMS

pytestmark = pytest.mark.invariant


@pytest.fixture(scope="module")
def priced(engine, splits):
    return engine.price_frame(splits["test"]), splits["test"]["trade_price"].to_numpy()


def test_1_coverage_per_tier_and_level(engine, splits):
    """Same acceptance band as run-all: binomial or bond-bootstrap variance, plus calibration (D35)."""
    metrics, _ = evaluate(engine, splits["test"])
    bad = [
        f"{r['tier']}@{r['level']}: {r['coverage']} not in {r['band']}"
        for r in metrics["intervals"]
        if not r["within_band"]
    ]
    assert not bad, bad


def test_2_order_for_all_non_abstained(priced):
    res, _ = priced
    ok = ~res["abstained"]
    p = res["point"][ok]
    (l80, u80), (l95, u95) = [(a[ok], b[ok]) for a, b in (res["bounds"][0.8], res["bounds"][0.95])]
    assert ((l95 <= l80) & (l80 <= p) & (p <= u80) & (u80 <= u95)).all()


def test_3_positive_and_finite_or_abstained_with_reason(priced):
    res, _ = priced
    ok = ~res["abstained"]
    vals = np.c_[res["point"], *res["bounds"][0.8], *res["bounds"][0.95]]
    assert np.isfinite(vals[ok]).all() and (vals[ok] > 0).all()
    assert all(r is not None for r in res["abstain_reason"][~ok])


def test_4a_feature_builder_is_pure(splits, engine):
    df = splits["test"].head(300).reset_index(drop=True)
    base = build_features(df, engine.tau)[:100]
    mutated = df.copy()
    rng = np.random.default_rng(0)
    for col in ["trade_price_last1", "curve_based_price", "received_time_diff_last1", "trade_size"]:
        mutated.loc[100:, col] = rng.uniform(1, 200, len(mutated) - 100)
    np.testing.assert_array_equal(build_features(mutated, engine.tau)[:100], base)
    np.testing.assert_array_equal(build_features(df.iloc[:100], engine.tau), base)


def test_4b_hidden_columns_never_reach_features(splits, engine):
    assert not set(HIDDEN_COLS) & set(FEATURE_NAMES)
    df = splits["test"].head(200)
    shuffled = df.copy()
    shuffled["ts"] = -shuffled["ts"]
    shuffled["fair_price"] = 1.0
    np.testing.assert_array_equal(build_features(shuffled, engine.tau), build_features(df, engine.tau))
    np.testing.assert_array_equal(
        build_features(df.drop(columns=HIDDEN_COLS), engine.tau), build_features(df, engine.tau)
    )


def test_4c_calib_and_test_bonds_disjoint_from_train(splits):
    tr = set(splits["train"][ID_COL])
    assert not tr & set(splits["calib"][ID_COL])
    assert not tr & set(splits["test"][ID_COL])
    with pytest.raises(ValueError, match="overlap"):
        train_and_calibrate(splits["train"], splits["train"].head(50), TINY_PARAMS, 200, {})


def test_5_training_serving_parity(splits, engine):
    df = splits["test"].head(400)
    reqs, idx = [], []
    for i, (_, row) in enumerate(df.iterrows()):
        try:
            reqs.append(PriceRequest.model_validate(row_to_request_dict(row)))
            idx.append(i)
        except ValueError:
            pass
    assert len(idx) > 300
    X_api = build_features(requests_to_frame(reqs), engine.tau).astype(float)
    X_batch = build_features(df.iloc[idx], engine.tau).astype(float)
    assert np.array_equal(np.isnan(X_api), np.isnan(X_batch))
    assert np.nanmax(np.abs(X_api - X_batch)) < 1e-6
    p_api = engine.price_frame(requests_to_frame(reqs))["point"]
    p_batch = engine.price_frame(df.iloc[idx])["point"]
    np.testing.assert_allclose(p_api, p_batch, atol=1e-6)


def test_6_determinism_training_and_metrics(splits, artifact_dir, tmp_path):
    again = train_and_calibrate(
        splits["train"], splits["calib"], TINY_PARAMS, 200, {"tiny": True}, out_dir=tmp_path / "again"
    )
    first = json.loads((artifact_dir / "card.json").read_text())
    assert again.card["artifact_sha256"] == first["artifact_sha256"]
    m1, _ = evaluate(PricingEngine(load_artifacts(artifact_dir)), splits["test"])
    m2, _ = evaluate(PricingEngine(load_artifacts(tmp_path / "again")), splits["test"])
    h = lambda m: hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()  # noqa: E731
    assert h(m1) == h(m2)


def test_6_determinism_same_request_same_response(make_client):
    c = make_client(adaptive=False)
    a, b = c.post("/v1/price", json=SAMPLE_REQUEST).json(), c.post("/v1/price", json=SAMPLE_REQUEST).json()
    for body in (a, b):
        body.pop("request_id"), body.pop("latency_ms")
    assert a == b


def test_7_batch_independence(engine, splits):
    df = splits["test"].head(200).reset_index(drop=True)
    alone = np.array([engine.price_frame(df.iloc[[i]])["point"][0] for i in range(25)])
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(len(df))
        res = engine.price_frame(df.iloc[perm])
        back = res["point"][np.argsort(perm)][:25]
        np.testing.assert_array_equal(alone, back)


def test_8_tampered_artifact_refused(artifact_dir, tmp_path, make_client):
    bad = tmp_path / "tampered"
    shutil.copytree(artifact_dir, bad)
    model = next(bad.glob("model_q*.txt"))
    model.write_text(model.read_text().replace("learning_rate", "learning_rate ", 1))
    with pytest.raises(ArtifactTampered):
        load_artifacts(bad)
    card_only = tmp_path / "card_tampered"
    shutil.copytree(artifact_dir, card_only)
    card = json.loads((card_only / "card.json").read_text())
    card["tau"] *= 2  # changes features without touching any hashed file
    (card_only / "card.json").write_text(json.dumps(card))
    with pytest.raises(ArtifactTampered):
        load_artifacts(card_only)
    stale = tmp_path / "stale_features"
    shutil.copytree(artifact_dir, stale)
    card = json.loads((stale / "card.json").read_text())
    card["feature_names"] = card["feature_names"][:-1]  # a model from an older feature set
    (stale / "card.json").write_text(json.dumps(card))
    with pytest.raises(ModelNotReady, match="feature set"):
        load_artifacts(stale)
    c = make_client(art=bad)
    assert c.get("/ready").status_code == 503
    assert c.get("/health").status_code == 200
    r = c.post("/v1/price", json=SAMPLE_REQUEST)
    assert r.status_code == 503 and r.json()["type"].endswith("model-not-ready")


def test_9_empty_history_is_t0_with_valid_intervals(engine):
    req = copy.deepcopy(SAMPLE_REQUEST)
    req["history"] = []
    body = engine.price_requests([PriceRequest.model_validate(req)])[0]
    assert body["liquidity_tier"] == "T0" and not body["flags"]["abstained"]
    (i80, i95) = body["intervals"]
    assert i95["lower"] <= i80["lower"] <= body["point_price"] <= i80["upper"] <= i95["upper"]


def test_9_small_tier_merged_and_flagged(engine, splits):
    from bondcal.pipeline import fit_calibrator, residual_target

    calib = splits["calib"]
    n_t0 = int((build_features(calib, engine.tau)[:, FEATURE_NAMES.index("n_hist")] == 0).sum())
    cal, _ = fit_calibrator(
        engine.art.boosters,
        build_features(calib, engine.tau),
        residual_target(calib),
        engine.cuts,
        min_n=n_t0 + 1,
    )  # T0 now under-filled -> its width cells are merged with neighbours
    assert all(cal.is_merged(c) for c in range(cal.width_edges.size + 1))
    art = copy.copy(engine.art)
    art.calibrator = cal
    req = copy.deepcopy(SAMPLE_REQUEST)
    req["history"] = []
    body = PricingEngine(art).price_requests([PriceRequest.model_validate(req)])[0]
    assert body["flags"]["tier_merged"] and not body["flags"]["abstained"]


def test_9_too_little_calibration_abstains(engine, splits):
    tiny = splits["calib"].head(12)  # n = 12 < ceil(1/0.05) = 20
    X = build_features(tiny, engine.tau)
    from bondcal.pipeline import fit_calibrator, residual_target

    cal, _ = fit_calibrator(engine.art.boosters, X, residual_target(tiny), engine.cuts, min_n=200)
    art = copy.copy(engine.art)
    art.calibrator = cal
    small = PricingEngine(art)
    res = small.price_frame(splits["test"].head(50))
    assert res["abstained"].all()
    assert set(res["abstain_reason"]) == {"insufficient_calibration"}
    req = PriceRequest.model_validate(SAMPLE_REQUEST)
    body = small.price_requests([req])[0]
    assert body["point_price"] is None and body["intervals"] is None and body["flags"]["abstained"]


@pytest.mark.parametrize(
    "path,value",
    [
        (("bond", "current_coupon"), float("nan")),
        (("bond", "time_to_maturity"), -1.0),
        (("trade", "trade_size"), 0.0),
        (("reference", "curve_based_price"), 1e9),
        (("bond", "time_to_maturity"), float("inf")),
        (("trade", "trade_type"), "swap"),
        (("history", 0, "seconds_ago"), -5.0),
    ],
)
def test_10_bad_inputs_are_422_with_location(make_client, path, value):
    c = make_client()
    req = copy.deepcopy(SAMPLE_REQUEST)
    node = req
    for p in path[:-1]:
        node = node[p]
    node[path[-1]] = value
    r = c.post("/v1/price", content=json.dumps(req), headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["status"] == 422 and any(tuple(e["loc"][: len(path)]) == path for e in body["errors"])


def test_11_aci_recovers_coverage_after_shift_where_static_does_not():
    """Score stream whose scale jumps x1.6 mid-way; calibration on the pre-shift distribution.

    (With a jump so large that the needed quantile exceeds the largest calibration score, the
    alpha_t floor of 1e-4 limits recovery: that regime is the coverage alert's job - recalibrate.)"""
    rng = np.random.default_rng(3)
    n_cal, n_stream, lv = 3000, 20000, 0.95
    y_cal = rng.normal(size=n_cal)
    zeros = np.zeros(n_cal)
    cal = MondrianCalibrator.fit({lv: (zeros, zeros)}, y_cal, np.ones(n_cal, dtype=int), min_n=10)
    scale = np.where(np.arange(n_stream) < n_stream // 4, 1.0, 1.6)
    y = rng.normal(size=n_stream) * scale
    q_static = cal.q_hat(lv, 1)
    static = np.abs(y) <= q_static
    alpha, aci = 1 - lv, np.empty(n_stream, bool)
    for i in range(n_stream):
        aci[i] = np.abs(y[i]) <= cal.q_hat(lv, 1, alpha)
        alpha = aci_step(alpha, 1 - lv, bool(aci[i]), gamma=0.005)
    final = slice(-5000, None)
    assert abs(aci[final].mean() - lv) <= 0.03
    assert static[final].mean() < aci[final].mean() - 0.05
