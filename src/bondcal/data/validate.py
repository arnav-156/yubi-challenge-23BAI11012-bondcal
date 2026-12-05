"""Row-level validation of canonical-schema frames. Returns valid rows and a rejects report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondcal.contracts.rows import (
    CANONICAL_COLS,
    HIDDEN_COLS,
    ID_COL,
    N_HIST,
    REQUIRED_COLS,
    TARGET_COL,
    WEIGHT_COL,
)
from bondcal.errors import ValidationFailed

VALID_TYPES = (2.0, 3.0, 4.0)


def _in(s: pd.Series, lo: float, hi: float, lo_open: bool = False) -> pd.Series:
    v = s.to_numpy(dtype=float)
    ok = np.isfinite(v) & (v <= hi) & ((v > lo) if lo_open else (v >= lo))
    return pd.Series(ok, index=s.index)


def validate_frame(df: pd.DataFrame, require_target: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate rows. Unknown columns are dropped; missing optional columns are added as NaN.

    Raises ValidationFailed if required columns are missing. Returns (valid_df, rejects) where
    rejects has columns [row, bond_id, reason] (first failing rule per row).
    """
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if require_target and TARGET_COL not in df.columns:
        missing.append(TARGET_COL)
    if missing:
        raise ValidationFailed([{"loc": ["columns", c], "msg": "required column missing"} for c in missing])

    out = df[[c for c in df.columns if c in CANONICAL_COLS or c in HIDDEN_COLS]].copy()
    for c in CANONICAL_COLS:
        if c not in out.columns:
            out[c] = np.nan
    if out[WEIGHT_COL].isna().all():
        out[WEIGHT_COL] = 1.0
    out[ID_COL] = out[ID_COL].fillna("").astype(str)  # pandas 3 keeps NaN through astype(str)
    out["reporting_delay"] = out["reporting_delay"].fillna(0.0)
    out["is_callable"] = out["is_callable"].fillna(0)

    rules: list[tuple[str, pd.Series]] = [
        ("current_coupon out of [0,30]", _in(out["current_coupon"], 0, 30)),
        ("time_to_maturity out of (0,100]", _in(out["time_to_maturity"], 0, 100, lo_open=True)),
        ("is_callable not 0/1", out["is_callable"].astype(float).isin([0.0, 1.0])),
        ("reporting_delay negative or non-finite", _in(out["reporting_delay"], 0, 1e10)),
        ("trade_size not > 0", _in(out["trade_size"], 0, 1e10, lo_open=True)),
        ("trade_type not in {2,3,4}", out["trade_type"].astype(float).isin(VALID_TYPES)),
        ("curve_based_price out of (0,300]", _in(out["curve_based_price"], 0, 300, lo_open=True)),
    ]
    if require_target:
        rules.append(("trade_price out of (0,300]", _in(out[TARGET_COL], 0, 300, lo_open=True)))
        rules.append(("weight not > 0", _in(out[WEIGHT_COL], 0, 1e6, lo_open=True)))

    prev_present = pd.Series(True, index=out.index)
    prev_dt = pd.Series(0.0, index=out.index)
    for k in range(1, N_HIST + 1):
        dt = out[f"received_time_diff_last{k}"].astype(float)
        present = dt.notna()
        fields_ok = (
            _in(dt, 0, 1e10)
            & _in(out[f"trade_price_last{k}"], 0, 300, lo_open=True)
            & _in(out[f"curve_based_price_last{k}"], 0, 300, lo_open=True)
            & _in(out[f"trade_size_last{k}"], 0, 1e10, lo_open=True)
            & out[f"trade_type_last{k}"].astype(float).isin(VALID_TYPES)
        )
        others_nan = out[[f"trade_price_last{k}", f"curve_based_price_last{k}"]].isna().all(axis=1)
        rules.append((f"history slot {k} malformed", ~present & others_nan | present & fields_ok))
        rules.append((f"history gap before slot {k}", ~present | prev_present))
        rules.append((f"history not ordered at slot {k}", ~present | (dt >= prev_dt)))
        prev_present = present
        prev_dt = dt.where(present, prev_dt)

    reason = pd.Series(pd.NA, index=out.index, dtype="object")
    for name, ok in rules:
        reason = reason.mask(reason.isna() & ~ok.fillna(False).astype(bool), name)
    bad = reason.notna()
    rejects = pd.DataFrame(
        {
            "row": np.flatnonzero(bad.to_numpy()),
            "bond_id": out.loc[bad, ID_COL].to_numpy(),
            "reason": reason[bad].to_numpy(),
        }
    )
    valid = out.loc[~bad].reset_index(drop=True)
    num_cols = [c for c in valid.columns if c != ID_COL]
    valid[num_cols] = valid[num_cols].astype(float)
    return valid, rejects
