"""Data quality and distribution report for the Kaggle train.csv -> reports/kaggle/data_analysis.json.

Usage: uv run python scripts/analyze_kaggle.py [data/kaggle/raw/train.csv]
Read-only: the raw file is never modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bondcal.contracts.rows import N_HIST
from bondcal.data.kaggle_loader import load_kaggle
from bondcal.data.validate import validate_frame


def q(s: pd.Series) -> dict:
    s = s.dropna()
    return {k: round(float(v), 4) for k, v in s.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]).items()} | {
        "mean": round(float(s.mean()), 4)
    }


def main(path: str) -> None:
    raw = pd.read_csv(path)
    out: dict = {"file": path, "rows": len(raw), "columns": raw.shape[1]}
    out["duplicate_ids"] = int(raw["id"].duplicated().sum())
    out["duplicate_rows_excl_id"] = int(raw.drop(columns="id").duplicated().sum())
    out["missing_pct"] = {c: round(100 * float(v), 3) for c, v in raw.isna().mean().items() if v > 0}
    per_bond = raw.groupby("bond_id").size()
    out["bonds"] = int(per_bond.size)
    out["rows_per_bond"] = q(per_bond.astype(float))
    out["trade_type_share"] = {
        str(k): round(float(v), 4) for k, v in raw["trade_type"].value_counts(normalize=True).items()
    }
    out["is_callable_share"] = round(float(raw["is_callable"].mean()), 4)
    for c in (
        "trade_price",
        "curve_based_price",
        "weight",
        "trade_size",
        "time_to_maturity",
        "current_coupon",
        "reporting_delay",
        "received_time_diff_last1",
    ):
        out[f"dist_{c}"] = q(raw[c])
    resid = raw["trade_price"] - raw["curve_based_price"]
    out["dist_residual_vs_curve"] = q(resid)
    out["dist_residual_vs_last1"] = q(raw["trade_price"] - raw["trade_price_last1"])
    n_hist = sum(raw[f"received_time_diff_last{k}"].notna() for k in range(1, N_HIST + 1))
    out["history_length_share"] = {
        str(k): round(float(v), 4) for k, v in n_hist.value_counts(normalize=True).sort_index().items()
    }
    # MAE of naive predictors (weighted, as in the competition metric) - context for the baselines
    w = raw["weight"]
    for name, p in (
        ("curve", raw["curve_based_price"]),
        ("last1", raw["trade_price_last1"].fillna(raw["curve_based_price"])),
    ):
        out[f"naive_wmae_{name}"] = round(float((w * (raw["trade_price"] - p).abs()).sum() / w.sum()), 4)
    # Leakage probe: share of rows whose price reappears as another row's trade_price_last1 (same bond)
    key = raw[["bond_id", "trade_price"]].round(6).astype(str).agg("|".join, axis=1)
    key1 = raw[["bond_id", "trade_price_last1"]].round(6).astype(str).agg("|".join, axis=1)
    out["rows_whose_price_is_another_rows_last1_same_bond_pct"] = round(
        100 * float(key.isin(set(key1)).mean()), 2
    )

    valid, rejects = validate_frame(load_kaggle(path), require_target=True)
    out["validation"] = {
        "valid_rows": len(valid),
        "rejected_rows": len(rejects),
        "reject_reasons": {str(k): int(v) for k, v in rejects["reason"].value_counts().items()}
        if len(rejects)
        else {},
    }
    dest = Path("reports/kaggle")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "data_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main(sys.argv[1] if len(sys.argv) > 1 else "data/kaggle/raw/train.csv")
