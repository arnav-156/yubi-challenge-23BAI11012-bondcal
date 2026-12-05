"""Held-out TEST slice report for a trained real-data model (reporting only, no decisions).

Usage: uv run python scripts/test_slices.py ARTIFACT_DIR OUT_JSON
Rebuilds the `full` profile's test split, prices it, and reports point error, coverage, width
and evidence grades by liquidity tier, trade type, OOD flag, callability, maturity, coupon and
within-bond time third, plus the rank correlation between interval width and realised error.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from bondcal.data.kaggle_loader import load_kaggle
from bondcal.data.splits import bond_grouped_split
from bondcal.data.validate import validate_frame
from bondcal.pricing.engine import PricingEngine
from bondcal.registry.artifacts import load_artifacts

PROFILE = tomllib.loads(Path("configs/full.toml").read_text(encoding="utf-8"))


def stats(m, y, pt, w, b):
    e = y[m] - pt[m]
    r = {
        "rows": int(m.sum()),
        "wmae": float(np.sum(w[m] * np.abs(e)) / w[m].sum()),
        "mae": float(np.abs(e).mean()),
    }
    for lv, (lo, hi) in b.items():
        k = round(lv * 100)
        r[f"cov{k}"] = float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])))
        r[f"width{k}"] = float(np.median(hi[m] - lo[m]))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


def main(art_dir: str, out: str) -> None:
    df, _ = validate_frame(load_kaggle(PROFILE["data"]["path"]), require_target=True)
    s = PROFILE["split"]
    test = bond_grouped_split(df, tuple(s["fractions"]), s["seed"])[2]
    eng = PricingEngine(load_artifacts(Path(art_dir)))
    res = eng.price_frame(test)
    ok = ~res["abstained"]
    y, w, pt = test["trade_price"].to_numpy(float), test["weight"].to_numpy(float), res["point"]
    b = res["bounds"]
    pos = (
        test.groupby("bond_id").cumcount().to_numpy()
        / test.groupby("bond_id")["bond_id"].transform("size").to_numpy()
    )
    tt = test["trade_type"].to_numpy()
    keys = {
        "tier": np.array(["T0", "T1", "T2", "T3"])[res["tier"]],
        "trade_type": np.select([tt == 3, tt == 2], ["buy", "sell"], "dealer"),
        "ood": np.array([bool(o) for o in res["ood_features"]]).astype(int),
        "callable": test["is_callable"].to_numpy().astype(int),
        "maturity_y": pd.cut(test["time_to_maturity"], [0, 2, 5, 10, 20, 100]).astype(str).to_numpy(),
        "coupon_pct": pd.cut(test["current_coupon"], [-1, 3, 5, 7, 9, 30]).astype(str).to_numpy(),
        "time_third_within_bond": np.minimum((pos * 3).astype(int), 2),
        "evidence": np.array([str(g) for g in res["evidence"]]),
    }
    slices = {
        k: {str(g): stats(ok & (v == g), y, pt, w, b) for g in sorted(set(v.tolist()))}
        for k, v in keys.items()
    }
    width = b[0.8][1] - b[0.8][0]
    rk = lambda a: pd.Series(a[ok]).rank().to_numpy()  # noqa: E731
    report = {
        "model_version": eng.version,
        "all": stats(ok, y, pt, w, b),
        "abstained": int((~ok).sum()),
        "spearman_width80_abs_error": float(np.corrcoef(rk(width), rk(np.abs(y - pt)))[0, 1]),
        "slices": slices,
    }
    Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("model_version", "all", "spearman_width80_abs_error")}))
    for k, v in slices.items():
        for g, r in v.items():
            print(f"{k:24s} {g:14s} {r}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
