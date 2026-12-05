"""One model-development experiment on the real Kaggle data, scored on a VALIDATION split.

Usage: uv run python scripts/experiment.py NAME [model_key=value ...]
  e.g. uv run python scripts/experiment.py E3_leaves127 num_leaves=127

Splits (bond-grouped, fixed seeds):
- outer: exactly the `full` profile split (0.6/0.2/0.2, seed 42) -> train | calib | TEST.
  TEST is dropped here and never read during development.
- inner: train -> train_e (80%) | val (20%) bonds, seed 1. Models fit on train_e, conformal
  calibration on calib, every metric on val.
Appends one JSON line per run to reports/kaggle/experiments.jsonl.
"""

from __future__ import annotations

import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from bondcal.data.kaggle_loader import load_kaggle
from bondcal.data.splits import bond_grouped_split
from bondcal.data.validate import validate_frame
from bondcal.evaluation.report import evaluate
from bondcal.pipeline import train_and_calibrate
from bondcal.pricing.engine import PricingEngine

PROFILE = tomllib.loads(Path("configs/full.toml").read_text(encoding="utf-8"))


def parse(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def summary(m: dict) -> dict:
    p = m["point"]
    out = {
        "wmae": {g: p[g]["model"]["wmae"] for g in p if "model" in p[g]},
        "best_baseline_wmae": {g: p[g][p[g]["best_baseline"]]["wmae"] for g in p if "best_baseline" in p[g]},
        "best_baseline": p["all"]["best_baseline"],
        "lift_pct": {g: p[g]["lift_vs_best_baseline_wmae_pct"] for g in p if "best_baseline" in p[g]},
        "pinball_mean": round(sum(m["pinball_residual"].values()) / len(m["pinball_residual"]), 6),
        "coverage": {f"{r['tier']}@{r['level']}": r["coverage"] for r in m["intervals"]},
        "within_band": all(r["within_band"] for r in m["intervals"]),
        "median_width": {f"{r['tier']}@{r['level']}": r["median_width"] for r in m["intervals"]},
        "winkler": {f"{r['tier']}@{r['level']}": r["winkler"] for r in m["intervals"] if r["tier"] == "all"},
        "crossing_rate": m["crossing_rate"],
        "ood_rate": m["ood_rate"],
        "tier_counts": m["tier_counts"],
    }
    return out


def main(name: str, overrides: list[str]) -> None:
    params = {**PROFILE["model"], **{k: parse(v) for k, v in (o.split("=", 1) for o in overrides)}}
    # const=<column>: hold an input column at 0 everywhere (a constant feature is never split on,
    # so this measures the model without it); e.g. const=reporting_delay
    const = params.pop("const", None)
    t0 = time.perf_counter()
    df, rejects = validate_frame(load_kaggle(PROFILE["data"]["path"]), require_target=True)
    s = PROFILE["split"]
    train, calib, _test = bond_grouped_split(df, tuple(s["fractions"]), s["seed"])
    del _test  # never used in development
    if const:
        train, calib = (d.assign(**{const: 0.0}) for d in (train, calib))
    train_e, val = bond_grouped_split(train, (0.8, 0.2), seed=1)
    art = train_and_calibrate(
        train_e, calib, params, PROFILE["calibration"]["min_n"], config={"experiment": name}
    )
    t_fit = time.perf_counter() - t0
    metrics, cache = evaluate(PricingEngine(art), val)
    # validation predictions (gitignored) for paired bond-bootstrap comparison: scripts/compare.py
    res, preds = cache["res"], Path("data/kaggle/experiments")
    preds.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        preds / f"{name}.npz",
        bond=val["bond_id"].to_numpy(dtype=str),
        y=cache["y"],
        w=val["weight"].to_numpy(dtype=float),
        tier=res["tier"],
        point=res["point"],
        **{
            f"{s}{round(lv * 100)}": res["bounds"][lv][j]
            for lv in res["bounds"]
            for j, s in ((0, "lo"), (1, "hi"))
        },
    )
    rec = {
        "name": name,
        "overrides": overrides,
        "params": params,
        "rows": {"train_e": len(train_e), "calib": len(calib), "val": len(val), "rejected": len(rejects)},
        "best_iterations": [b.current_iteration() for b in art.boosters],
        "fit_seconds": round(t_fit, 1),
        **summary(metrics),
    }
    dest = Path("reports/kaggle")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "experiments.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        json.dumps(
            {
                k: rec[k]
                for k in (
                    "name",
                    "wmae",
                    "best_baseline",
                    "lift_pct",
                    "pinball_mean",
                    "within_band",
                    "best_iterations",
                    "fit_seconds",
                )
            },
            indent=1,
        )
    )
    print(json.dumps({"coverage": rec["coverage"], "median_width": rec["median_width"]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
