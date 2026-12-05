"""bondcal CLI: run-all (offline pipeline), predict (CSV in/out), serve, generate, db-prune."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bondcal.config import Settings, load_profile
from bondcal.contracts.rows import TARGET_COL, WEIGHT_COL
from bondcal.logging import configure_logging, get_logger

log = get_logger("cli")


def _load_data(profile: dict, data_path: str | None) -> pd.DataFrame:
    from bondcal.data.kaggle_loader import load_kaggle, load_rows
    from bondcal.data.synthetic import SyntheticConfig, generate

    d = profile["data"]
    if data_path:
        return load_kaggle(data_path) if "kaggle" in str(data_path).lower() else load_rows(data_path)
    if d["source"] == "synthetic":
        keys = ("n_bonds", "n_trades", "horizon_days", "seed")
        return generate(SyntheticConfig(**{k: d[k] for k in keys if k in d}))
    path = Path(d["path"])
    if not path.exists():
        sys.exit(f"Kaggle data not found at {path}. See data/README.md (profile 'sample' needs no download).")
    return load_kaggle(path)


def run_all(args: argparse.Namespace) -> int:
    from bondcal.data.splits import bond_grouped_split
    from bondcal.data.validate import validate_frame
    from bondcal.evaluation.report import drift_study, evaluate, runtime_invariants, write_reports
    from bondcal.pipeline import train_and_calibrate
    from bondcal.pricing.engine import PricingEngine
    from bondcal.registry.artifacts import load_artifacts, write_card

    settings = Settings()
    t0 = time.perf_counter()
    profile = load_profile(args.profile)
    reports = Path(args.reports or settings.reports_dir)
    art_dir = Path(args.artifacts or settings.artifact_dir)
    reports.mkdir(parents=True, exist_ok=True)

    raw = _load_data(profile, args.data)
    df, rejects = validate_frame(raw, require_target=True)
    if len(rejects):
        rejects.to_csv(reports / "rejects.csv", index=False)
    log.info("data: %d rows valid, %d rejected", len(df), len(rejects))
    split_cfg = profile["split"]
    train, calib, test = bond_grouped_split(df, tuple(split_cfg["fractions"]), split_cfg["seed"])
    t_data = time.perf_counter()

    art = train_and_calibrate(
        train,
        calib,
        profile["model"],
        profile["calibration"]["min_n"],
        config=profile,
        out_dir=art_dir,
    )
    engine = PricingEngine(load_artifacts(art_dir))  # serve exactly what was written and hashed
    t_train = time.perf_counter()
    log.info("model %s trained", art.version)

    metrics, cache = evaluate(engine, test)
    metrics["model_version"] = engine.version
    metrics["profile"] = args.profile
    metrics["data"] = {
        "rows": len(df),
        "rejected": len(rejects),
        "train_rows": len(train),
        "calib_rows": len(calib),
        "test_rows": len(test),
        "calib_tier_counts": engine.card["calib_tier_counts"],
        "calib_groups": engine.card["calib_groups"],
    }

    drift = None
    dcfg = profile.get("drift", {})
    if dcfg.get("enabled") and "ts" in df.columns:
        params = {**profile["model"], "n_estimators": dcfg.get("n_estimators", 150)}

        def train_fn(tr: pd.DataFrame, ca: pd.DataFrame) -> PricingEngine:
            return PricingEngine(
                train_and_calibrate(tr, ca, params, profile["calibration"]["min_n"], profile)
            )

        drift = drift_study(
            df,
            train_fn,
            dcfg["gamma"],
            dcfg["window"],
            dcfg["final_window"],
            0.7,
            profile["data"]["horizon_days"],
        )
    t_eval = time.perf_counter()

    invariants = runtime_invariants(
        engine, metrics, cache, {"train": train, "calib": calib, "test": test}, drift
    )
    write_reports(reports, metrics, invariants, drift)
    card = {**engine.card, "metrics": _card_metrics(metrics)}
    write_card(art_dir, card)
    t_end = time.perf_counter()
    run_info = {
        "seconds": {
            "data": round(t_data - t0, 2),
            "train_calibrate": round(t_train - t_data, 2),
            "evaluate_and_drift": round(t_eval - t_train, 2),
            "total": round(t_end - t0, 2),
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "model_version": engine.version,
    }
    (reports / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    _print_summary(metrics, invariants, run_info)
    return 0 if invariants["all_pass"] else 1


def _card_metrics(m: dict) -> dict:
    return {
        "wmae_model": m["point"]["all"]["model"]["wmae"],
        "best_baseline": m["point"]["all"]["best_baseline"],
        "lift_vs_best_baseline_wmae_pct": m["point"]["all"]["lift_vs_best_baseline_wmae_pct"],
        "coverage": {f"{r['tier']}@{r['level']}": r["coverage"] for r in m["intervals"]},
    }


def _print_summary(m: dict, inv: dict, info: dict) -> None:
    p = m["point"]["all"]
    print(f"\nmodel {m['model_version']}  test rows {m['n_test']}  ({m['n_test_bonds']} unseen bonds)")
    print(
        f"wMAE  model {p['model']['wmae']:.4f}  | "
        + "  ".join(
            f"{k} {p[k]['wmae']:.4f}"
            for k in (
                "last_trade",
                "reference",
                "reference_plus_last_residual",
                "reference_plus_decayed_residual",
            )
        )
    )
    print(f"lift vs best baseline ({p['best_baseline']}): {p['lift_vs_best_baseline_wmae_pct']:.2f}%")
    print("coverage (tier@level: empirical [band]):")
    for r in m["intervals"]:
        print(
            f"  {r['tier']:>3}@{r['level']}: {r['coverage']:.3f} [{r['band'][0]:.3f}, {r['band'][1]:.3f}]"
            f" n={r['n']} median width {r['median_width']:.3f}"
        )
    if "drift" in m:
        d = m["drift"]["levels"]["0.95"]
        print(
            f"drift 95%: static final window {d['static_final_window']:.3f}, ACI {d['aci_final_window']:.3f}"
        )
    print(
        "invariants: "
        + ", ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in inv.items() if isinstance(v, dict))
    )
    print(f"total {info['seconds']['total']}s -> {'ALL PASS' if inv['all_pass'] else 'INVARIANT FAILURE'}")


def predict(args: argparse.Namespace) -> int:
    from bondcal.data.kaggle_loader import load_rows
    from bondcal.data.validate import validate_frame
    from bondcal.evaluation.metrics import coverage, wmae
    from bondcal.features.tiers import TIER_LABELS
    from bondcal.pricing.engine import PricingEngine
    from bondcal.registry.artifacts import load_artifacts

    settings = Settings()
    engine = PricingEngine(load_artifacts(Path(args.artifacts or settings.artifact_dir)))
    df, rejects = validate_frame(load_rows(args.input))
    if len(rejects):
        print(f"{len(rejects)} rows rejected; see {args.output}.rejects.csv", file=sys.stderr)
        rejects.to_csv(f"{args.output}.rejects.csv", index=False)
    res = engine.price_frame(df)
    out = df[["bond_id"]].copy()
    out["point_price"] = res["point"]
    for lv in engine.levels:
        out[f"lower_{round(lv * 100)}"] = res["bounds"][lv][0]
        out[f"upper_{round(lv * 100)}"] = res["bounds"][lv][1]
    out["tier"] = [TIER_LABELS[t] for t in res["tier"]]
    out["ood"] = [bool(f) for f in res["ood_features"]]
    out["abstained"] = res["abstained"]
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} predictions to {args.output} (model {engine.version})")
    if TARGET_COL in df.columns and df[TARGET_COL].notna().all():
        y, ok = df[TARGET_COL].to_numpy(), ~res["abstained"]
        w = df[WEIGHT_COL].fillna(1.0).to_numpy()
        print(
            f"wMAE {wmae(y[ok], res['point'][ok], w[ok]):.4f}  "
            + "  ".join(
                f"coverage@{lv} {coverage(y[ok], res['bounds'][lv][0][ok], res['bounds'][lv][1][ok]):.3f}"
                for lv in engine.levels
            )
        )
    return 0


def generate_cmd(args: argparse.Namespace) -> int:
    from bondcal.data.synthetic import SyntheticConfig, generate

    df = generate(SyntheticConfig(n_bonds=args.n_bonds, n_trades=args.n_trades, seed=args.seed))
    if args.hide:
        df = df.drop(columns=["ts", "fair_price"])
    df.to_csv(args.output, index=False)
    print(f"wrote {len(df)} rows to {args.output}")
    return 0


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("bondcal.api.app:app", host=args.host, port=args.port, timeout_keep_alive=5)
    return 0


def db_prune(args: argparse.Namespace) -> int:
    from bondcal.storage.db import Database

    settings = Settings()
    n = Database(settings.db_path).prune_inputs(args.days or settings.retention_days)
    print(f"purged input_json from {n} requests")
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging(Settings().log_level)
    np.seterr(all="ignore")
    ap = argparse.ArgumentParser(prog="bondcal", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run-all", help="generate/load -> train -> calibrate -> evaluate -> report")
    p.add_argument("--profile", default="sample", help="sample | full | path/to/profile.toml")
    p.add_argument("--data", default=None, help="canonical or Kaggle CSV (overrides profile source)")
    p.add_argument("--reports", default=None)
    p.add_argument("--artifacts", default=None)
    p.set_defaults(fn=run_all)

    p = sub.add_parser("predict", help="price a canonical-schema CSV")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--artifacts", default=None)
    p.set_defaults(fn=predict)

    p = sub.add_parser("generate", help="write a synthetic dataset CSV")
    p.add_argument("--output", required=True)
    p.add_argument("--n-bonds", type=int, default=1500)
    p.add_argument("--n-trades", type=int, default=60000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hide", action="store_true", help="drop hidden ts/fair_price columns")
    p.set_defaults(fn=generate_cmd)

    p = sub.add_parser("serve", help="run the API with uvicorn")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=serve)

    p = sub.add_parser("db-prune", help="purge input_json older than the retention window")
    p.add_argument("--days", type=int, default=None)
    p.set_defaults(fn=db_prune)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
