"""Baseline audit of the adopted model on the VALIDATION split (test untouched).

Usage: uv run python scripts/audit_dev.py   (after scripts/cache_dev.py)
Writes reports/kaggle/audit.json: error distribution, slice table, feature importance,
uncertainty-vs-error relation, within-bond time stability, train/val gap, OOD.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bondcal.features.names import FEATURE_INDEX, FEATURE_NAMES
from bondcal.features.tiers import assign_tiers
from bondcal.models.quantile_gbm import MEDIAN_IDX
from bondcal.pricing.ood import ood_features
from bondcal.pricing.postprocess import sort_quantiles
from bondcal.registry.artifacts import load_artifacts

EXP = Path("data/kaggle/experiments")


def intervals(q, tiers, ood, cal):
    """Static Mondrian CQR bounds on the residual scale, as the engine computes them (any cell
    layout: tier, tier + OOD, or tier x width decile + OOD; additive or normalized scores)."""
    out, prev = {}, (q[:, MEDIAN_IDX], q[:, MEDIAN_IDX])
    cells = cal.cells(tiers, ood, q[:, 3] - q[:, 1])
    for lv, (i, j) in ((0.8, (1, 3)), (0.95, (0, 4))):
        qh = np.array([cal.q_hat(lv, c) for c in range(cal.group_of_tier.size)])[cells]
        qh = qh * cal.scale(q[:, i], q[:, j])
        lo, hi = np.minimum(q[:, i] - qh, prev[0]), np.maximum(q[:, j] + qh, prev[1])
        out[lv] = prev = (lo, hi)
    return out


def slice_stats(m, y, pt, w, b):
    e = y[m] - pt[m]
    r = {"rows": int(m.sum()), "wmae": float(np.sum(w[m] * np.abs(e)) / w[m].sum())}
    r["mae"], r["bias_median"] = float(np.mean(np.abs(e))), float(np.median(e))
    for lv in (0.8, 0.95):
        lo, hi = b[lv]
        r[f"cov{round(lv * 100)}"] = float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])))
        r[f"width{round(lv * 100)}"] = float(np.median(hi[m] - lo[m]))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


def main() -> None:
    art = load_artifacts(EXP / "dev_art")
    z = np.load(EXP / "dev_cache.npz")
    X, y, w = z["X_val"], z["y_val"], z["w_val"]
    q, _ = sort_quantiles(z["q_val"])
    pt = q[:, MEDIAN_IDX]
    tiers = assign_tiers(X, art.card["tier_cuts"])
    ood = np.array([bool(o) for o in ood_features(X, art.card["ood_ranges"])])
    b = intervals(q, tiers, ood, art.calibrator)
    err = y - pt
    f = lambda n: X[:, FEATURE_INDEX[n]]  # noqa: E731

    keys = {
        "tier": np.array(["T0", "T1", "T2", "T3"])[tiers],
        "maturity_y": pd.cut(f("time_to_maturity"), [0, 2, 5, 10, 20, 100]).astype(str),
        "coupon_pct": pd.cut(f("current_coupon"), [-1, 3, 5, 7, 9, 30]).astype(str),
        "callable": f("is_callable").astype(int).astype(str),
        "trade_type": np.select([f("tt_buy") == 1, f("tt_sell") == 1], ["buy", "sell"], "dealer"),
        "size": pd.cut(f("log_size"), np.log([1, 1e4, 1e5, 1e6, 1e7])).astype(str),
        "time_third_within_bond": np.minimum((z["pos_val"] * 3).astype(int), 2).astype(str),
        "ood": ood.astype(int).astype(str),
        "abs_ref_move_pts": pd.cut(np.abs(f("ref_move")), [-1, 0.05, 0.25, 1, 1e9]).astype(str),
        "hist_res_std": pd.qcut(f("res_std"), 4, duplicates="drop").astype(str),
    }
    slices = {
        k: {str(g): slice_stats(v == g, y, pt, w, b) for g in sorted(set(v))}
        for k, v in ((k, np.asarray(v).astype(str)) for k, v in keys.items())
    }

    # uncertainty vs realised error
    width80 = b[0.8][1] - b[0.8][0]
    rank = lambda a: pd.Series(a).rank().to_numpy()  # noqa: E731
    spearman = float(np.corrcoef(rank(width80), rank(np.abs(err)))[0, 1])
    dec = pd.qcut(width80, 10, labels=False, duplicates="drop")
    by_width = [slice_stats(dec == d, y, pt, w, b) for d in range(int(dec.max()) + 1)]
    order = np.argsort(width80, kind="stable")
    risk = {}
    for keep in (0.5, 0.8, 0.9, 0.95, 1.0):
        m = np.zeros(len(y), bool)
        m[order[: int(keep * len(y))]] = True
        risk[str(keep)] = slice_stats(m, y, pt, w, b)

    # importance: split gain (median booster) and mean |SHAP| on a fixed sample
    med = art.boosters[MEDIAN_IDX]
    gain = med.feature_importance("gain")
    idx = np.random.default_rng(0).choice(len(X), 3000, replace=False)
    shap = np.abs(np.asarray(med.predict(X[idx], pred_contrib=True))[:, :-1]).mean(axis=0)
    imp = sorted(
        (
            {"feature": n, "gain_share": gain[i] / gain.sum(), "mean_abs_shap": shap[i]}
            for i, n in enumerate(FEATURE_NAMES)
        ),
        key=lambda d: -d["mean_abs_shap"],
    )
    imp = [{k: round(v, 5) if isinstance(v, float) else v for k, v in d.items()} for d in imp]

    # error distribution
    a = np.abs(err)
    wsort = np.argsort(-w * a)
    dist = {
        "mean": float(err.mean()),
        "median": float(np.median(err)),
        "std": float(err.std()),
        "skew": float(pd.Series(err).skew()),
        "excess_kurtosis": float(pd.Series(err).kurt()),
        "abs_quantiles": {str(p): float(np.quantile(a, p)) for p in (0.5, 0.9, 0.99, 0.999)},
        "share_weighted_error_top1pct_rows": float((w * a)[wsort[: len(a) // 100]].sum() / (w * a).sum()),
    }
    # calib (also out-of-sample) vs val gap: generalization across bond sets
    qc, _ = sort_quantiles(z["q_cal"])
    gen = {
        "wmae_calib": float(np.sum(z["w_cal"] * np.abs(z["y_cal"] - qc[:, 2])) / z["w_cal"].sum()),
        "wmae_val": float(np.sum(w * a) / w.sum()),
    }
    rows_with_prev = z["pos_val"] > 0
    out = {
        "rows": len(y),
        "time_order_check_share_chained": float(z["chain_val"][rows_with_prev].mean()),
        "error_distribution": dist,
        "generalization": gen,
        "uncertainty_vs_error": {
            "spearman_width80_abs_error": spearman,
            "by_width80_decile": by_width,
            "risk_vs_kept_fraction_narrowest_first": risk,
        },
        "importance": imp,
        "slices": slices,
    }
    Path("reports/kaggle/audit.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(
        json.dumps(
            {k: out[k] for k in ("time_order_check_share_chained", "error_distribution", "generalization")},
            indent=1,
        )
    )
    print("spearman", round(spearman, 3))
    for d in by_width:
        print("wdec", d)
    for k, v in risk.items():
        print("keep", k, v)
    for d in imp[:15]:
        print(d)
    for k, v in slices.items():
        for g, s in v.items():
            print(f"{k:24s} {g:22s}", s)


if __name__ == "__main__":
    main()
