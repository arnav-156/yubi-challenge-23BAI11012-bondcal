"""Conformal calibration variants on the cached dev model, scored on the VALIDATION split.

Usage: uv run python scripts/uq_experiments.py   (after scripts/cache_dev.py)
The boosters are fixed; only the calibration step changes, so every variant keeps the split-
conformal finite-sample guarantee within its groups. Scored by coverage, width, interval (Winkler)
score and conditional coverage across slices the model never saw as groups. Writes
reports/kaggle/uq_experiments.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bondcal.conformal.cqr import conformal_quantile
from bondcal.features.names import FEATURE_INDEX
from bondcal.features.tiers import assign_tiers
from bondcal.pricing.postprocess import sort_quantiles
from bondcal.registry.artifacts import load_artifacts

EXP = Path("data/kaggle/experiments")
PAIRS = {0.8: (1, 3), 0.95: (0, 4)}


def groups_of(X, cuts, how, mat_edges=(5.0, 10.0)):
    t = assign_tiers(X, cuts)
    if how == "tier":
        return t
    if how == "none":
        return np.zeros(len(X), int)
    m = np.digitize(X[:, FEATURE_INDEX["time_to_maturity"]], mat_edges)
    return t * 10 + m  # tier x maturity bucket


def calibrate(q_cal, y_cal, g_cal, q_val, g_val, normalized, floor, gamma=1.0):
    """Returns {level: (lo, hi)} residual-scale bounds on val, containment and nesting applied."""
    out, prev = {}, (q_val[:, 2], q_val[:, 2])
    for lv, (i, j) in PAIRS.items():
        s = np.maximum(q_cal[:, i] - y_cal, y_cal - q_cal[:, j])
        sc_cal = np.maximum(q_cal[:, j] - q_cal[:, i], floor[lv]) ** gamma if normalized else 1.0
        sc_val = np.maximum(q_val[:, j] - q_val[:, i], floor[lv]) ** gamma if normalized else 1.0
        s = s / sc_cal
        qh = np.full(len(q_val), np.inf)
        for g in np.unique(g_val):
            cal = np.sort(s[g_cal == g])
            qh[g_val == g] = conformal_quantile(cal, 1 - lv)
        lo = np.minimum(q_val[:, i] - qh * sc_val, prev[0])
        hi = np.maximum(q_val[:, j] + qh * sc_val, prev[1])
        out[lv] = prev = (lo, hi)
    return out


def winkler_rows(y, lo, hi, a):
    return (hi - lo) + (2 / a) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def score(y, b, slices):
    r = {}
    for lv, (lo, hi) in b.items():
        k = round(lv * 100)
        hit = (y >= lo) & (y <= hi)
        r[f"cov{k}"] = float(hit.mean())
        r[f"width{k}"] = float(np.median(hi - lo))
        r[f"winkler{k}"] = float(winkler_rows(y, lo, hi, 1 - lv).mean())
        devs = {}
        for name, key in slices.items():
            for gname in np.unique(key):
                m = key == gname
                if m.sum() >= 1000:
                    devs[f"{name}={gname}"] = float(hit[m].mean() - lv)
        worst = min(devs, key=lambda d: devs[d])
        r[f"cond{k}_mean_abs_dev"] = float(np.mean(np.abs(list(devs.values()))))
        r[f"cond{k}_worst"] = [worst, round(devs[worst], 4)]
        r[f"cond{k}_slices"] = {d: round(v, 4) for d, v in devs.items()}
    return r


def paired_winkler(bonds, y, b0, b1, lv, reps=2000):
    """95% bond-bootstrap CI of mean Winkler(b1) - Winkler(b0)."""
    a = 1 - lv
    d = winkler_rows(y, *b1[lv], a) - winkler_rows(y, *b0[lv], a)
    _, inv = np.unique(bonds, return_inverse=True)
    sd, sn = np.bincount(inv, d), np.bincount(inv)
    c = np.random.default_rng(0).multinomial(sn.size, np.full(sn.size, 1 / sn.size), size=reps)
    return [round(float(x), 4) for x in np.quantile((c @ sd) / (c @ sn), [0.025, 0.975])]


def main() -> None:
    art = load_artifacts(EXP / "dev_art")
    cuts = art.card["tier_cuts"]
    z = np.load(EXP / "dev_cache.npz")
    Xc, Xv, yc, yv = z["X_cal"], z["X_val"], z["y_cal"], z["y_val"]
    qc, qv = sort_quantiles(z["q_cal"])[0], sort_quantiles(z["q_val"])[0]
    f = lambda n: Xv[:, FEATURE_INDEX[n]]  # noqa: E731
    w80 = qv[:, 3] - qv[:, 1]
    slices = {
        "tier": assign_tiers(Xv, cuts),
        "raw_width_decile": pd.qcut(w80, 10, labels=False),
        "maturity": np.digitize(f("time_to_maturity"), [2, 5, 10, 20]),
        "coupon": np.digitize(f("current_coupon"), [3, 5, 7, 9]),
        "type": np.select([f("tt_buy") == 1, f("tt_sell") == 1], [0, 1], 2),
        "callable": f("is_callable"),
        "ref_move": np.digitize(np.abs(f("ref_move")), [0.05, 0.25, 1.0]),
        "hist_std_q": pd.qcut(np.nan_to_num(f("res_std"), nan=9.0), 4, labels=False),
        "time_third": np.minimum((z["pos_val"] * 3).astype(int), 2),
    }
    floor = dict.fromkeys(PAIRS, 0.02)  # fixed, data-independent scale floor (price points)
    variants = {
        "U0_additive_tier (current)": ("tier", False),
        "U1_normalized_tier": ("tier", True),
        "U2_additive_tier_x_maturity": ("tierxmat", False),
        "U3_normalized_tier_x_maturity": ("tierxmat", True),
        "U4_normalized_single_group": ("none", True),
    }
    res, bounds = {}, {}
    for name, (how, norm) in variants.items():
        b = calibrate(qc, yc, groups_of(Xc, cuts, how), qv, groups_of(Xv, cuts, how), norm, floor)
        bounds[name], res[name] = b, score(yv, b, slices)
    base = "U0_additive_tier (current)"
    for name in variants:
        if name != base:
            res[name]["winkler_diff_vs_U0_ci95"] = {
                str(lv): paired_winkler(z["bond_val"], yv, bounds[base], bounds[name], lv) for lv in PAIRS
            }
    Path("reports/kaggle/uq_experiments.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, r in res.items():
        print(
            name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if "slices" not in k}
        )


if __name__ == "__main__":
    main()
