"""Evaluation on held-out bonds, calibration curve, drift study (static vs ACI), runtime
invariants, and report writing (metrics.json, invariants.json, PNGs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bondcal.conformal.aci import aci_step
from bondcal.conformal.cqr import conformal_quantile
from bondcal.contracts.api import PriceRequest
from bondcal.contracts.rows import HIDDEN_COLS, ID_COL, TARGET_COL, WEIGHT_COL
from bondcal.evaluation import plots
from bondcal.evaluation.metrics import (
    coverage,
    coverage_band,
    mae,
    pinball,
    r6,
    rmse,
    winkler,
    wmae,
)
from bondcal.features.builder import build_features
from bondcal.features.names import FEATURE_NAMES
from bondcal.features.tiers import TIER_LABELS
from bondcal.models.baselines import BASELINES
from bondcal.models.quantile_gbm import LEVEL_PAIRS, MEDIAN_IDX, QUANTILES
from bondcal.pricing.engine import PricingEngine, requests_to_frame, row_to_request_dict

MAX_ACI_ABSTAIN = 0.10  # invariant 11 must not pass by abstaining
CURVE_LEVELS = [round(x, 3) for x in np.arange(0.5, 0.976, 0.025)] + [0.99]


def _groups(tiers: np.ndarray) -> dict[str, np.ndarray]:
    g = {"all": np.ones(tiers.size, bool)}
    for t, label in enumerate(TIER_LABELS):
        if (tiers == t).any():
            g[label] = tiers == t
    return g


def evaluate(engine: PricingEngine, test: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (metrics, cache) for the held-out frame. cache holds arrays reused by invariants."""
    res = engine.price_frame(test)
    y = test[TARGET_COL].to_numpy(dtype=float)
    w = test[WEIGHT_COL].to_numpy(dtype=float)
    X = engine.features(test)
    tiers = res["tier"]
    ok = ~res["abstained"]
    groups = _groups(tiers)

    point: dict[str, Any] = {}
    preds = {"model": res["point"], **{k: f(test, X) for k, f in BASELINES.items()}}
    for g, m in groups.items():
        mm = m & ok
        point[g] = {"n": int(mm.sum())}
        if not mm.any():
            continue
        for name, p in preds.items():
            point[g][name] = {
                "wmae": r6(wmae(y[mm], p[mm], w[mm])),
                "mae": r6(mae(y[mm], p[mm])),
                "rmse": r6(rmse(y[mm], p[mm])),
            }
        best = min(BASELINES, key=lambda b: point[g][b]["wmae"])
        point[g]["best_baseline"] = best
        point[g]["lift_vs_best_baseline_wmae_pct"] = r6(
            100.0 * (1.0 - point[g]["model"]["wmae"] / point[g][best]["wmae"])
        )

    intervals = []
    qs, ref = res["quantiles"], res["reference"]
    cal = engine.art.calibrator
    n_cal_of = {label: cal.group_size(t) for t, label in enumerate(TIER_LABELS)}
    n_cal_of["all"] = int(cal.tier_counts.sum())
    for lv in engine.levels:
        lo, hi = res["bounds"][lv]
        raw_lo, raw_hi = ref + qs[:, LEVEL_PAIRS[lv][0]], ref + qs[:, LEVEL_PAIRS[lv][1]]
        for g, m in groups.items():
            mm = m & ok
            n = int(mm.sum())
            cov = coverage(y[mm], lo[mm], hi[mm])
            ci = bond_bootstrap_ci(test[ID_COL].to_numpy()[mm], (y[mm] >= lo[mm]) & (y[mm] <= hi[mm]))
            se = (ci[1] - ci[0]) / 3.92 if ci[0] is not None else 0.0
            n_cal = n_cal_of[g]
            band = coverage_band(lv, n, se_cluster=se, n_cal=n_cal)
            width = hi[mm] - lo[mm]
            intervals.append(
                {
                    "tier": g,
                    "level": lv,
                    "n": n,
                    "coverage": r6(cov),
                    "raw_coverage": r6(coverage(y[mm], raw_lo[mm], raw_hi[mm])),
                    "band": [r6(band[0]), r6(band[1])],
                    "within_band": bool(band[0] <= cov <= band[1]),
                    "mean_width": r6(width.mean()),
                    "median_width": r6(np.median(width)),
                    "winkler": r6(winkler(y[mm], lo[mm], hi[mm], 1 - lv)),
                    "coverage_ci95_bond_bootstrap": ci,
                    "n_calibration": n_cal,
                }
            )

    resid = y - ref
    pin = {str(q): r6(pinball(resid[ok], qs[ok, i], q)) for i, q in enumerate(QUANTILES)}

    metrics = {
        "n_test": int(len(test)),
        "n_test_bonds": int(test[ID_COL].nunique()),
        "abstain_rate": r6(float((~ok).mean())),
        "ood_rate": r6(float(np.mean([bool(f) for f in res["ood_features"]]))),
        "crossing_rate": r6(float(res["crossing_fixed"].mean())),
        "tier_counts": {g: int(m.sum()) for g, m in groups.items()},
        "point": point,
        "intervals": intervals,
        "pinball_residual": pin,
        "calibration_curve": calibration_curve(engine, res, y),
        "conditional_coverage": conditional_coverage(test, res, y),
    }
    return metrics, {"res": res, "y": y, "X": X}


def bond_bootstrap_ci(bonds: np.ndarray, hit: np.ndarray, reps: int = 1000, seed: int = 0) -> list:
    """95% CI of coverage resampling whole bonds (rows of one bond are correlated, so a row-level
    binomial interval is too narrow). Multinomial bond counts keep it vectorised."""
    if hit.size == 0:
        return [None, None]
    _, inv = np.unique(bonds, return_inverse=True)
    hits = np.bincount(inv, weights=hit.astype(float))
    rows = np.bincount(inv).astype(float)
    counts = np.random.default_rng(seed).multinomial(rows.size, np.full(rows.size, 1 / rows.size), size=reps)
    cov = (counts @ hits) / (counts @ rows)
    return [r6(np.quantile(cov, 0.025)), r6(np.quantile(cov, 0.975))]


def calibration_curve(engine: PricingEngine, res: dict, y: np.ndarray) -> dict[str, Any]:
    """Nominal vs empirical coverage for levels 0.5..0.99 from the stored calibration scores
    (base pair q10/q90 up to 0.875, q2.5/q97.5 above). No retraining."""
    cal = engine.art.calibrator
    ok = ~res["abstained"]
    tiers, qs, ref, point = res["tier"], res["quantiles"], res["reference"], ref_point(res)
    out: dict[str, dict[str, list]] = {g: {"nominal": [], "empirical": []} for g in _groups(tiers)}
    for nominal in CURVE_LEVELS:
        base = 0.8 if nominal <= 0.875 else 0.95
        lo_i, hi_i = LEVEL_PAIRS[base]
        q_hat = np.array(
            [
                conformal_quantile(cal.scores[(base, int(g))], 1 - nominal)
                for g in cal.group_of_tier  # per calibration cell
            ]
        )[res["cell"]] * cal.scale(qs[:, lo_i], qs[:, hi_i])
        lo = np.minimum(ref + qs[:, lo_i] - q_hat, point)
        hi = np.maximum(ref + qs[:, hi_i] + q_hat, point)
        for g, m in _groups(tiers).items():
            out[g]["nominal"].append(nominal)
            out[g]["empirical"].append(r6(coverage(y[m & ok], lo[m & ok], hi[m & ok])))
    return out


def ref_point(res: dict) -> np.ndarray:
    return res["reference"] + res["quantiles"][:, MEDIAN_IDX]


def conditional_coverage(test: pd.DataFrame, res: dict, y: np.ndarray) -> dict[str, Any]:
    ok = ~res["abstained"]
    size_dec = pd.qcut(test["trade_size"].rank(method="first"), 10, labels=False).to_numpy()
    mat_bucket = pd.cut(test["time_to_maturity"], [0, 2, 5, 10, 20, 100], labels=False).to_numpy()
    out: dict[str, Any] = {}
    for name, key in (
        ("trade_size_decile", size_dec),
        ("maturity_bucket_0_2_5_10_20_100", mat_bucket),
    ):
        out[name] = {}
        for lv in sorted(res["bounds"]):
            lo, hi = res["bounds"][lv]
            vals = []
            for b in range(int(np.nanmax(key)) + 1):
                m = ok & (key == b)
                vals.append(r6(coverage(y[m], lo[m], hi[m])) if m.any() else None)
            out[name][str(lv)] = vals
    return out


def drift_study(
    df: pd.DataFrame,
    train_fn,
    gamma: float,
    window: int,
    final_window: int,
    shift_frac: float,
    horizon_days: float,
) -> dict[str, Any]:
    """Time split: train/calibrate on the first half of the timeline (bond-grouped 75/25), then
    stream the second half (which contains the volatility regime shift) through static
    conformal and through ACI. train_fn(train, calib) -> PricingEngine."""
    from bondcal.data.splits import bond_grouped_split

    df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    t_days = df["ts"].to_numpy() / 86_400.0
    early, late = (
        df[t_days < 0.5 * horizon_days],
        df[t_days >= 0.5 * horizon_days].reset_index(drop=True),
    )
    train, calib = bond_grouped_split(early, (0.75, 0.25), seed=7)
    engine = train_fn(train, calib)
    res = engine.price_frame(late)
    # Score both methods on the same rows: rows the static engine cannot price (nonfinite/invalid
    # output) get no interval and no ACI update, as in the API.
    keep = ~res["abstained"]
    y = late[TARGET_COL].to_numpy(dtype=float)[keep]
    cal, tiers, cells, qs, ref = (
        engine.art.calibrator,
        res["tier"][keep],
        res["cell"][keep],
        res["quantiles"][keep],
        res["reference"][keep],
    )
    point = ref_point(res)[keep]
    lt = late["ts"].to_numpy()[keep] / 86_400.0
    shift_day = shift_frac * horizon_days

    out: dict[str, Any] = {
        "gamma": gamma,
        "window": window,
        "final_window": final_window,
        "shift_day": shift_day,
        "levels": {},
    }
    series_for_plot = {}
    for lv in engine.levels:
        lo_i, hi_i = LEVEL_PAIRS[lv]
        lo_s, hi_s = (b[keep] for b in res["bounds"][lv])
        cov_static = ((y >= lo_s) & (y <= hi_s)).astype(float)
        alpha = {t: 1.0 - lv for t in range(4)}
        cov_aci = np.empty(y.size)
        aci_inf = np.zeros(y.size, bool)
        for i in range(y.size):  # sequential: each interval uses alpha_t before seeing y_i
            t = int(tiers[i])
            q_hat = cal.q_hat(lv, int(cells[i]), alpha[t]) * float(cal.scale(qs[i, lo_i], qs[i, hi_i]))
            aci_inf[i] = not np.isfinite(q_hat)  # served as an abstention; trivially covers
            lo = min(ref[i] + qs[i, lo_i] - q_hat, point[i])
            hi = max(ref[i] + qs[i, hi_i] + q_hat, point[i])
            covered = lo <= y[i] <= hi
            cov_aci[i] = covered
            alpha[t] = aci_step(alpha[t], 1.0 - lv, covered, gamma)
        roll_s = pd.Series(cov_static).rolling(window).mean().to_numpy()
        roll_a = pd.Series(cov_aci).rolling(window).mean().to_numpy()
        pre = lt < shift_day
        out["levels"][str(lv)] = {
            "static_pre_shift": r6(cov_static[pre].mean()),
            "static_post_shift": r6(cov_static[~pre].mean()),
            "aci_pre_shift": r6(cov_aci[pre].mean()),
            "aci_post_shift": r6(cov_aci[~pre].mean()),
            "static_last_rolling_window": r6(cov_static[-window:].mean()),
            "aci_last_rolling_window": r6(cov_aci[-window:].mean()),
            "static_final_window": r6(cov_static[-final_window:].mean()),
            "aci_final_window": r6(cov_aci[-final_window:].mean()),
            "aci_abstain_rate_post_shift": r6(aci_inf[~pre].mean()),
            # ACI abstentions count as covered (Gibbs-Candes: an infinite interval has err = 0), so
            # the invariant also caps how often ACI abstains in the final window
            "aci_abstain_rate_final_window": r6(aci_inf[-final_window:].mean()),
            "aci_final_window_answered_only": r6(cov_aci[-final_window:][~aci_inf[-final_window:]].mean()),
            "final_alpha_t": {TIER_LABELS[t]: r6(a) for t, a in alpha.items()},
        }
        step = max(1, y.size // 400)
        series_for_plot[lv] = {
            "t_days": lt[window::step],
            "static": roll_s[window::step],
            "aci": roll_a[window::step],
            "shift_day": shift_day,
            "level": lv,
            "window": window,
        }
    out["n_stream"] = int(y.size)
    out["n_static_abstained_dropped"] = int((~keep).sum())
    return {**out, "_series": series_for_plot}


def runtime_invariants(
    engine: PricingEngine,
    metrics: dict,
    cache: dict,
    splits: dict[str, pd.DataFrame],
    drift: dict | None,
) -> dict[str, Any]:
    """Invariants checkable on the produced artifacts (full suite lives in tests/invariants)."""
    res = cache["res"]
    test = splits["test"]
    ok = ~res["abstained"]
    inv: dict[str, Any] = {}

    bad_cov = [
        f"{r['tier']}@{r['level']}: {r['coverage']} not in {r['band']}"
        for r in metrics["intervals"]
        if not r["within_band"]
    ]
    inv["1_coverage_within_band"] = {"pass": not bad_cov, "violations": bad_cov}

    p = res["point"][ok]
    (l80, u80), (l95, u95) = [(lo[ok], hi[ok]) for lo, hi in (res["bounds"][0.8], res["bounds"][0.95])]
    order_ok = (l95 <= l80) & (l80 <= p) & (p <= u80) & (u80 <= u95)
    inv["2_order"] = {"pass": bool(order_ok.all()), "violations": int((~order_ok).sum())}

    finite_pos = np.isfinite(np.c_[p, l80, u80, l95, u95]).all(axis=1) & (l95 > 0)
    reasons_ok = all(r is not None for r in res["abstain_reason"][~ok])
    inv["3_positive_finite_or_abstained"] = {
        "pass": bool(finite_pos.all() and reasons_ok),
        "abstained": int((~ok).sum()),
    }

    tr, ca, te = (set(splits[k][ID_COL]) for k in ("train", "calib", "test"))
    sample = test.head(200)
    X_alone = build_features(sample.iloc[:50], engine.tau)
    mutated = sample.copy()
    mutated.iloc[50:, mutated.columns.get_loc("trade_price_last1")] = 1.0
    X_mut = build_features(mutated, engine.tau)[:50]
    hidden_unused = True
    if all(c in sample.columns for c in HIDDEN_COLS):
        shuffled = sample.copy()
        for c in HIDDEN_COLS:
            shuffled[c] = shuffled[c].to_numpy()[::-1]
        hidden_unused = np.array_equal(
            build_features(shuffled, engine.tau), build_features(sample, engine.tau), equal_nan=True
        )
    inv["4_no_lookahead"] = {
        "pass": bool(
            np.array_equal(X_alone, X_mut, equal_nan=True)
            and hidden_unused
            and not set(HIDDEN_COLS) & set(FEATURE_NAMES)
            and not (tr & ca)
            and not (tr & te)
        ),
        "train_calib_overlap": len(tr & ca),
        "train_test_overlap": len(tr & te),
        "hidden_in_features": sorted(set(HIDDEN_COLS) & set(FEATURE_NAMES)),
    }

    reqs, rows = [], []
    for i, (_, row) in enumerate(sample.iterrows()):
        try:
            reqs.append(PriceRequest.model_validate(row_to_request_dict(row)))
            rows.append(i)
        except ValueError:
            continue  # rows the API contract cannot express (e.g. a history slot over its limits)
    X_api = build_features(requests_to_frame(reqs), engine.tau)
    X_batch = build_features(sample.iloc[rows], engine.tau)
    diff = np.nanmax(np.abs(X_api.astype(float) - X_batch.astype(float))) if rows else 0.0
    same_nan = np.array_equal(np.isnan(X_api), np.isnan(X_batch))
    inv["5_train_serving_parity"] = {
        "pass": bool(diff < 1e-6 and same_nan),
        "max_abs_diff": float(diff),
        "rows_checked": len(rows),
    }

    perm = np.random.default_rng(0).permutation(len(sample))
    alone, mixed = engine.price_frame(sample.iloc[:20]), engine.price_frame(sample.iloc[perm])
    back = np.argsort(perm)[:20]
    same = [np.array_equal(alone["point"], mixed["point"][back], equal_nan=True)]
    same += [np.array_equal(alone["tier"], mixed["tier"][back])]
    same += [list(alone["abstain_reason"]) == list(mixed["abstain_reason"][back])]
    for lv in engine.levels:
        same += [
            np.array_equal(a, b[back], equal_nan=True)
            for a, b in zip(alone["bounds"][lv], mixed["bounds"][lv], strict=True)
        ]
    inv["7_batch_independence"] = {"pass": bool(all(same))}

    if drift is not None:
        lv = "0.95"
        d = drift["levels"][lv]
        target = float(lv)
        aci_ok = abs(d["aci_final_window"] - target) <= 0.03
        static_lower = d["static_final_window"] < d["aci_final_window"] - 0.01
        rarely_abstains = d["aci_abstain_rate_final_window"] <= MAX_ACI_ABSTAIN
        inv["11_aci_convergence"] = {"pass": bool(aci_ok and static_lower and rarely_abstains), **d}
    inv["all_pass"] = all(v["pass"] for v in inv.values() if isinstance(v, dict))
    return inv


def write_reports(out_dir: Path, metrics: dict, invariants: dict, drift: dict | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if drift is not None:
        series = drift.pop("_series")
        metrics["drift"] = drift
        plots.drift(series[0.95], out_dir / "drift.png")
        plots.drift(series[0.8], out_dir / "drift_80.png")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "invariants.json").write_text(
        json.dumps(invariants, indent=2, sort_keys=True, default=_np_default), encoding="utf-8"
    )
    plots.calibration_curve(metrics["calibration_curve"], out_dir / "calibration_curve.png")
    plots.coverage_by_tier(metrics["intervals"], out_dir / "coverage_by_tier.png")
    widths = [
        {"tier": r["tier"], "median_width_95": r["median_width"]}
        for r in metrics["intervals"]
        if r["level"] == 0.95 and r["tier"] != "all"
    ]
    plots.width_by_tier(widths, out_dir / "width_by_tier.png")


def _np_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))
