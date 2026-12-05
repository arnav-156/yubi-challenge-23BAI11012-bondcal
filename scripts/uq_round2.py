"""Round-2 calibration variants on the cached E10 dev model (VALIDATION split only).

Usage: uv run python scripts/uq_round2.py   (after scripts/cache_dev.py with the E10 code)
Targets the weaknesses seen in the E10 test report (short maturities and narrow quotes slightly
under-covered at 80%, wide quotes slightly under-covered at 95%), but every choice here is scored
on validation. Writes reports/kaggle/uq_round2.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from uq_experiments import PAIRS, calibrate, paired_winkler, score, winkler_rows

from bondcal.conformal.mondrian import OOD_CELL
from bondcal.features.names import FEATURE_INDEX
from bondcal.features.tiers import assign_tiers
from bondcal.pricing.ood import ood_mask
from bondcal.pricing.postprocess import sort_quantiles
from bondcal.registry.artifacts import load_artifacts

EXP = Path("data/kaggle/experiments")


def main() -> None:
    art = load_artifacts(EXP / "dev_art")
    cuts, ranges = art.card["tier_cuts"], art.card["ood_ranges"]
    z = np.load(EXP / "dev_cache.npz")
    Xc, Xv, yc, yv = z["X_cal"], z["X_val"], z["y_cal"], z["y_val"]
    qc, qv = sort_quantiles(z["q_cal"])[0], sort_quantiles(z["q_val"])[0]
    cell_c = np.where(ood_mask(Xc, ranges), OOD_CELL, assign_tiers(Xc, cuts))
    cell_v = np.where(ood_mask(Xv, ranges), OOD_CELL, assign_tiers(Xv, cuts))
    wc, wv = qc[:, 3] - qc[:, 1], qv[:, 3] - qv[:, 1]
    edges = np.quantile(wc, [1 / 3, 2 / 3])  # raw 80% width terciles (calibration rows)
    f = lambda X, n: X[:, FEATURE_INDEX[n]]  # noqa: E731
    slices = {
        "tier": assign_tiers(Xv, cuts),
        "ood": cell_v == OOD_CELL,
        "raw_width_decile": np.digitize(wv, np.quantile(wc, np.linspace(0.1, 0.9, 9))),
        "maturity": np.digitize(f(Xv, "time_to_maturity"), [2, 5, 10, 20]),
        "coupon": np.digitize(f(Xv, "current_coupon"), [3, 5, 7, 9]),
        "type": np.select([f(Xv, "tt_buy") == 1, f(Xv, "tt_sell") == 1], [0, 1], 2),
        "callable": f(Xv, "is_callable"),
        "time_third": np.minimum((z["pos_val"] * 3).astype(int), 2),
    }
    fl = dict.fromkeys(PAIRS, 0.02)
    variants = {
        "V1_normalized_tier_ood (E10)": (cell_c, cell_v, True, 1.0),
        "V2_gamma0.5": (cell_c, cell_v, True, 0.5),
        "V3_gamma0.75": (cell_c, cell_v, True, 0.75),
        "V4_additive_tier_ood": (cell_c, cell_v, False, 1.0),
        "V5_normalized_cells_x_width_tercile": (
            cell_c * 10 + np.digitize(wc, edges),
            cell_v * 10 + np.digitize(wv, edges),
            True,
            1.0,
        ),
        "V6_gamma0.5_cells_x_width_tercile": (
            cell_c * 10 + np.digitize(wc, edges),
            cell_v * 10 + np.digitize(wv, edges),
            True,
            0.5,
        ),
    }
    dec = np.quantile(wc, np.linspace(0.1, 0.9, 9))  # raw 80% width deciles (calibration rows)
    ood_c, ood_v = cell_c == OOD_CELL, cell_v == OOD_CELL
    variants["V7_normalized_width_decile_cells_plus_ood"] = (
        np.where(ood_c, 99, np.digitize(wc, dec)),
        np.where(ood_v, 99, np.digitize(wv, dec)),
        True,
        1.0,
    )
    variants["V8_normalized_tier_x_width_decile_plus_ood"] = (
        cell_c * 10 + np.where(ood_c, 0, np.digitize(wc, dec)),
        cell_v * 10 + np.where(ood_v, 0, np.digitize(wv, dec)),
        True,
        1.0,
    )
    variants["V9_additive_width_decile_cells_plus_ood"] = (
        np.where(ood_c, 99, np.digitize(wc, dec)),
        np.where(ood_v, 99, np.digitize(wv, dec)),
        False,
        1.0,
    )
    res, bounds = {}, {}
    for name, (gc, gv, norm, gam) in variants.items():
        b = calibrate(qc, yc, gc, qv, gv, norm, fl, gam)
        bounds[name], res[name] = b, score(yv, b, slices)
        for lv, (lo, hi) in b.items():
            res[name][f"winkler{round(lv * 100)}_check"] = float(winkler_rows(yv, lo, hi, 1 - lv).mean())
    base = "V1_normalized_tier_ood (E10)"
    for name in variants:
        if name != base:
            res[name]["winkler_diff_vs_V1_ci95"] = {
                str(lv): paired_winkler(z["bond_val"], yv, bounds[base], bounds[name], lv) for lv in PAIRS
            }
    Path("reports/kaggle/uq_round2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    keep = (
        "maturity=0",
        "raw_width_decile=0",
        "raw_width_decile=1",
        "raw_width_decile=9",
        "type=2",
        "ood=True",
    )
    for name, r in res.items():
        print(
            name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if "slices" not in k}
        )
        for lv in (80, 95):
            print("   ", lv, {k: v for k, v in r[f"cond{lv}_slices"].items() if k in keep})


if __name__ == "__main__":
    main()
