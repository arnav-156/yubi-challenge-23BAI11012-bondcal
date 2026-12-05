"""Offline training pipeline: features -> tiers -> quantile boosters -> Mondrian calibration."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bondcal.conformal.mondrian import MondrianCalibrator, cell_index
from bondcal.contracts.rows import ID_COL, TARGET_COL
from bondcal.features.builder import build_features, fit_tau
from bondcal.features.names import FEATURE_NAMES
from bondcal.features.tiers import assign_tiers, fit_tier_cuts
from bondcal.models.quantile_gbm import (
    LEVEL_PAIRS,
    MEDIAN_IDX,
    QUANTILES,
    predict_quantiles,
    train_quantile_models,
)
from bondcal.pricing.ood import fit_ranges, ood_mask
from bondcal.pricing.postprocess import sort_quantiles
from bondcal.registry.artifacts import Artifacts, save_artifacts

LEVELS = (0.8, 0.95)


def residual_target(df: pd.DataFrame) -> np.ndarray:
    return (df[TARGET_COL] - df["curve_based_price"]).to_numpy(dtype=float)


def data_fingerprint(df: pd.DataFrame, config: dict[str, Any]) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    h.update(json.dumps(config, sort_keys=True, default=str).encode())
    return h.hexdigest()


def fit_calibrator(
    boosters: list,
    X: np.ndarray,
    y: np.ndarray,
    cuts: list[float],
    min_n: int,
    ood_ranges: dict[str, list[float]] | None = None,
) -> tuple[MondrianCalibrator, list[float]]:
    """Calibrator plus the percentiles (0..100) of the calibrated 80% interval width on the
    calibration rows: the reference scale for the per-quote evidence grade."""
    qs, _ = sort_quantiles(predict_quantiles(boosters, X))
    pairs = {lv: (qs[:, LEVEL_PAIRS[lv][0]], qs[:, LEVEL_PAIRS[lv][1]]) for lv in LEVELS}
    ood = ood_mask(X, ood_ranges) if ood_ranges else np.zeros(len(X), bool)
    q_lo, q_hi = pairs[0.8]
    # D42: cells split each tier by the decile of the raw 80% width (deciles of calibration rows)
    edges = np.quantile(q_hi - q_lo, np.linspace(0.1, 0.9, 9))
    cells = cell_index(assign_tiers(X, cuts), ood, q_hi - q_lo, edges)
    cal = MondrianCalibrator.fit(pairs, y, cells, min_n=min_n, normalized=True, width_edges=edges)
    q_hat = np.array([cal.q_hat(0.8, c) for c in range(cal.group_of_tier.size)])[cells] * cal.scale(
        q_lo, q_hi
    )
    med = qs[:, MEDIAN_IDX]
    width = np.maximum(q_hi + q_hat, med) - np.minimum(q_lo - q_hat, med)
    width = width[np.isfinite(width)]
    grid = np.quantile(width, np.linspace(0, 1, 101)).tolist() if width.size else []
    return cal, grid


def _tier_counts(cal: MondrianCalibrator) -> list[int]:
    nb = cal.width_edges.size + 1
    c = cal.tier_counts
    return [int(c[t * nb : (t + 1) * nb].sum()) for t in range(4)] + [int(c[4 * nb])]


def train_and_calibrate(
    train: pd.DataFrame,
    calib: pd.DataFrame,
    model_params: dict[str, Any],
    min_n: int,
    config: dict[str, Any],
    out_dir: Path | None = None,
) -> Artifacts:
    """Fit everything on `train`, calibrate on the disjoint `calib` bonds. Saves if out_dir given."""
    if set(train[ID_COL]) & set(calib[ID_COL]):
        raise ValueError("calibration bonds overlap training bonds")
    tau = fit_tau(train)
    X_tr = build_features(train, tau)
    cuts = fit_tier_cuts(X_tr)
    boosters = train_quantile_models(X_tr, residual_target(train), train[ID_COL].to_numpy(), model_params)
    ranges = fit_ranges(X_tr)
    calibrator, width_grid = fit_calibrator(
        boosters, build_features(calib, tau), residual_target(calib), cuts, min_n, ranges
    )
    card: dict[str, Any] = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_fingerprint": data_fingerprint(train, config),
        "train_rows": len(train),
        "calib_rows": len(calib),
        "config": config,
        "tau": tau,
        "tier_cuts": cuts,
        "tier_cuts_seconds": [float(np.expm1(c)) for c in cuts],
        "ood_ranges": ranges,
        "feature_names": FEATURE_NAMES,
        "quantiles": list(QUANTILES),
        "levels": list(LEVELS),
        # rows per tier T0..T3 and OOD (summed over the D42 width cells), and the cell layout
        "calib_tier_counts": _tier_counts(calibrator),
        "calib_width_edges": calibrator.width_edges.tolist(),
        "calib_groups": calibrator.group_of_tier.tolist(),
        "width80_percentiles": width_grid,
        "best_iterations": [b.current_iteration() for b in boosters],
    }
    if out_dir is not None:
        card = save_artifacts(out_dir, boosters, calibrator, card)
    else:
        card = {**card, "model_version": "in-memory", "files": {}}
    return Artifacts(boosters, calibrator, card)
