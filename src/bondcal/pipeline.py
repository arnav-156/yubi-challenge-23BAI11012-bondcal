"""Offline training pipeline: features -> tiers -> quantile boosters -> Mondrian calibration."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bondcal.conformal.mondrian import MondrianCalibrator
from bondcal.contracts.rows import ID_COL, TARGET_COL
from bondcal.features.builder import build_features, fit_tau
from bondcal.features.names import FEATURE_NAMES
from bondcal.features.tiers import assign_tiers, fit_tier_cuts
from bondcal.models.quantile_gbm import (
    LEVEL_PAIRS,
    QUANTILES,
    predict_quantiles,
    train_quantile_models,
)
from bondcal.pricing.ood import fit_ranges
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
    boosters: list, X: np.ndarray, y: np.ndarray, cuts: list[float], min_n: int
) -> MondrianCalibrator:
    qs, _ = sort_quantiles(predict_quantiles(boosters, X))
    pairs = {lv: (qs[:, LEVEL_PAIRS[lv][0]], qs[:, LEVEL_PAIRS[lv][1]]) for lv in LEVELS}
    return MondrianCalibrator.fit(pairs, y, assign_tiers(X, cuts), min_n=min_n)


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
    calibrator = fit_calibrator(boosters, build_features(calib, tau), residual_target(calib), cuts, min_n)
    card: dict[str, Any] = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_fingerprint": data_fingerprint(train, config),
        "train_rows": len(train),
        "calib_rows": len(calib),
        "config": config,
        "tau": tau,
        "tier_cuts": cuts,
        "tier_cuts_seconds": [float(np.expm1(c)) for c in cuts],
        "ood_ranges": fit_ranges(X_tr),
        "feature_names": FEATURE_NAMES,
        "quantiles": list(QUANTILES),
        "levels": list(LEVELS),
        "calib_tier_counts": calibrator.tier_counts.tolist(),
        "calib_groups": calibrator.group_of_tier.tolist(),
        "best_iterations": [b.current_iteration() for b in boosters],
    }
    if out_dir is not None:
        card = save_artifacts(out_dir, boosters, calibrator, card)
    else:
        card = {**card, "model_version": "in-memory", "files": {}}
    return Artifacts(boosters, calibrator, card)
