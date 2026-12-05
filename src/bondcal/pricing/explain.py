"""Per-prediction attributions with LightGBM's native TreeSHAP (pred_contrib=True)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from bondcal.features.names import FEATURE_NAMES


def top_contributions(booster: lgb.Booster, X: np.ndarray, k: int = 3) -> list[list[dict]]:
    """Top-k features by |SHAP| of the median booster, per row (bias column dropped).
    `value` is the feature value (None = missing; a missing value can carry attribution too)."""
    threads = 1 if len(X) < 16 else 4
    contrib = np.asarray(booster.predict(X, pred_contrib=True, num_threads=threads))[:, :-1]
    order = np.argsort(-np.abs(contrib), axis=1, kind="stable")[:, :k]
    return [
        [
            {
                "name": FEATURE_NAMES[j],
                "contribution": round(float(contrib[i, j]), 6),
                "value": None if np.isnan(X[i, j]) else round(float(X[i, j]), 6),
            }
            for j in row
        ]
        for i, row in enumerate(order)
    ]
