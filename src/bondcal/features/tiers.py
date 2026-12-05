"""Liquidity tiers. T0: no history. T1/T2/T3: tertiles of log_dt_last (T1 = most liquid)."""

from __future__ import annotations

import numpy as np

from bondcal.features.names import FEATURE_INDEX

TIER_LABELS = ("T0", "T1", "T2", "T3")
# Liquidity order used for merging small tiers: T0 (no history) sits next to the least liquid tier.
LIQUIDITY_ORDER = (1, 2, 3, 0)


def fit_tier_cuts(X: np.ndarray) -> list[float]:
    """Tertile cut-points of log_dt_last among rows with history (fit on train only)."""
    ldt = X[:, FEATURE_INDEX["log_dt_last"]].astype(float)
    ldt = ldt[(X[:, FEATURE_INDEX["n_hist"]] > 0) & np.isfinite(ldt)]
    if ldt.size == 0:
        return [0.0, 0.0]
    return [float(np.quantile(ldt, 1 / 3)), float(np.quantile(ldt, 2 / 3))]


def assign_tiers(X: np.ndarray, cuts: list[float]) -> np.ndarray:
    """Tier id per row (0..3)."""
    ldt = X[:, FEATURE_INDEX["log_dt_last"]].astype(float)
    n_hist = X[:, FEATURE_INDEX["n_hist"]]
    tier = np.where(ldt <= cuts[0], 1, np.where(ldt <= cuts[1], 2, 3))
    return np.where((n_hist > 0) & np.isfinite(ldt), tier, 0).astype(np.int64)
