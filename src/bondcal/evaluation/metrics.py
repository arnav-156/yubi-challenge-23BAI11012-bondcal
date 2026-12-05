"""Point and interval metrics."""

from __future__ import annotations

import math

import numpy as np


def wmae(y: np.ndarray, yhat: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * np.abs(y - yhat)) / np.sum(w))


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    """Mean interval score: width + (2/alpha) * distance outside the interval."""
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return float(np.mean((hi - lo) + (2.0 / alpha) * (below + above)))


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    d = y - q_pred
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))


def coverage_band(level: float, n: int) -> tuple[float, float]:
    """Acceptance band for empirical coverage: [target - 3 sigma, target + max(0.03, 3 sigma)].

    BLUEPRINT 1.8 uses a fixed +0.03 upper tolerance; for small tiers (n < ~200 at 80%) that is
    tighter than binomial noise alone, so the upper side widens to 3 sigma there (decision D17)."""
    a = 1.0 - level
    sigma = math.sqrt(a * (1.0 - a) / max(n, 1))
    return max(0.0, level - 3.0 * sigma), min(1.0, level + max(0.03, 3.0 * sigma))


def r6(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 6)
