"""Conformalized quantile regression primitives (Romano, Patterson & Candes 2019)."""

from __future__ import annotations

import math

import numpy as np


def conformity_scores(q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """s_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i)); negative when y lies strictly inside."""
    return np.maximum(q_lo - y, y - q_hi)


def quantile_index(n: int, alpha: float) -> int:
    """1-based rank k = ceil((n + 1)(1 - alpha)) of the finite-sample conformal quantile.

    A small tolerance guards against float error, e.g. (999 + 1) * 0.8 = 800.0000000000001.
    """
    return math.ceil((n + 1) * (1.0 - alpha) - 1e-9)


def conformal_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    """k-th smallest score. If k > n (alpha < 1/(n+1)) the guarantee needs an infinite width and
    +inf is returned; the engine turns that into an abstention, never a silently capped interval."""
    n = int(sorted_scores.size)
    if n == 0:
        return math.inf
    k = quantile_index(n, alpha)
    if k > n:
        return math.inf
    return float(sorted_scores[max(k, 1) - 1])
