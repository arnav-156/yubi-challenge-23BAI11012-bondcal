"""Postprocessing: quantile sorting, conformal widening, point containment, nesting, guards."""

from __future__ import annotations

import numpy as np

ABSTAIN_NONFINITE = "nonfinite_output"
ABSTAIN_CALIBRATION = "insufficient_calibration"
ABSTAIN_INVALID = "invalid_after_postprocess"


def sort_quantiles(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort quantiles per row (fixes crossing). Returns (sorted, crossing_fixed flag per row)."""
    qs = np.sort(raw, axis=1)
    return qs, np.isfinite(raw).all(axis=1) & np.any(qs != raw, axis=1)


def contain_and_nest(
    point: np.ndarray, bounds: dict[float, tuple[np.ndarray, np.ndarray]]
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Widen-only fixes, so coverage can only increase:
    1. every interval contains the point (CQR scores can be negative and shrink an interval);
    2. a wider level contains every narrower level (C_95 ⊇ C_80)."""
    out: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    lo_prev, hi_prev = point, point
    for lv in sorted(bounds):
        lo, hi = bounds[lv]
        lo_prev, hi_prev = np.minimum(lo, lo_prev), np.maximum(hi, hi_prev)
        out[lv] = (lo_prev, hi_prev)
    return out


def guard(
    point: np.ndarray, bounds: dict[float, tuple[np.ndarray, np.ndarray]], raw_ok: np.ndarray
) -> np.ndarray:
    """Abstain reason per row (None = valid). Checks finiteness, positivity, ordering, nesting."""
    n = point.size
    infinite = np.zeros(n, bool)
    finite = np.isfinite(point) & raw_ok
    ordered = point > 0
    lv_sorted = sorted(bounds)
    for lv in lv_sorted:
        lo, hi = bounds[lv]
        infinite |= np.isinf(lo) | np.isinf(hi)
        ordered &= (lo > 0) & (lo <= point) & (point <= hi)
    for a, b in zip(lv_sorted[:-1], lv_sorted[1:], strict=False):
        ordered &= (bounds[b][0] <= bounds[a][0]) & (bounds[a][1] <= bounds[b][1])
    reason = np.full(n, None, dtype=object)
    reason[~ordered] = ABSTAIN_INVALID
    reason[infinite & finite] = ABSTAIN_CALIBRATION
    reason[~finite] = ABSTAIN_NONFINITE
    return reason
