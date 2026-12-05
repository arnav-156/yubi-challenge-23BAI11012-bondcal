"""Out-of-distribution flags: feature outside its training [p0.5, p99.5] range, widened by a
margin of 10% of that range on each side (without it ~10% of in-distribution rows are flagged
because ~30 features each have 1% of their mass outside the raw percentile range)."""

from __future__ import annotations

import numpy as np

from bondcal.features.names import FEATURE_INDEX, FEATURE_NAMES, OOD_EXCLUDE

MARGIN = 0.10


def fit_ranges(X: np.ndarray) -> dict[str, list[float]]:
    ranges = {}
    for name in FEATURE_NAMES:
        if name in OOD_EXCLUDE:
            continue
        v = X[:, FEATURE_INDEX[name]].astype(float)
        v = v[np.isfinite(v)]
        if v.size:
            lo, hi = float(np.quantile(v, 0.005)), float(np.quantile(v, 0.995))
            pad = MARGIN * (hi - lo)
            ranges[name] = [lo - pad, hi + pad]
    return ranges


def ood_features(X: np.ndarray, ranges: dict[str, list[float]]) -> list[list[str]]:
    names = list(ranges)
    if not names:
        return [[] for _ in range(len(X))]
    cols = X[:, [FEATURE_INDEX[n] for n in names]].astype(float)
    lo = np.array([ranges[n][0] for n in names])
    hi = np.array([ranges[n][1] for n in names])
    with np.errstate(invalid="ignore"):
        out = np.isfinite(cols) & ((cols < lo) | (cols > hi))
    return [[names[j] for j in np.flatnonzero(row)] for row in out]
