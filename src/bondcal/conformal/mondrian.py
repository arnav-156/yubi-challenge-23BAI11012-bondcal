"""Mondrian CQR calibration with a small-group merge rule. Cells: liquidity tiers T0..T3 for
in-distribution rows, plus one cell for out-of-distribution rows (decision D41).

Normalized scores (decision D38): s = max(q_lo - y, y - q_hi) / max(q_hi - q_lo, SCALE_FLOOR), and the
interval is [q_lo - q_hat * w, q_hi + q_hat * w] with w the row's raw width. The correction then
scales with the model's own uncertainty instead of being one constant per tier, which equalises
coverage across narrow and wide quotes. Still split conformal: the score is a fixed function."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from bondcal.conformal.cqr import conformal_quantile, conformity_scores

N_TIERS = 4
OOD_CELL = 4  # rows with any feature outside the training range are calibrated on their own
N_CELLS = 5
# Merge order: T0 (no history) sits next to the least liquid tier (D22), OOD next to T0.
MERGE_ORDER = (1, 2, 3, 0, OOD_CELL)
SCALE_FLOOR = 0.02  # price points; fixed (not fitted) so the score stays data-independent


def merge_groups(counts: np.ndarray, min_n: int) -> list[tuple[int, ...]]:
    """Merge cells (in MERGE_ORDER) until every group has >= min_n calibration rows.

    The smallest under-filled group is merged with its smaller neighbour. With one group left,
    no further merging is possible (the engine then abstains if a quantile index exceeds n).
    """
    groups = [(t,) for t in MERGE_ORDER if t < len(counts)]
    size = lambda g: int(sum(counts[t] for t in g))  # noqa: E731
    while len(groups) > 1:
        small = [i for i, g in enumerate(groups) if size(g) < min_n]
        if not small:
            break
        i = min(small, key=lambda j: (size(groups[j]), j))
        nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
        j = min(nbrs, key=lambda m: (size(groups[m]), m))
        lo, hi = sorted((i, j))
        groups[lo : hi + 1] = [tuple(sorted(groups[lo] + groups[hi]))]
    return groups


@dataclass
class MondrianCalibrator:
    levels: tuple[float, ...]
    group_of_tier: np.ndarray  # group index per cell (5 cells; 4 in artifacts before D41)
    scores: dict[tuple[float, int], np.ndarray]  # (level, group) -> sorted scores
    tier_counts: np.ndarray  # calibration rows per cell
    min_n: int = 200
    normalized: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def fit(
        cls,
        pairs: dict[float, tuple[np.ndarray, np.ndarray]],
        y: np.ndarray,
        tiers: np.ndarray,
        min_n: int = 200,
        normalized: bool = False,
    ) -> MondrianCalibrator:
        """pairs: level -> (q_lo, q_hi) residual predictions on calibration rows; tiers: the cell
        of each row (see cells())."""
        levels = tuple(sorted(pairs))
        counts = np.bincount(tiers, minlength=N_CELLS)
        need = max(min_n, max(math.ceil(1.0 / (1.0 - lv)) for lv in levels))
        groups = merge_groups(counts, need)
        group_of_tier = np.zeros(N_CELLS, dtype=np.int64)
        for gi, g in enumerate(groups):
            group_of_tier[list(g)] = gi
        scores = {}
        for lv in levels:
            q_lo, q_hi = pairs[lv]
            s = conformity_scores(q_lo, q_hi, y) / _scale(normalized, q_lo, q_hi)
            for gi in range(len(groups)):
                scores[(lv, gi)] = np.sort(s[group_of_tier[tiers] == gi])
        return cls(levels, group_of_tier, scores, counts, min_n, normalized)

    def scale(self, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
        """Multiplier of q_hat per row: the raw interval width (normalized) or 1 (additive)."""
        return _scale(self.normalized, q_lo, q_hi)

    def cells(self, tiers: np.ndarray, ood: np.ndarray) -> np.ndarray:
        """Calibration cell per row: OOD_CELL for OOD rows, else the liquidity tier. Artifacts
        from before D41 have no OOD cell and keep the tier."""
        if self.group_of_tier.size <= OOD_CELL:
            return np.asarray(tiers)
        return np.where(ood, OOD_CELL, tiers)

    def is_merged(self, tier: int) -> bool:
        return int(np.sum(self.group_of_tier == self.group_of_tier[tier])) > 1

    def group_size(self, tier: int) -> int:
        return int(self.scores[(self.levels[0], int(self.group_of_tier[tier]))].size)

    def q_hat(self, level: float, tier: int, alpha: float | None = None) -> float:
        """Conformal quantile for the tier's group: static (alpha = 1 - level) or ACI alpha_t.
        Returns +inf when alpha < 1/(n+1)."""
        s = self.scores[(level, int(self.group_of_tier[tier]))]
        if alpha is not None:  # O(1) index lookup into the sorted scores; not cached (alpha moves)
            return conformal_quantile(s, alpha)
        key = (level, int(tier))
        if key not in self._cache:
            self._cache[key] = conformal_quantile(s, 1.0 - level)
        return self._cache[key]

    def to_arrays(self) -> dict[str, np.ndarray]:
        out = {
            "levels": np.asarray(self.levels, dtype=float),
            "group_of_tier": self.group_of_tier,
            "tier_counts": self.tier_counts,
            "min_n": np.asarray([self.min_n]),
            "normalized": np.asarray([self.normalized]),
        }
        for (lv, gi), s in self.scores.items():
            out[f"scores_{lv}_{gi}"] = s
        return out

    @classmethod
    def from_arrays(cls, a: dict[str, np.ndarray]) -> MondrianCalibrator:
        levels = tuple(float(x) for x in a["levels"])
        g = a["group_of_tier"].astype(np.int64)
        scores = {(lv, gi): a[f"scores_{lv}_{gi}"] for lv in levels for gi in range(int(g.max()) + 1)}
        norm = bool(a["normalized"][0]) if "normalized" in a else False  # older artifacts: additive
        return cls(levels, g, scores, a["tier_counts"], int(a["min_n"][0]), norm)


def _scale(normalized: bool, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    q_lo, q_hi = np.asarray(q_lo, float), np.asarray(q_hi, float)
    return np.maximum(q_hi - q_lo, SCALE_FLOOR) if normalized else np.ones_like(q_lo)
