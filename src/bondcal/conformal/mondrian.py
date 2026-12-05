"""Mondrian (per liquidity tier) CQR calibration with a small-tier merge rule."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from bondcal.conformal.cqr import conformal_quantile, conformity_scores
from bondcal.features.tiers import LIQUIDITY_ORDER

N_TIERS = 4


def merge_groups(counts: np.ndarray, min_n: int) -> list[tuple[int, ...]]:
    """Merge tiers (in liquidity order) until every group has >= min_n calibration rows.

    The smallest under-filled group is merged with its smaller neighbour. With one group left,
    no further merging is possible (the engine then abstains if a quantile index exceeds n).
    """
    groups = [(t,) for t in LIQUIDITY_ORDER]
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
    group_of_tier: np.ndarray  # (4,) group index per tier
    scores: dict[tuple[float, int], np.ndarray]  # (level, group) -> sorted scores
    tier_counts: np.ndarray  # (4,) calibration rows per raw tier
    min_n: int = 200
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def fit(
        cls,
        pairs: dict[float, tuple[np.ndarray, np.ndarray]],
        y: np.ndarray,
        tiers: np.ndarray,
        min_n: int = 200,
    ) -> MondrianCalibrator:
        """pairs: level -> (q_lo, q_hi) residual predictions on calibration rows."""
        levels = tuple(sorted(pairs))
        counts = np.bincount(tiers, minlength=N_TIERS)
        need = max(min_n, max(math.ceil(1.0 / (1.0 - lv)) for lv in levels))
        groups = merge_groups(counts, need)
        group_of_tier = np.zeros(N_TIERS, dtype=np.int64)
        for gi, g in enumerate(groups):
            group_of_tier[list(g)] = gi
        scores = {}
        for lv in levels:
            s = conformity_scores(pairs[lv][0], pairs[lv][1], y)
            for gi in range(len(groups)):
                scores[(lv, gi)] = np.sort(s[group_of_tier[tiers] == gi])
        return cls(levels, group_of_tier, scores, counts, min_n)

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
        }
        for (lv, gi), s in self.scores.items():
            out[f"scores_{lv}_{gi}"] = s
        return out

    @classmethod
    def from_arrays(cls, a: dict[str, np.ndarray]) -> MondrianCalibrator:
        levels = tuple(float(x) for x in a["levels"])
        g = a["group_of_tier"].astype(np.int64)
        scores = {(lv, gi): a[f"scores_{lv}_{gi}"] for lv in levels for gi in range(int(g.max()) + 1)}
        return cls(levels, g, scores, a["tier_counts"], int(a["min_n"][0]))
