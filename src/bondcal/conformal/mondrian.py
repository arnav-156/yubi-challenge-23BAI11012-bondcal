"""Mondrian CQR calibration with a small-group merge rule. Cells: liquidity tiers T0..T3 for
in-distribution rows, plus one cell for out-of-distribution rows (decision D41). With width edges
(decision D42) each tier is split further by the decile of the row's raw 80% width, so narrow and
wide quotes are calibrated separately; the cell of an in-distribution row is tier * nb + bin.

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
# Merge order: T0 (no history) sits next to the least liquid tier (D22), OOD next to T0.
MERGE_ORDER = (1, 2, 3, 0, OOD_CELL)
NO_EDGES = np.empty(0)
SCALE_FLOOR = 0.02  # price points; fixed (not fitted) so the score stays data-independent


def merge_order(nb: int) -> tuple[int, ...]:
    """Cells in merge order: within each tier (in MERGE_ORDER) by width bin, the OOD cell last."""
    return tuple(t * nb + k for t in MERGE_ORDER[:-1] for k in range(nb)) + (N_TIERS * nb,)


def cell_index(tiers: np.ndarray, ood: np.ndarray, width80=None, edges: np.ndarray = NO_EDGES) -> np.ndarray:
    """Calibration cell per row. Without edges: the tier, or OOD_CELL for OOD rows."""
    nb = edges.size + 1
    c = np.asarray(tiers) * nb
    if nb > 1:
        c = c + np.digitize(np.asarray(width80, float), edges)
    return np.where(ood, N_TIERS * nb, c)


def merge_groups(
    counts: np.ndarray, min_n: int, order: tuple[int, ...] = MERGE_ORDER
) -> list[tuple[int, ...]]:
    """Merge cells (in MERGE_ORDER) until every group has >= min_n calibration rows.

    The smallest under-filled group is merged with its smaller neighbour. With one group left,
    no further merging is possible (the engine then abstains if a quantile index exceeds n).
    """
    groups = [(t,) for t in order if t < len(counts)]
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
    group_of_tier: np.ndarray  # group index per cell (4 * nb + 1 cells; 4 in artifacts before D41)
    scores: dict[tuple[float, int], np.ndarray]  # (level, group) -> sorted scores
    tier_counts: np.ndarray  # calibration rows per cell
    min_n: int = 200
    normalized: bool = False
    width_edges: np.ndarray = field(default_factory=lambda: NO_EDGES)  # raw 80% width bins (D42)
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def fit(
        cls,
        pairs: dict[float, tuple[np.ndarray, np.ndarray]],
        y: np.ndarray,
        tiers: np.ndarray,
        min_n: int = 200,
        normalized: bool = False,
        width_edges: np.ndarray = NO_EDGES,
    ) -> MondrianCalibrator:
        """pairs: level -> (q_lo, q_hi) residual predictions on calibration rows; tiers: the cell
        of each row (see cell_index(), with the same width_edges)."""
        levels = tuple(sorted(pairs))
        nb = width_edges.size + 1
        n_cells = N_TIERS * nb + 1
        counts = np.bincount(tiers, minlength=n_cells)
        need = max(min_n, max(math.ceil(1.0 / (1.0 - lv)) for lv in levels))
        groups = merge_groups(counts, need, merge_order(nb))
        group_of_tier = np.zeros(n_cells, dtype=np.int64)
        for gi, g in enumerate(groups):
            group_of_tier[list(g)] = gi
        scores = {}
        for lv in levels:
            q_lo, q_hi = pairs[lv]
            s = conformity_scores(q_lo, q_hi, y) / _scale(normalized, q_lo, q_hi)
            for gi in range(len(groups)):
                scores[(lv, gi)] = np.sort(s[group_of_tier[tiers] == gi])
        return cls(levels, group_of_tier, scores, counts, min_n, normalized, np.asarray(width_edges, float))

    def scale(self, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
        """Multiplier of q_hat per row: the raw interval width (normalized) or 1 (additive)."""
        return _scale(self.normalized, q_lo, q_hi)

    def cells(self, tiers: np.ndarray, ood: np.ndarray, width80=None) -> np.ndarray:
        """Calibration cell per row (see cell_index); width80 is the raw q10..q90 width, needed
        when the calibrator has width edges. Artifacts from before D41 keep the tier."""
        if self.group_of_tier.size == N_TIERS:
            return np.asarray(tiers)
        return cell_index(tiers, ood, width80, self.width_edges)

    def tier_rows(self, tier: int) -> int:
        """Calibration rows behind a tier's intervals: the groups of all its width cells."""
        nb = self.width_edges.size + 1
        gs = {int(self.group_of_tier[c]) for c in range(tier * nb, (tier + 1) * nb)}
        return sum(self.scores[(self.levels[0], g)].size for g in gs)

    def is_merged(self, tier: int) -> bool:
        """True when the cell borrows calibration rows from other cells (empty cells don't count)."""
        same = self.group_of_tier == self.group_of_tier[tier]
        return int(self.tier_counts[same].sum()) > int(self.tier_counts[tier])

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
            "width_edges": self.width_edges,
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
        edges = a["width_edges"] if "width_edges" in a else NO_EDGES  # before D42: tier cells
        return cls(levels, g, scores, a["tier_counts"], int(a["min_n"][0]), norm, edges)


def _scale(normalized: bool, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    q_lo, q_hi = np.asarray(q_lo, float), np.asarray(q_hi, float)
    return np.maximum(q_hi - q_lo, SCALE_FLOOR) if normalized else np.ones_like(q_lo)
