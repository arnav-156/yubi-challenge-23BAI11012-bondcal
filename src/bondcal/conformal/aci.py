"""Adaptive Conformal Inference (Gibbs & Candes 2021): alpha_t <- alpha_t + gamma (alpha - err_t)."""

from __future__ import annotations

import threading

# alpha_t is kept in (0, 1): the floor stops integral wind-up after long error streaks while still
# letting alpha_t fall below 1/(n+1), where the conformal quantile becomes +inf (abstain).
ALPHA_MIN, ALPHA_MAX = 1e-4, 0.999


def aci_step(alpha_t: float, target_alpha: float, covered: bool, gamma: float) -> float:
    """One ACI update. err_t = 1 if the realised value fell outside the interval."""
    err = 0.0 if covered else 1.0
    return min(ALPHA_MAX, max(ALPHA_MIN, alpha_t + gamma * (target_alpha - err)))


class ACIState:
    """Thread-safe alpha_t per (tier label, level)."""

    def __init__(self, levels: tuple[float, ...], gamma: float, tiers=("T0", "T1", "T2", "T3")):
        self.gamma = gamma
        self.lock = threading.RLock()  # re-entrant: callers may hold it across update + persist
        self.alpha = {(t, lv): 1.0 - lv for t in tiers for lv in levels}
        self.n_updates = {k: 0 for k in self.alpha}

    def get(self, tier: str, level: float) -> float:
        with self.lock:
            return self.alpha[(tier, level)]

    def set(self, tier: str, level: float, alpha_t: float, n_updates: int) -> None:
        with self.lock:
            self.alpha[(tier, level)] = alpha_t
            self.n_updates[(tier, level)] = n_updates

    def update(self, tier: str, level: float, covered: bool) -> tuple[float, int]:
        with self.lock:
            key = (tier, level)
            self.alpha[key] = aci_step(self.alpha[key], 1.0 - level, covered, self.gamma)
            self.n_updates[key] += 1
            return self.alpha[key], self.n_updates[key]
