"""Paired bond-bootstrap comparison of two experiments on the same validation rows.

Usage: uv run python scripts/compare.py BASE CANDIDATE
Resamples whole validation bonds (rows of one bond are correlated) 2,000 times and reports the
95% interval of the weighted-MAE difference, overall and per tier. A change is kept only when the
interval excludes 0 in its favour.
"""

from __future__ import annotations

import sys

import numpy as np

TIERS = {0: "T0", 1: "T1", 2: "T2", 3: "T3"}


def load(name: str) -> dict:
    with np.load(f"data/kaggle/experiments/{name}.npz") as z:
        return {k: z[k] for k in z.files}


def main(base: str, cand: str, reps: int = 2000) -> None:
    a, b = load(base), load(cand)
    assert np.array_equal(a["bond"], b["bond"]) and np.array_equal(a["y"], b["y"]), "different rows"
    ok = np.isfinite(a["point"]) & np.isfinite(b["point"])
    y, w = a["y"], a["w"]
    da, db = w * np.abs(y - a["point"]), w * np.abs(y - b["point"])
    rng = np.random.default_rng(0)
    groups = {"all": ok, **{TIERS[t]: ok & (a["tier"] == t) for t in TIERS if (ok & (a["tier"] == t)).any()}}
    for g, m in groups.items():
        _, inv = np.unique(a["bond"][m], return_inverse=True)
        sa, sb, sw = (np.bincount(inv, weights=v[m]) for v in (da, db, w))
        counts = rng.multinomial(sw.size, np.full(sw.size, 1 / sw.size), size=reps)
        diff = (counts @ sb - counts @ sa) / (counts @ sw)  # candidate - base wMAE
        lo, hi = np.quantile(diff, [0.025, 0.975])
        base_w = sa.sum() / sw.sum()
        verdict = "BETTER" if hi < 0 else "WORSE" if lo > 0 else "no significant difference"
        print(
            f"{g:>4}: wMAE {base_w:.4f} -> {sb.sum() / sw.sum():.4f}  "
            f"diff 95% CI [{lo:+.4f}, {hi:+.4f}]  {verdict}"
        )
    for lv in [v for v in (80, 95) if f"hi{v}" in a and f"hi{v}" in b]:
        wa, wb = np.median((a[f"hi{lv}"] - a[f"lo{lv}"])[ok]), np.median((b[f"hi{lv}"] - b[f"lo{lv}"])[ok])
        print(f"median width {lv}%: {wa:.4f} -> {wb:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
