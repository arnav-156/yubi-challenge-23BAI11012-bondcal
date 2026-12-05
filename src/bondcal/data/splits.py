"""Bond-grouped splits (no bond appears in two splits) and a time split for the drift study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondcal.contracts.rows import ID_COL


def bond_grouped_split(
    df: pd.DataFrame, fractions: tuple[float, ...] = (0.6, 0.2, 0.2), seed: int = 42
) -> list[pd.DataFrame]:
    """Split rows so that each bond_id lands in exactly one part. Deterministic for a seed."""
    bonds = np.sort(df[ID_COL].unique())
    rng = np.random.default_rng(seed)
    bonds = bonds[rng.permutation(bonds.size)]
    edges = np.round(np.cumsum((0.0, *fractions)) / sum(fractions) * bonds.size).astype(int)
    parts = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        part = df[df[ID_COL].isin(set(bonds[lo:hi]))]
        parts.append(part.reset_index(drop=True))
    return parts
