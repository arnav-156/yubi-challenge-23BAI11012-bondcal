"""Load the Kaggle Benchmark Bond Trade Price Challenge train.csv into the canonical schema."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bondcal.contracts.rows import CANONICAL_COLS, ID_COL


def load_kaggle(path: str | Path) -> pd.DataFrame:
    """Read Kaggle train.csv; unknown columns are dropped, numeric columns cast to float."""
    df = pd.read_csv(path)
    df = df[[c for c in CANONICAL_COLS if c in df.columns]].copy()
    df[ID_COL] = "K-" + df[ID_COL].astype(str)
    for col in df.columns:
        if col != ID_COL:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def load_rows(path: str | Path) -> pd.DataFrame:
    """Load any canonical-schema CSV (Kaggle or adapter output). Extra columns are ignored."""
    df = pd.read_csv(path)
    keep = [c for c in df.columns if c in CANONICAL_COLS or c in ("ts", "fair_price")]
    df = df[keep].copy()
    if ID_COL in df.columns:
        df[ID_COL] = df[ID_COL].astype(str)
    return df
