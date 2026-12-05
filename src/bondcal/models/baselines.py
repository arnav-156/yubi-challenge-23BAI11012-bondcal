"""Rule-based baselines. All return a price (% of par) from the canonical frame and features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondcal.features.names import FEATURE_INDEX


def reference(df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    return df["curve_based_price"].to_numpy(dtype=float)


def last_trade(df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    last = df["trade_price_last1"].to_numpy(dtype=float)
    return np.where(np.isfinite(last), last, reference(df, X))


def reference_plus_last_residual(df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    res = X[:, FEATURE_INDEX["res_1"]].astype(float)
    return reference(df, X) + np.nan_to_num(res, nan=0.0)


def reference_plus_decayed_residual(df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    res = X[:, FEATURE_INDEX["res_decay"]].astype(float)
    return reference(df, X) + np.nan_to_num(res, nan=0.0)


BASELINES = {
    "last_trade": last_trade,
    "reference": reference,
    "reference_plus_last_residual": reference_plus_last_residual,
    "reference_plus_decayed_residual": reference_plus_decayed_residual,
}
