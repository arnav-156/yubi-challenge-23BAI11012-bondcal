"""Canonical row schema (Kaggle Benchmark Bond Trade Price Challenge compatible)."""

from __future__ import annotations

N_HIST = 10

# trade_type codes as used by the Kaggle data: 2 = customer sell, 3 = customer buy, 4 = dealer-to-dealer
TRADE_TYPE_CODES: dict[str, int] = {"customer_sell": 2, "customer_buy": 3, "dealer": 4}
TRADE_TYPE_NAMES: dict[int, str] = {v: k for k, v in TRADE_TYPE_CODES.items()}
SIDE_SIGN: dict[int, int] = {2: -1, 3: 1, 4: 0}

STATIC_COLS = ["current_coupon", "time_to_maturity", "is_callable"]
TRADE_COLS = ["reporting_delay", "trade_size", "trade_type", "curve_based_price"]
HIST_FIELDS = [
    "received_time_diff_last",
    "trade_price_last",
    "trade_size_last",
    "trade_type_last",
    "curve_based_price_last",
]
HIST_COLS = [f"{f}{k}" for k in range(1, N_HIST + 1) for f in HIST_FIELDS]

TARGET_COL = "trade_price"
WEIGHT_COL = "weight"
ID_COL = "bond_id"

REQUIRED_COLS = [ID_COL, *STATIC_COLS, *TRADE_COLS]
CANONICAL_COLS = [ID_COL, TARGET_COL, WEIGHT_COL, *STATIC_COLS, *TRADE_COLS, *HIST_COLS]

# Columns that exist only in synthetic data for diagnostics. They must never reach the features.
HIDDEN_COLS = ["ts", "fair_price"]


def hist_col(field: str, k: int) -> str:
    return f"{field}{k}"
