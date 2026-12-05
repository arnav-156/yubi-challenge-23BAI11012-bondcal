"""Single source of truth for model feature names (order = column order of X)."""

from bondcal.contracts.rows import N_HIST

RES_K = [f"res_{k}" for k in range(1, N_HIST + 1)]

FEATURE_NAMES: list[str] = [
    # static
    "current_coupon",
    "time_to_maturity",
    "is_callable",
    # trade context
    "log_size",
    "reporting_delay",
    "side_sign",
    "size_x_side",
    "tt_buy",
    "tt_sell",
    "tt_dealer",
    # liquidity
    "n_hist",
    "log_dt_last",
    "mean_log_gap",
    # market move
    "ref_move",
    "ref_move_rel",
    "last_vs_ref",
    # residual history
    *RES_K,
    "res_decay",
    "res_mean",
    "res_std",
    # history sides
    "hist_frac_buy",
    "hist_frac_sell",
    "last_side",
    "last_log_size",
    # side-specific history: dealer and customer trades print on different sides of the bid/ask
    "res_same_type",
    "log_dt_same_type",
    "res_last_dealer",
    "res_last_buy",
    "res_last_sell",
    # fixed-income transforms: a price residual means more spread on a short bond than a long one
    "ytm_ref",
    "mod_duration",
    "spread_last_bp",
    "spread_same_type_bp",
    "ref_vol",
]

FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}

# Binary / categorical features are excluded from the out-of-distribution range check.
OOD_EXCLUDE = {"is_callable", "side_sign", "tt_buy", "tt_sell", "tt_dealer", "last_side", "n_hist"}
