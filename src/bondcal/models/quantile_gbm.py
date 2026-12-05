"""Five LightGBM quantile boosters on the residual target (trade_price - curve_based_price)."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

from bondcal.features.names import FEATURE_NAMES

QUANTILES: tuple[float, ...] = (0.025, 0.10, 0.50, 0.90, 0.975)
LEVEL_PAIRS: dict[float, tuple[int, int]] = {0.8: (1, 3), 0.95: (0, 4)}  # indices into QUANTILES
MEDIAN_IDX = 2

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "num_threads": 4,
    "seed": 42,
    "early_stopping_rounds": 50,
}


def _lgb_params(p: dict[str, Any], alpha: float) -> dict[str, Any]:
    params = {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "learning_rate": p["learning_rate"],
        "num_leaves": p["num_leaves"],
        "min_data_in_leaf": p["min_child_samples"],
        "bagging_fraction": p["subsample"],
        "bagging_freq": p["subsample_freq"],
        "feature_fraction": p["colsample_bytree"],
        "lambda_l2": p["reg_lambda"],
        "num_threads": p["num_threads"],
        "seed": p["seed"],
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    # LightGBM 4.7 refuses monotone_constraints with objective="quantile" (decision D15).
    return params


def train_quantile_models(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    params: dict[str, Any] | None = None,
) -> list[lgb.Booster]:
    """Train one booster per quantile with early stopping on a bond-grouped internal validation split."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = np.random.default_rng(p["seed"])
    uniq = np.sort(np.unique(groups))
    val_bonds = set(uniq[rng.permutation(uniq.size)[: max(1, uniq.size // 10)]])
    is_val = np.fromiter((g in val_bonds for g in groups), bool, len(groups))

    boosters = []
    for q in QUANTILES:
        dtrain = lgb.Dataset(X[~is_val], y[~is_val], feature_name=FEATURE_NAMES, free_raw_data=False)
        dval = lgb.Dataset(X[is_val], y[is_val], reference=dtrain)
        booster = lgb.train(
            _lgb_params(p, q),
            dtrain,
            num_boost_round=p["n_estimators"],
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)],
        )
        # Re-materialise at the best iteration so the saved text model is exactly what is served.
        boosters.append(lgb.Booster(model_str=booster.model_to_string(num_iteration=booster.best_iteration)))
    return boosters


def predict_quantiles(boosters: list[lgb.Booster], X: np.ndarray) -> np.ndarray:
    """Raw (unsorted) residual quantiles, shape (n, len(QUANTILES)). Thread count does not change
    predictions; one thread is fastest for small inputs (API), four for frames."""
    threads = 1 if len(X) < 64 else 4
    return np.column_stack([b.predict(X, num_threads=threads) for b in boosters]).astype(float)
