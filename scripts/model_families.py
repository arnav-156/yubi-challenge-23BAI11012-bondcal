"""Point-model comparison on the VALIDATION split: LightGBM (adopted) vs XGBoost vs CatBoost, and
LightGBM on a spread-space target (residual / DV01, mapped back with the row's DV01).

Usage: uv run --with xgboost --with catboost python scripts/model_families.py lgb|lgb_bp|xgb|cat
Experiment-only: the extra libraries are not project dependencies. Each family fits the median
(q = 0.5, pinball loss) residual model on train_e with early stopping on the same bond-grouped
internal split as bondcal.models.quantile_gbm, then predicts val. Predictions are saved in the
scripts/compare.py format (point only):
`compare.py E4_side_trees4000 FAM_xgb` gives the paired bond bootstrap.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from bondcal.features.builder import build_features
from bondcal.pipeline import residual_target
from bondcal.registry.artifacts import load_artifacts

sys.path.insert(0, str(Path(__file__).parent))
from cache_dev import PROFILE, dev_splits  # noqa: E402

EXP = Path("data/kaggle/experiments")
ROUNDS, LR, STOP, SEED = 4000, 0.05, 50, 42


def inner_val_mask(groups: np.ndarray) -> np.ndarray:
    """Same bond-grouped early-stopping split as train_quantile_models (seed 42, 10% of bonds)."""
    rng = np.random.default_rng(SEED)
    uniq = np.sort(np.unique(groups))
    val_bonds = set(uniq[rng.permutation(uniq.size)[: max(1, uniq.size // 10)]])
    return np.fromiter((g in val_bonds for g in groups), bool, len(groups))


def fit_predict(fam: str, Xtr, ytr, Xes, yes, Xval):
    if fam == "lgb":
        import lightgbm as lgb

        from bondcal.features.names import FEATURE_NAMES
        from bondcal.models.quantile_gbm import DEFAULT_PARAMS, _lgb_params

        p = {**DEFAULT_PARAMS, **PROFILE["model"]}
        dtr = lgb.Dataset(Xtr, ytr, feature_name=FEATURE_NAMES)
        b = lgb.train(
            _lgb_params(p, 0.5),
            dtr,
            ROUNDS,
            valid_sets=[lgb.Dataset(Xes, yes, reference=dtr)],
            callbacks=[lgb.early_stopping(STOP, verbose=False)],
        )
        return b.predict(Xval, num_iteration=b.best_iteration), b.best_iteration
    if fam == "xgb":
        import xgboost as xgb

        params = {
            "objective": "reg:quantileerror",
            "quantile_alpha": 0.5,
            "eta": LR,
            "max_depth": 0,
            "max_leaves": 63,
            "grow_policy": "lossguide",
            "min_child_weight": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "lambda": 1.0,
            "tree_method": "hist",
            "nthread": 6,
            "seed": SEED,
        }
        dtr, des = xgb.DMatrix(Xtr, ytr), xgb.DMatrix(Xes, yes)
        b = xgb.train(
            params, dtr, ROUNDS, evals=[(des, "es")], early_stopping_rounds=STOP, verbose_eval=False
        )
        return b.predict(xgb.DMatrix(Xval), iteration_range=(0, b.best_iteration + 1)), b.best_iteration + 1
    import catboost as cb

    m = cb.CatBoostRegressor(
        loss_function="Quantile:alpha=0.5",
        iterations=ROUNDS,
        learning_rate=LR,
        depth=6,  # symmetric trees: 64 leaves, the size of the LightGBM trees
        l2_leaf_reg=1.0,
        subsample=0.8,
        bootstrap_type="Bernoulli",
        rsm=0.8,
        random_seed=SEED,
        thread_count=6,
        od_type="Iter",
        od_wait=STOP,
        verbose=False,
        allow_writing_files=False,
    )
    m.fit(Xtr, ytr, eval_set=(Xes, yes), use_best_model=True)
    return m.predict(Xval), m.get_best_iteration() + 1


def dv01(X, df):
    """Price points per bp of yield (modified duration x price / 1e4); median where unsolved."""
    from bondcal.features.names import FEATURE_INDEX

    s = X[:, FEATURE_INDEX["mod_duration"]] * df["curve_based_price"].to_numpy(float) / 1e4
    return np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s))


def main(fam: str) -> None:
    train_e, _calib, val = dev_splits()
    tau = float(load_artifacts(EXP / "dev_art").card["tau"])  # same tau as the LightGBM dev model
    X, y = build_features(train_e, tau), residual_target(train_e)
    es = inner_val_mask(train_e["bond_id"].to_numpy())
    t0 = time.perf_counter()
    Xv = build_features(val, tau)
    if fam == "lgb_bp":  # hybrid DCF: learn the residual in spread bp, convert back with DV01
        s, sv = dv01(X, train_e), dv01(Xv, val)
        pred, iters = fit_predict("lgb", X[~es], y[~es] / s[~es], X[es], y[es] / s[es], Xv)
        pred = pred * sv
    else:
        pred, iters = fit_predict(fam, X[~es], y[~es], X[es], y[es], Xv)
    secs = time.perf_counter() - t0
    with np.load(EXP / "E4_side_trees4000.npz") as z:
        base = {k: z[k] for k in ("bond", "y", "w", "tier")}
    assert np.allclose(base["y"], val["trade_price"].to_numpy(float)), (
        "row order differs from E4_side_trees4000.npz"
    )
    point = val["curve_based_price"].to_numpy(float) + pred
    np.savez_compressed(EXP / f"FAM_{fam}.npz", **base, point=point, resid=pred)
    w, yv = base["w"], base["y"]
    print(f"{fam}: trees {iters}, fit {secs:.0f}s, val wMAE {np.sum(w * np.abs(yv - point)) / w.sum():.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
