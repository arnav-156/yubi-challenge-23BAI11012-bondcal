"""Pure feature builder shared by training and serving (prevents training/serving skew).

Invariant: the features of a row depend only on that row's own columns (no cross-row state).
Inputs are canonical-schema columns; hidden diagnostic columns (ts, fair_price) are never read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondcal.contracts.rows import N_HIST
from bondcal.features.names import FEATURE_INDEX, FEATURE_NAMES


def _hist(df: pd.DataFrame, field: str) -> np.ndarray:
    return np.column_stack([df[f"{field}{k}"].to_numpy(dtype=float) for k in range(1, N_HIST + 1)])


def _nanmean(a: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Row-wise (weighted) mean ignoring NaN; NaN where a row has no valid entries."""
    valid = ~np.isnan(a)
    w = np.where(valid, 1.0 if w is None else w, 0.0)
    den = w.sum(axis=1)
    num = (np.where(valid, a, 0.0) * w).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def build_features(df: pd.DataFrame, tau: float) -> np.ndarray:
    """Return float32 matrix (n_rows, len(FEATURE_NAMES)). Missing values are NaN, never inf."""
    n = len(df)
    X = np.full((n, len(FEATURE_NAMES)), np.nan)

    def put(name: str, values: np.ndarray) -> None:
        X[:, FEATURE_INDEX[name]] = values

    ref = df["curve_based_price"].to_numpy(dtype=float)
    size = df["trade_size"].to_numpy(dtype=float)
    ttype = df["trade_type"].to_numpy(dtype=float)
    side = np.select([ttype == 3, ttype == 2], [1.0, -1.0], 0.0)

    put("current_coupon", df["current_coupon"].to_numpy(dtype=float))
    put("time_to_maturity", df["time_to_maturity"].to_numpy(dtype=float))
    put("is_callable", df["is_callable"].to_numpy(dtype=float))
    put("log_size", np.log(size))
    put("reporting_delay", df["reporting_delay"].to_numpy(dtype=float))
    put("side_sign", side)
    put("size_x_side", side * np.log(size))
    put("tt_buy", (ttype == 3).astype(float))
    put("tt_sell", (ttype == 2).astype(float))
    put("tt_dealer", (ttype == 4).astype(float))

    dt = _hist(df, "received_time_diff_last")
    px = _hist(df, "trade_price_last")
    rf = _hist(df, "curve_based_price_last")
    sz = _hist(df, "trade_size_last")
    tt = _hist(df, "trade_type_last")
    present = ~np.isnan(dt)
    n_hist = present.sum(axis=1).astype(float)
    has = n_hist > 0

    put("n_hist", n_hist)
    put("log_dt_last", np.log1p(dt[:, 0]))
    gaps = np.diff(np.column_stack([np.zeros(n), dt]), axis=1)
    put("mean_log_gap", _nanmean(np.log1p(np.clip(gaps, 0.0, None))))

    put("ref_move", ref - rf[:, 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        put("ref_move_rel", (ref - rf[:, 0]) / rf[:, 0])
    put("last_vs_ref", px[:, 0] - ref)

    res = px - rf
    for k in range(N_HIST):
        X[:, FEATURE_INDEX[f"res_{k + 1}"]] = res[:, k]
    w = np.exp(-np.clip(dt - dt[:, [0]], 0.0, None) / tau)
    put("res_decay", _nanmean(res, w))
    put("res_mean", _nanmean(res))
    with np.errstate(invalid="ignore"):
        mean = _nanmean(res)
        var = _nanmean((res - mean[:, None]) ** 2)
    put("res_std", np.where(n_hist >= 2, np.sqrt(var), np.nan))

    put(
        "hist_frac_buy",
        np.where(has, _nanmean(np.where(present, (tt == 3).astype(float), np.nan)), np.nan),
    )
    put(
        "hist_frac_sell",
        np.where(has, _nanmean(np.where(present, (tt == 2).astype(float), np.nan)), np.nan),
    )
    put(
        "last_side",
        np.select([tt[:, 0] == 3, tt[:, 0] == 2, tt[:, 0] == 4], [1.0, -1.0, 0.0], np.nan),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        put("last_log_size", np.log(sz[:, 0]))

    put("res_same_type", _first_where(res, present & (tt == ttype[:, None])))
    put("log_dt_same_type", np.log1p(_first_where(dt, present & (tt == ttype[:, None]))))
    for name, code in (("res_last_dealer", 4), ("res_last_buy", 3), ("res_last_sell", 2)):
        put(name, _first_where(res, present & (tt == code)))

    # fixed-income transforms of the reference (curve) price: yield, duration, spread-space residuals
    ytm, dur = yield_and_duration(
        ref, df["current_coupon"].to_numpy(dtype=float), df["time_to_maturity"].to_numpy(dtype=float)
    )
    put("ytm_ref", ytm * 100.0)
    put("mod_duration", dur)
    with np.errstate(invalid="ignore", divide="ignore"):
        bp = -1e4 / (dur * ref)  # price points -> spread bp vs the curve (rich = negative)
        put("spread_last_bp", bp * (px[:, 0] - ref))
        put("spread_same_type_bp", bp * X[:, FEATURE_INDEX["res_same_type"]])
        put("ref_vol", _nanmean(np.abs(np.diff(np.column_stack([ref, rf]), axis=1))))

    X[~np.isfinite(X)] = np.nan
    return X.astype(np.float32)


def yield_and_duration(price: np.ndarray, coupon: np.ndarray, years: np.ndarray, iters: int = 30):
    """Semiannual yield-to-maturity (decimal) and modified duration (years) of a bullet bond
    priced at `price` (% of par) with annual `coupon` (%), solved by vectorised Newton steps.
    Fractional periods and accrued interest are ignored (feature-grade accuracy). NaN if unsolved."""
    n = np.clip(2.0 * years, 1e-3, None)
    c = coupon / 2.0
    y = np.clip(coupon / 100.0, 0.005, None)
    for i in range(iters + 1):
        d = 1.0 + y / 2.0
        v = d**-n
        pv = 2.0 * c * (1.0 - v) / y + 100.0 * v
        dpv = 2.0 * c * (n * v / (2.0 * d) / y - (1.0 - v) / y**2) - 100.0 * n * v / (2.0 * d)
        with np.errstate(invalid="ignore"):
            if i == iters or not np.any(np.abs(pv - price) >= 1e-9 * np.abs(price)):
                break  # converged (NaN rows never converge but cannot change either)
        y = np.clip(y - (pv - price) / dpv, 1e-4, 1.0)
    ok = (np.abs(pv - price) < 1e-4 * price) & (years > 0)
    return np.where(ok, y, np.nan), np.where(ok, -dpv / price, np.nan)


def _first_where(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per row, the most recent history value (lowest slot) where mask holds; NaN if none."""
    idx = mask.argmax(axis=1)
    return np.where(mask.any(axis=1), a[np.arange(a.shape[0]), idx], np.nan)


def fit_tau(df: pd.DataFrame) -> float:
    """Decay scale for res_decay: median gap between consecutive trades on training rows."""
    dt = df["received_time_diff_last1"].to_numpy(dtype=float)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    return float(np.median(dt)) if dt.size else 86_400.0
