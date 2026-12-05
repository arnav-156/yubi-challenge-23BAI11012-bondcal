"""Seeded synthetic data-generating process in the Kaggle row schema (BLUEPRINT 3.3).

Structure:
* rate factor r_t: daily random walk, volatility multiplied by `shift_mult` from `shift_frac` of the
  timeline onwards (regime shift);
* bond yield = r_t + rating spread + static bond bias + idiosyncratic OU spread;
* fair price = discounted annual coupons (callable bonds lose part of their premium);
* trade arrivals: Poisson per bond with LogNormal intensity (heavy tail -> many illiquid bonds);
* observed price = fair + side * half_spread(size) + heavy-tailed noise, noise and spread larger for
  illiquid bonds (heteroscedastic);
* curve_based_price = curve-only price with a one-day lag that does NOT see the bond bias, the OU
  spread or the call feature, so the residual over the reference is persistent and learnable.

Hidden columns `ts` (seconds from start) and `fair_price` are for diagnostics only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bondcal.contracts.rows import HIST_FIELDS, N_HIST, SIDE_SIGN

SECONDS_PER_DAY = 86_400.0
RATING_SPREADS = np.array([0.006, 0.012, 0.022, 0.040])


@dataclass(frozen=True)
class SyntheticConfig:
    n_bonds: int = 1500
    n_trades: int = 60_000
    horizon_days: int = 500
    seed: int = 42
    r0: float = 0.045
    rate_vol: float = 0.0005  # daily
    ou_kappa: float = 0.02  # daily mean reversion
    ou_vol: float = 0.0003  # daily
    shift_frac: float = 0.7
    shift_mult: float = 2.5
    ref_lag_days: float = 1.0


def bond_price(coupon_pct: np.ndarray, ttm: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Price (% of par) of an annual-coupon bond; cash flows at ttm, ttm-1, ... > 0."""
    j = np.arange(0, 101)[None, :]
    t = ttm[:, None] - j
    mask = t > 0
    disc = np.where(mask, (1.0 + y[:, None]) ** (-np.where(mask, t, 0.0)), 0.0)
    return coupon_pct * disc.sum(axis=1) + 100.0 * (1.0 + y) ** (-ttm)


def generate(cfg: SyntheticConfig | None = None) -> pd.DataFrame:
    """Generate a trade-level DataFrame in canonical schema plus hidden `ts`, `fair_price`."""
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    n_b, horizon = cfg.n_bonds, cfg.horizon_days
    days = np.arange(horizon)
    regime = np.where(days < cfg.shift_frac * horizon, 1.0, cfg.shift_mult)

    rates = cfg.r0 + np.cumsum(rng.normal(0.0, cfg.rate_vol * regime))

    ou = np.zeros((n_b, horizon))
    shocks = rng.normal(0.0, 1.0, size=(n_b, horizon)) * cfg.ou_vol
    ou[:, 0] = rng.normal(0.0, cfg.ou_vol / np.sqrt(2 * cfg.ou_kappa), size=n_b)
    for d in range(1, horizon):
        ou[:, d] = ou[:, d - 1] * (1.0 - cfg.ou_kappa) + shocks[:, d]

    coupon = np.round(rng.uniform(1.0, 10.0, n_b) * 8) / 8
    maturity0 = rng.uniform(horizon / 365.0 + 0.5, 30.0, n_b)
    rating = rng.choice(4, size=n_b, p=[0.2, 0.35, 0.3, 0.15])
    bias = rng.normal(0.0, 0.0015, n_b)
    callable_ = rng.random(n_b) < 0.25

    lam = rng.lognormal(0.0, 1.3, n_b)
    lam *= cfg.n_trades / (lam.sum() * horizon)  # trades per day
    liq = lam / np.median(lam)
    noise_sd = 0.05 + 0.35 / (1.0 + liq)
    half_spread = 0.05 + 0.25 / (1.0 + liq)

    counts = rng.poisson(lam * horizon)
    counts[counts == 0] = 1  # every bond trades at least once (its first trade has no history)
    b = np.repeat(np.arange(n_b), counts)
    t_days = rng.uniform(0.0, horizon, b.size)
    n = b.size

    day = np.minimum(t_days.astype(int), horizon - 1)
    ref_day = np.clip((t_days - cfg.ref_lag_days).astype(int), 0, horizon - 1)
    ttm = maturity0[b] - t_days / 365.0

    y_fair = rates[day] + RATING_SPREADS[rating[b]] + bias[b] + ou[b, day]
    fair = bond_price(coupon[b], ttm, y_fair)
    call_premium = np.maximum(fair - 100.0, 0.0)
    fair = np.where(callable_[b], fair - 0.4 * call_premium, fair)

    y_ref = rates[ref_day] + RATING_SPREADS[rating[b]]
    ref = bond_price(coupon[b], ttm, y_ref)

    size = np.clip(np.round(rng.lognormal(np.log(2e5), 1.2, n), -3), 1e3, 5e7)
    ttype = rng.choice([2, 3, 4], size=n, p=[0.35, 0.35, 0.30])
    side = np.vectorize(SIDE_SIGN.get)(ttype)
    hs = half_spread[b] * np.clip((1e6 / size) ** 0.2, 0.3, 3.0)
    noise = rng.standard_t(5, n) / np.sqrt(5.0 / 3.0) * noise_sd[b]
    price = fair + side * hs + noise

    df = pd.DataFrame(
        {
            "bond_id": np.char.add("BOND-", np.char.zfill(b.astype(str), 4)),
            "ts": t_days * SECONDS_PER_DAY,
            "trade_price": price,
            "fair_price": fair,
            "current_coupon": coupon[b],
            "time_to_maturity": ttm,
            "is_callable": callable_[b].astype(int),
            "reporting_delay": np.round(rng.exponential(60.0, n), 1),
            "trade_size": size,
            "trade_type": ttype,
            "curve_based_price": ref,
        }
    )
    df = df.sort_values(["bond_id", "ts"], kind="mergesort").reset_index(drop=True)
    df = add_history(df)
    df = df.sort_values(["ts", "bond_id"], kind="mergesort").reset_index(drop=True)
    return df


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the previous N_HIST trades of the same bond (df must be sorted by bond_id, ts)."""
    g = df.groupby("bond_id", sort=False)
    src = {
        "received_time_diff_last": None,
        "trade_price_last": "trade_price",
        "trade_size_last": "trade_size",
        "trade_type_last": "trade_type",
        "curve_based_price_last": "curve_based_price",
    }
    cols: dict[str, pd.Series] = {}
    for k in range(1, N_HIST + 1):
        ts_k = g["ts"].shift(k)
        for field in HIST_FIELDS:
            name = f"{field}{k}"
            if field == "received_time_diff_last":
                cols[name] = df["ts"] - ts_k
            else:
                cols[name] = g[src[field]].shift(k).astype(float)
    hist = pd.DataFrame(cols, index=df.index)
    dt_days = (hist["received_time_diff_last1"] / SECONDS_PER_DAY).clip(upper=30.0).fillna(30.0)
    weight = np.sqrt(dt_days + 1e-3)
    out = pd.concat([df, hist], axis=1)
    out["weight"] = weight / weight.mean()
    return out
