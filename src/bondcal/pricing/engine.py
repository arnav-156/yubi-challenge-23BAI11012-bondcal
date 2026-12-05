"""Pricing engine: validate -> features -> tier -> quantiles -> sort -> conformal widen -> nest
-> guards -> OOD -> explain. Shared by the CLI (frames) and the API (requests)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from bondcal.contracts.api import PriceRequest
from bondcal.contracts.rows import CANONICAL_COLS, N_HIST, TRADE_TYPE_CODES
from bondcal.features.builder import build_features, yield_and_duration
from bondcal.features.names import FEATURE_INDEX
from bondcal.features.tiers import TIER_LABELS, assign_tiers
from bondcal.models.quantile_gbm import LEVEL_PAIRS, MEDIAN_IDX, predict_quantiles
from bondcal.pricing.explain import top_contributions
from bondcal.pricing.ood import ood_features
from bondcal.pricing.postprocess import ABSTAIN_CALIBRATION, contain_and_nest, guard, sort_quantiles
from bondcal.registry.artifacts import Artifacts

AlphaFn = Callable[[str, float], float]


def request_to_row(req: PriceRequest) -> dict[str, Any]:
    """Map a validated API request onto one canonical-schema row (history already sorted)."""
    row: dict[str, Any] = dict.fromkeys(CANONICAL_COLS, np.nan)
    row.update(
        bond_id=req.bond.bond_id or "",
        weight=1.0,
        current_coupon=req.bond.current_coupon,
        time_to_maturity=req.bond.time_to_maturity,
        is_callable=float(req.bond.is_callable),
        reporting_delay=req.trade.reporting_delay,
        trade_size=req.trade.trade_size,
        trade_type=float(TRADE_TYPE_CODES[req.trade.trade_type]),
        curve_based_price=req.reference.curve_based_price,
    )
    for k, h in enumerate(req.history[:N_HIST], start=1):
        row[f"received_time_diff_last{k}"] = h.seconds_ago
        row[f"trade_price_last{k}"] = h.price
        row[f"trade_size_last{k}"] = h.size
        row[f"trade_type_last{k}"] = float(TRADE_TYPE_CODES[h.trade_type])
        row[f"curve_based_price_last{k}"] = h.curve_based_price
    return row


def requests_to_frame(reqs: Sequence[PriceRequest]) -> pd.DataFrame:
    return pd.DataFrame([request_to_row(r) for r in reqs], columns=CANONICAL_COLS)


class PricingEngine:
    def __init__(self, artifacts: Artifacts) -> None:
        self.art = artifacts
        self.card = artifacts.card
        self.tau = float(self.card["tau"])
        self.cuts = list(self.card["tier_cuts"])
        self.ood_ranges = self.card["ood_ranges"]
        self.levels = tuple(artifacts.calibrator.levels)

    @property
    def version(self) -> str:
        return self.art.version

    def features(self, df: pd.DataFrame) -> np.ndarray:
        return build_features(df, self.tau)

    def price_frame(
        self, df: pd.DataFrame, alpha_fn: AlphaFn | None = None, explain: bool = False
    ) -> dict[str, Any]:
        """Vectorised pricing of canonical rows. Abstained rows have NaN point/bounds."""
        X = self.features(df)
        tiers = assign_tiers(X, self.cuts)
        raw = predict_quantiles(self.art.boosters, X)
        qs, crossing = sort_quantiles(raw)
        ref = df["curve_based_price"].to_numpy(dtype=float)
        point = ref + qs[:, MEDIAN_IDX]
        cal = self.art.calibrator
        ood = ood_features(X, self.ood_ranges)
        w80 = qs[:, LEVEL_PAIRS[0.8][1]] - qs[:, LEVEL_PAIRS[0.8][0]]
        cells = cal.cells(tiers, np.array([bool(o) for o in ood], dtype=bool), w80)

        bounds = {}
        alphas: dict[float, np.ndarray] = {}
        for lv in self.levels:
            lo_i, hi_i = LEVEL_PAIRS[lv]
            q_hat = np.empty(len(df))
            a_used = np.full(len(df), 1.0 - lv)
            # ACI state is kept per liquidity tier and applied to the row's calibration cell
            for c, t in {(int(c), int(t)) for c, t in zip(cells, tiers, strict=True)}:
                m = (cells == c) & (tiers == t)
                a = alpha_fn(TIER_LABELS[t], lv) if alpha_fn else None
                q_hat[m] = cal.q_hat(lv, c, a)
                if a is not None:
                    a_used[m] = a
            q_hat = q_hat * cal.scale(qs[:, lo_i], qs[:, hi_i])
            bounds[lv] = (ref + qs[:, lo_i] - q_hat, ref + qs[:, hi_i] + q_hat)
            alphas[lv] = a_used
        bounds = contain_and_nest(point, bounds)
        reason = guard(point, bounds, np.isfinite(raw).all(axis=1))
        ok = np.array([r is None for r in reason], dtype=bool)
        # Audit keeps the point and the (possibly infinite) bounds of calibration abstentions, so a
        # realised trade can still feed ACI: an infinite interval covers (err = 0) and alpha_t climbs
        # back. Without this a tier whose alpha_t fell below 1/(n+1) would abstain forever.
        keep = ok | (reason == ABSTAIN_CALIBRATION)
        audit_point = np.where(keep, point, np.nan)
        audit_bounds = {
            lv: (np.where(keep, lo, np.nan), np.where(keep, hi, np.nan)) for lv, (lo, hi) in bounds.items()
        }
        point = np.where(ok, point, np.nan)
        bounds = {lv: (np.where(ok, lo, np.nan), np.where(ok, hi, np.nan)) for lv, (lo, hi) in bounds.items()}
        col = lambda name: X[:, FEATURE_INDEX[name]].astype(float)  # noqa: E731
        fair_ytm, _ = yield_and_duration(
            point, df["current_coupon"].to_numpy(dtype=float), df["time_to_maturity"].to_numpy(dtype=float)
        )

        out: dict[str, Any] = {
            "tier": tiers,
            "cell": cells,
            "point": point,
            "bounds": bounds,
            "alpha": alphas,
            "residual": qs[:, MEDIAN_IDX],
            "quantiles": qs,
            "reference": ref,
            "crossing_fixed": crossing,
            "tier_merged": np.array([cal.is_merged(int(c)) for c in cells], dtype=bool),
            "abstain_reason": reason,
            "abstained": ~ok,
            "audit_point": audit_point,
            "audit_bounds": audit_bounds,
            "ood_features": ood,
            **self._evidence(bounds, ood),
            "seconds_since_last": np.expm1(col("log_dt_last")),
            "n_hist": col("n_hist"),
            "same_type": np.isfinite(col("res_same_type")),
            "ref_ytm": col("ytm_ref"),
            "fair_ytm": fair_ytm * 100.0,
            "mod_duration": col("mod_duration"),
        }
        if explain:
            out["top_features"] = top_contributions(self.art.boosters[MEDIAN_IDX], X)
        return out

    def _evidence(self, bounds: dict, ood: list[list[str]]) -> dict[str, np.ndarray]:
        """Evidence grade from the calibrated 80% width, ranked against the calibration rows
        (percentile <= 50 strong, <= 90 moderate, else weak; any OOD feature caps it at weak).
        A descriptive label, not a probability: its held-out error and coverage are documented
        in MODEL_EVALUATION.md (decision D39). None for abstentions and older model cards."""
        n = len(ood)
        grid = self.card.get("width80_percentiles") or []
        if not grid or 0.8 not in bounds:
            return {"width_pct": np.full(n, np.nan), "evidence": np.full(n, None, dtype=object)}
        lo, hi = bounds[0.8]
        pct = np.interp(hi - lo, grid, np.linspace(0.0, 100.0, len(grid)))
        grade = np.select([pct <= 50.0, pct <= 90.0], ["strong", "moderate"], "weak").astype(object)
        grade[np.array([bool(o) for o in ood])] = "weak"
        grade[~np.isfinite(hi - lo)] = None
        return {"width_pct": np.where(np.isfinite(hi - lo), pct, np.nan), "evidence": grade}

    def price_requests(
        self, reqs: Sequence[PriceRequest], alpha_fn: AlphaFn | None = None, explain: bool = True
    ) -> list[dict[str, Any]]:
        """Price validated requests; one vectorised pass. Returns PriceResponse bodies without
        request_id / latency_ms (added by the caller). explain=False skips TreeSHAP (~4 ms/row)."""
        if not reqs:
            return []
        res = self.price_frame(requests_to_frame(reqs), alpha_fn=alpha_fn, explain=explain)
        out = []
        for i, req in enumerate(reqs):
            tier = TIER_LABELS[int(res["tier"][i])]
            abstained = bool(res["abstained"][i])
            intervals = None
            if not abstained:
                intervals = [
                    {
                        "level": lv,
                        "lower": _r(res["bounds"][lv][0][i]),
                        "upper": _r(res["bounds"][lv][1][i]),
                    }
                    for lv in req.levels
                ]
            out.append(
                {
                    "model_version": self.version,
                    "point_price": None if abstained else _r(res["point"][i]),
                    "intervals": intervals,
                    "liquidity_tier": tier,
                    "calibration": {
                        "method": "mondrian_cqr",
                        "adaptive": alpha_fn is not None,
                        # every calibrated level: any infinite one abstains the whole quote (D31)
                        "alpha_t": {str(lv): round(float(res["alpha"][lv][i]), 6) for lv in self.levels},
                    },
                    "flags": {
                        "ood": bool(res["ood_features"][i]),
                        "ood_features": res["ood_features"][i],
                        "abstained": abstained,
                        "abstain_reason": res["abstain_reason"][i],
                        "crossing_fixed": bool(res["crossing_fixed"][i]),
                        "tier_merged": bool(res["tier_merged"][i]),
                    },
                    "confidence": {
                        "evidence": res["evidence"][i],
                        "width_percentile": _opt(res["width_pct"][i], 1),
                        "seconds_since_last_trade": _opt(res["seconds_since_last"][i], 1),
                        "history_trades": int(res["n_hist"][i]),
                        "same_type_history": bool(res["same_type"][i]),
                    },
                    "explanation": {
                        "reference_price": _r(res["reference"][i]),
                        "reference_yield_pct": _opt(res["ref_ytm"][i], 4),
                        "fair_yield_pct": None if abstained else _opt(res["fair_ytm"][i], 4),
                        "spread_vs_curve_bp": None
                        if abstained
                        else _opt((res["fair_ytm"][i] - res["ref_ytm"][i]) * 100.0, 2),
                        "modified_duration": _opt(res["mod_duration"][i], 4),
                        "dv01": None
                        if abstained
                        else _opt(res["mod_duration"][i] * res["point"][i] / 1e4, 6),
                        "predicted_residual": _r(res["residual"][i])
                        if np.isfinite(res["residual"][i])
                        else None,
                        "top_features": res["top_features"][i] if explain else [],
                    },
                    # full-precision point and bounds for the audit log (both calibrated levels)
                    "_audit": {
                        "point_price": _f(res["audit_point"][i]),
                        **{
                            f"{side}_{round(lv * 100)}": _f(res["audit_bounds"][lv][j][i])
                            for lv in self.levels
                            for j, side in ((0, "lower"), (1, "upper"))
                        },
                    },
                }
            )
        return out


def _r(x: float) -> float:
    return round(float(x), 6)


def _opt(x: float, nd: int) -> float | None:
    return round(float(x), nd) if np.isfinite(x) else None


def _f(x: float) -> float | None:
    """NaN -> None (SQL NULL); ±inf kept (SQLite stores it; an infinite bound always covers)."""
    return None if np.isnan(x) else float(x)


def row_to_request_dict(row: pd.Series, levels: Sequence[float] = (0.8, 0.95)) -> dict[str, Any]:
    """Inverse adapter: canonical row -> JSON request body (used for parity checks and demos)."""
    names = {v: k for k, v in TRADE_TYPE_CODES.items()}
    hist = []
    for k in range(1, N_HIST + 1):
        dt = row.get(f"received_time_diff_last{k}")
        if dt is None or not np.isfinite(dt):
            break
        hist.append(
            {
                "seconds_ago": float(dt),
                "price": float(row[f"trade_price_last{k}"]),
                "size": float(row[f"trade_size_last{k}"]),
                "trade_type": names[int(row[f"trade_type_last{k}"])],
                "curve_based_price": float(row[f"curve_based_price_last{k}"]),
            }
        )
    return {
        "bond": {
            "bond_id": str(row["bond_id"]),
            "current_coupon": float(row["current_coupon"]),
            "time_to_maturity": float(row["time_to_maturity"]),
            "is_callable": bool(row["is_callable"]),
        },
        "trade": {
            "trade_size": float(row["trade_size"]),
            "trade_type": names[int(row["trade_type"])],
            "reporting_delay": float(row["reporting_delay"]),
        },
        "reference": {"curve_based_price": float(row["curve_based_price"])},
        "history": hist,
        "levels": list(levels),
    }
