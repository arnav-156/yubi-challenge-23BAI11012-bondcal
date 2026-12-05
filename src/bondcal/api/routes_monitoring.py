"""POST /v1/observations (realised trades -> coverage + ACI) and GET /v1/monitoring/coverage."""

from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from bondcal.api.deps import Services, get_ready_services
from bondcal.api.security import require_api_key
from bondcal.contracts.api import ObservationRequest, ObservationResponse
from bondcal.errors import UnknownRequest
from bondcal.evaluation.metrics import coverage_band
from bondcal.logging import get_logger
from bondcal.storage import repositories as repo

router = APIRouter(prefix="/v1", tags=["monitoring"], dependencies=[Depends(require_api_key)])
log = get_logger("monitoring")


def _alerts(cov: dict[str, dict[str, float]], window: int) -> dict[str, dict[str, bool]]:
    """Coverage outside the binomial 3-sigma band once a tier has a full window of observations."""
    out: dict[str, dict[str, bool]] = {}
    for tier, c in cov.items():
        out[tier] = {}
        for lv in ("0.8", "0.95"):
            a = 1 - float(lv)
            sigma = math.sqrt(a * (1 - a) / max(c["n"], 1))
            alert = c["n"] >= window and abs(c[lv] - float(lv)) > 3 * sigma
            out[tier][lv] = alert
            if alert:
                log.warning("coverage alert", extra={"tier": tier, "status": f"{lv}:{c[lv]}"})
    return out


@router.post("/observations", status_code=201, response_model=ObservationResponse)
def observe(obs: ObservationRequest, svc: Services = Depends(get_ready_services)) -> dict[str, Any]:
    if svc.db is None:
        raise HTTPException(status_code=503, detail="audit database unavailable")
    req = repo.get_price_request(svc.db, obs.request_id)
    if req is None:
        raise UnknownRequest(f"no price request with id {obs.request_id}")
    if req["point_price"] is None:  # nonfinite/invalid output: nothing was priced
        raise HTTPException(status_code=409, detail="request was abstained; no interval to evaluate")
    y = obs.realized_price
    covered = {
        lv: bool(req[f"lower_{round(lv * 100)}"] <= y <= req[f"upper_{round(lv * 100)}"])
        for lv in (0.8, 0.95)
    }
    abs_error = abs(y - req["point_price"])
    repo.insert_observation(svc.db, obs.request_id, y, covered, abs_error)

    if svc.aci is not None and req["model_version"] == svc.engine.version:
        with svc.aci.lock:  # update + persist atomically, so concurrent observations save in order
            for lv, cov in covered.items():
                alpha_t, n = svc.aci.update(req["tier"], lv, cov)
                repo.upsert_calibration_state(svc.db, req["model_version"], req["tier"], lv, alpha_t, n)
    rolling = repo.rolling_coverage(svc.db, svc.engine.version, svc.settings.coverage_window)
    _alerts(rolling, svc.settings.coverage_window)
    return {
        "covered": {str(k): v for k, v in covered.items()},
        "abs_error": round(abs_error, 6),
        "rolling_coverage": {req["tier"]: rolling.get(req["tier"], {})},
    }


@router.get("/monitoring/coverage")
def monitoring(svc: Services = Depends(get_ready_services)) -> dict[str, Any]:
    window = svc.settings.coverage_window
    rolling = repo.rolling_coverage(svc.db, svc.engine.version, window) if svc.db else {}
    alerts = _alerts(rolling, window)
    tiers = {}
    for tier in ("T0", "T1", "T2", "T3"):
        c = rolling.get(tier, {"n": 0})
        tiers[tier] = {
            "n": c["n"],
            "coverage": {lv: c.get(lv) for lv in ("0.8", "0.95")},
            "band": {
                lv: [round(x, 6) for x in coverage_band(float(lv), max(c["n"], 1))] for lv in ("0.8", "0.95")
            },
            "alert": alerts.get(tier, {"0.8": False, "0.95": False}),
            "alpha_t": {str(lv): svc.aci.get(tier, lv) for lv in (0.8, 0.95)} if svc.aci else None,
            "n_updates": {str(lv): svc.aci.n_updates[(tier, lv)] for lv in (0.8, 0.95)} if svc.aci else None,
        }
    return {
        "model_version": svc.engine.version,
        "window": window,
        "adaptive": svc.settings.adaptive_conformal,
        "gamma": svc.settings.aci_gamma,
        "tiers": tiers,
    }
