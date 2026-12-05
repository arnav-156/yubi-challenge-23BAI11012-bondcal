"""GET /v1/models/current and its report images."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from bondcal.api.deps import Services, get_ready_services, get_services
from bondcal.api.security import require_api_key

router = APIRouter(prefix="/v1/models", tags=["models"], dependencies=[Depends(require_api_key)])
REPORTS = {"calibration_curve.png", "drift.png", "drift_80.png", "coverage_by_tier.png", "width_by_tier.png"}


@router.get("/current")
def current(svc: Services = Depends(get_ready_services)) -> dict[str, Any]:
    card = svc.engine.card
    keys = (
        "model_version",
        "trained_at",
        "data_fingerprint",
        "artifact_sha256",
        "train_rows",
        "calib_rows",
        "tier_cuts",
        "tier_cuts_seconds",
        "calib_tier_counts",
        "calib_groups",
        "quantiles",
        "levels",
        "feature_names",
        "metrics",
        "best_iterations",
        "tau",
    )
    return {k: card.get(k) for k in keys}


@router.get("/current/reports/{name}")
def report(name: str, svc: Services = Depends(get_services)) -> FileResponse:
    path = svc.settings.reports_dir / name
    if name not in REPORTS or not path.is_file():
        raise HTTPException(status_code=404, detail=f"report {name} not found")
    return FileResponse(path, media_type="image/png")
