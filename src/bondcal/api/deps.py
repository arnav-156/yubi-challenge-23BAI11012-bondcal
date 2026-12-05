"""Service container held on app.state and its FastAPI dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from bondcal.config import Settings
from bondcal.conformal.aci import ACIState
from bondcal.errors import ModelNotReady
from bondcal.pricing.engine import PricingEngine
from bondcal.storage.db import Database


@dataclass
class Services:
    settings: Settings
    db: Database | None = None
    engine: PricingEngine | None = None
    aci: ACIState | None = None
    load_error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def alpha_fn(self):
        if not self.settings.adaptive_conformal or self.aci is None:
            return None
        return self.aci.get


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_ready_services(request: Request) -> Services:
    svc: Services = request.app.state.services
    if svc.engine is None:
        raise ModelNotReady(svc.load_error or "model not loaded")
    return svc
