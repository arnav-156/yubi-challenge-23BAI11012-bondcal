"""FastAPI application: loads + verifies artifacts at startup, serves /v1 and the static UI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from bondcal.api import routes_models, routes_monitoring, routes_price
from bondcal.api.deps import Services
from bondcal.api.middleware import RequestContextMiddleware
from bondcal.api.problem import install_handlers, problem_response
from bondcal.config import Settings
from bondcal.conformal.aci import ACIState
from bondcal.errors import ArtifactTampered, ModelNotReady
from bondcal.logging import configure_logging, get_logger
from bondcal.pricing.engine import PricingEngine
from bondcal.registry.artifacts import load_artifacts
from bondcal.storage import repositories as repo
from bondcal.storage.db import Database

STATIC = Path(__file__).resolve().parents[1] / "ui" / "static"
log = get_logger("app")


def load_services(settings: Settings) -> Services:
    svc = Services(settings=settings)
    try:
        svc.db = Database(settings.db_path)
    except Exception as e:  # noqa: BLE001 - the service can still quote without its audit DB
        log.error("database unavailable: %s", e)
    try:
        svc.engine = PricingEngine(load_artifacts(Path(settings.artifact_dir)))
    except (ModelNotReady, ArtifactTampered) as e:
        svc.load_error = f"{type(e).__name__}: {e}"
        log.error("model not loaded: %s", svc.load_error)
        return svc
    svc.aci = ACIState(svc.engine.levels, settings.aci_gamma)
    if svc.db is not None:
        repo.register_model(svc.db, svc.engine.card, str(settings.artifact_dir))
        for row in repo.load_calibration_state(svc.db, svc.engine.version):
            svc.aci.set(row["tier"], row["level"], row["alpha_t"], row["n_updates"])
    log.info("model %s loaded", svc.engine.version)
    return svc


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = load_services(settings)
        yield
        if app.state.services.db is not None:
            app.state.services.db.close()

    app = FastAPI(
        title="bondcal",
        version="1.0.0",
        lifespan=lifespan,
        description="Illiquid bond pricing with Mondrian CQR intervals and adaptive calibration.",
    )
    app.add_middleware(RequestContextMiddleware)
    install_handlers(app)
    app.include_router(routes_price.router)
    app.include_router(routes_monitoring.router)
    app.include_router(routes_models.router)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"], response_model=None)
    def ready() -> Any:
        svc: Services = app.state.services
        db_ok = svc.db is not None and svc.db.ping()
        if svc.engine is None or not db_ok:
            detail = svc.load_error or ("database unavailable" if not db_ok else "model not loaded")
            return problem_response(503, "not-ready", "Service not ready", detail)
        return JSONResponse({"status": "ready", "model_version": svc.engine.version})

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
