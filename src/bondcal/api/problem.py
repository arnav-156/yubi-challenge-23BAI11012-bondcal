"""RFC 9457 problem+json responses and the single domain-exception -> HTTP mapping."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from bondcal.errors import (
    ArtifactTampered,
    BondcalError,
    DuplicateObservation,
    ModelNotReady,
    UnknownRequest,
    ValidationFailed,
)
from bondcal.logging import request_id_var

MEDIA = "application/problem+json"

_DOMAIN = {
    ValidationFailed: (422, "validation", "Invalid request"),
    ModelNotReady: (503, "model-not-ready", "Model not ready"),
    ArtifactTampered: (503, "artifact-tampered", "Model artifacts failed integrity check"),
    UnknownRequest: (404, "unknown-request", "Unknown request_id"),
    DuplicateObservation: (409, "duplicate-observation", "Observation already recorded"),
}


def problem(status: int, slug: str, title: str, detail: str, errors: list[dict] | None = None) -> dict:
    body: dict[str, Any] = {
        "type": f"https://bondcal/errors/{slug}",
        "title": title,
        "status": status,
        "detail": detail,
        "request_id": request_id_var.get(),
    }
    if errors is not None:
        body["errors"] = errors
    return body


def problem_response(
    status: int,
    slug: str,
    title: str,
    detail: str,
    errors: list[dict] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        problem(status, slug, title, detail, errors), status_code=status, media_type=MEDIA, headers=headers
    )


def validation_errors(exc_errors: list[dict]) -> list[dict]:
    out = []
    for e in exc_errors:
        loc = list(e.get("loc", ()))
        if loc and loc[0] == "body":
            loc = loc[1:]
        msg = str(e.get("msg", "invalid"))
        out.append({"loc": loc, "msg": msg.removeprefix("Value error, ")})
    return out


def install_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        errs = validation_errors(exc.errors())
        return problem_response(422, "validation", "Invalid request", f"{len(errs)} validation errors", errs)

    @app.exception_handler(BondcalError)
    async def _domain(_: Request, exc: BondcalError) -> JSONResponse:
        status, slug, title = _DOMAIN.get(type(exc), (500, "internal", "Internal error"))
        errors = exc.errors if isinstance(exc, ValidationFailed) else None
        return problem_response(status, slug, title, str(exc), errors)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return problem_response(
            exc.status_code, "http", str(exc.detail), str(exc.detail), headers=getattr(exc, "headers", None)
        )
