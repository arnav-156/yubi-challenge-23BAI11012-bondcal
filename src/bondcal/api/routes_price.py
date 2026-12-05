"""POST /v1/price and /v1/price/batch."""

from __future__ import annotations

import sqlite3
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError

from bondcal.api.deps import Services, get_ready_services
from bondcal.api.problem import problem, validation_errors
from bondcal.api.security import require_api_key
from bondcal.contracts.api import BatchRequest, BatchResponse, PriceRequest, PriceResponse
from bondcal.logging import get_logger, request_id_var
from bondcal.storage.db import utcnow
from bondcal.storage.repositories import insert_price_request

router = APIRouter(prefix="/v1", tags=["pricing"], dependencies=[Depends(require_api_key)])
log = get_logger("pricing")
MAX_BATCH = 1000


def _finalize(
    svc: Services, req: PriceRequest, body: dict[str, Any], latency_ms: float, request_id: str | None = None
) -> dict[str, Any]:
    """Attach request_id/latency, write the audit row (best effort: the quote beats the audit)."""
    audit = body.pop("_audit")
    body["request_id"] = request_id or str(uuid.uuid4())
    body["latency_ms"] = round(latency_ms, 3)
    flags = body["flags"]
    log.info(
        "priced",
        extra={
            "model_version": body["model_version"],
            "tier": body["liquidity_tier"],
            "latency_ms": body["latency_ms"],
            "abstained": flags["abstained"],
            "ood": flags["ood"],
        },
    )
    if svc.db is not None:
        try:
            insert_price_request(
                svc.db,
                {
                    "id": body["request_id"],
                    "created_at": utcnow(),
                    "model_version": body["model_version"],
                    "bond_id": req.bond.bond_id,
                    "tier": body["liquidity_tier"],
                    "point_price": body["point_price"],
                    **audit,
                    "ood": int(flags["ood"]),
                    "abstained": int(flags["abstained"]),
                    "latency_ms": body["latency_ms"],
                    "input_json": req.model_dump_json(),
                },
            )
        except sqlite3.Error:
            log.warning("audit write failed", exc_info=True)
    return body


@router.post("/price", response_model=PriceResponse)
def price(req: PriceRequest, svc: Services = Depends(get_ready_services)) -> dict[str, Any]:
    t0 = time.perf_counter()
    body = svc.engine.price_requests([req], svc.alpha_fn())[0]
    # single quote: the quote id is the HTTP request id (X-Request-ID); batch items get their own ids
    return _finalize(svc, req, body, (time.perf_counter() - t0) * 1000, request_id_var.get())


@router.post("/price/batch", response_model=BatchResponse)
def price_batch(batch: BatchRequest, svc: Services = Depends(get_ready_services)) -> dict[str, Any]:
    if len(batch.items) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"batch exceeds {MAX_BATCH} items")
    t0 = time.perf_counter()
    valid: list[tuple[int, PriceRequest]] = []
    results: list[dict[str, Any] | None] = [None] * len(batch.items)
    for i, item in enumerate(batch.items):
        try:
            valid.append((i, PriceRequest.model_validate(item)))
        except ValidationError as e:
            errs = validation_errors(e.errors())
            results[i] = {
                "index": i,
                "ok": False,
                "error": problem(
                    422, "validation", "Invalid request", f"{len(errs)} validation errors", errs
                ),
            }
    bodies = svc.engine.price_requests([r for _, r in valid], svc.alpha_fn())  # one vectorised pass
    per_item_ms = (time.perf_counter() - t0) * 1000 / max(len(valid), 1)
    for (i, req), body in zip(valid, bodies, strict=True):
        results[i] = {"index": i, "ok": True, "result": _finalize(svc, req, body, per_item_ms)}
    return {"results": results}
