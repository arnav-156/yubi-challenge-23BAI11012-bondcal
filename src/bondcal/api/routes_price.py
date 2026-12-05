"""POST /v1/price and /v1/price/batch."""

from __future__ import annotations

import sqlite3
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError

from bondcal.api.deps import Services, get_ready_services
from bondcal.api.problem import problem, validation_errors
from bondcal.api.security import require_api_key
from bondcal.contracts.api import BatchRequest, BatchResponse, PriceRequest, PriceResponse
from bondcal.logging import get_logger, request_id_var
from bondcal.storage.db import utcnow
from bondcal.storage.repositories import insert_price_requests

router = APIRouter(prefix="/v1", tags=["pricing"], dependencies=[Depends(require_api_key)])
log = get_logger("pricing")
MAX_BATCH = 1000


def _finalize(
    req: PriceRequest, body: dict[str, Any], latency_ms: float, request_id: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Attach request_id/latency; return (response body, audit row)."""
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
    row = {
        "id": body["request_id"],
        "created_at": utcnow(),
        "model_version": body["model_version"],
        "bond_id": req.bond.bond_id,
        "tier": body["liquidity_tier"],
        **audit,  # full-precision point_price and bounds
        "ood": int(flags["ood"]),
        "abstained": int(flags["abstained"]),
        "latency_ms": body["latency_ms"],
        "input_json": req.model_dump_json(),
    }
    return body, row


def _audit(svc: Services, rows: list[dict[str, Any]]) -> None:
    """Best effort: a failed audit write is logged and never fails the quote (documented trade-off)."""
    if svc.db is None or not rows:
        return
    try:
        insert_price_requests(svc.db, rows)
    except sqlite3.Error:
        log.warning("audit write failed", exc_info=True)


@router.post("/price", response_model=PriceResponse)
def price(
    req: PriceRequest,
    explain: bool = Query(True, description="TreeSHAP top-3 (cost grows with model size; D36)"),
    svc: Services = Depends(get_ready_services),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    body = svc.engine.price_requests([req], svc.alpha_fn(), explain=explain)[0]
    # single quote: the quote id is the HTTP request id (X-Request-ID); batch items get their own ids
    body, row = _finalize(req, body, (time.perf_counter() - t0) * 1000, request_id_var.get())
    _audit(svc, [row])
    return body


@router.post("/price/batch", response_model=BatchResponse)
def price_batch(
    batch: BatchRequest,
    explain: bool = Query(False, description="Compute TreeSHAP attributions (about 4 ms per item)"),
    svc: Services = Depends(get_ready_services),
) -> dict[str, Any]:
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
    # one vectorised pass: one predict call per booster for the whole batch
    bodies = svc.engine.price_requests([r for _, r in valid], svc.alpha_fn(), explain=explain)
    per_item_ms = (time.perf_counter() - t0) * 1000 / max(len(valid), 1)
    rows = []
    for (i, req), body in zip(valid, bodies, strict=True):
        body, row = _finalize(req, body, per_item_ms)
        rows.append(row)
        results[i] = {"index": i, "ok": True, "result": body}
    _audit(svc, rows)
    return {"results": results}
