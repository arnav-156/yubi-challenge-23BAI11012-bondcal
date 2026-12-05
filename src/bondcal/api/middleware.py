"""Request-ID, body-size limit and access logging (pure ASGI, so it also wraps error responses)."""

from __future__ import annotations

import json
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from bondcal.logging import get_logger, request_id_var

log = get_logger("http")
MAX_BODY_BYTES = 2 * 1024 * 1024


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, max_body: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = str(uuid.uuid4())
        token = request_id_var.set(rid)
        start = time.perf_counter()
        status_holder = {"status": 500, "started": False}

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                status_holder["started"] = True
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", rid.encode())]
            await send(message)

        try:
            length = dict(scope.get("headers", [])).get(b"content-length")
            if length is not None and length.isdigit() and int(length) > self.max_body:
                body = json.dumps(
                    {
                        "type": "https://bondcal/errors/too-large",
                        "title": "Payload too large",
                        "status": 413,
                        "detail": f"body exceeds {self.max_body} bytes",
                        "request_id": rid,
                    }
                ).encode()
                await send_wrapper(
                    {
                        "type": "http.response.start",
                        "status": 413,
                        "headers": [(b"content-type", b"application/problem+json")],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
            # ponytail: chunked bodies without Content-Length are not size-capped here;
            # a reverse proxy limit covers that in deployment.
            await self.app(scope, receive, send_wrapper)
        except Exception:
            log.exception("unhandled error")
            if status_holder["started"]:
                raise
            body = json.dumps(
                {
                    "type": "https://bondcal/errors/internal",
                    "title": "Internal error",
                    "status": 500,
                    "detail": "unexpected server error",
                    "request_id": rid,
                }
            ).encode()
            await send_wrapper(
                {
                    "type": "http.response.start",
                    "status": 500,
                    "headers": [(b"content-type", b"application/problem+json")],
                }
            )
            await send({"type": "http.response.body", "body": body})
        finally:
            log.info(
                "request",
                extra={
                    "route": scope.get("path"),
                    "status": status_holder["status"],
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                },
            )
            request_id_var.reset(token)
