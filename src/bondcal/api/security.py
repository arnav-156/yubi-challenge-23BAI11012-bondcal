"""Optional static API key (X-API-Key), compared in constant time."""

from __future__ import annotations

import secrets

from fastapi import Depends, Header, HTTPException

from bondcal.api.deps import Services, get_services


def require_api_key(
    x_api_key: str | None = Header(default=None), svc: Services = Depends(get_services)
) -> None:
    expected = svc.settings.api_key
    if not expected:
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(
            status_code=401, detail="missing or invalid X-API-Key", headers={"WWW-Authenticate": "ApiKey"}
        )
