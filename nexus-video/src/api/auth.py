"""Loopback host guard and optional token authentication for Nexus Video Studio."""

from __future__ import annotations

import secrets
from typing import Callable, Optional

from fastapi import HTTPException, Request

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def assert_loopback_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind Nexus Video Studio to non-loopback host {cleaned!r}; "
            "expose via Cloudflare Quick Tunnel instead."
        )
    return cleaned


def make_auth_dependency(api_key: Optional[str]) -> Callable[[Request], None]:
    """Return a FastAPI dependency enforcing optional bearer/query/cookie token."""

    def _require_auth(request: Request) -> None:
        if not api_key:
            return
        auth_header = request.headers.get("authorization", "")
        token = ""
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        if not token:
            token = request.query_params.get("token", "").strip()
        if not token:
            token = request.cookies.get("nexus_video_token", "").strip()
        if not token or not secrets.compare_digest(token, api_key):
            raise HTTPException(status_code=401, detail="Unauthorized: missing or invalid studio token.")

    return _require_auth
