"""API token check and signed URLs, shared by automation and perception.

Every route except /health needs ``Authorization: Bearer $API_TOKEN``. An
``<img>`` cannot send a header, so GET requests for a route the service lists as
signable also accept a short-lived ``?exp=&sig=`` made from the same token.
With no API_TOKEN set, everything but /health is refused.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
from urllib.parse import parse_qs

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

SIGNED_URL_TTL_SECONDS = 120


def api_token() -> str:
    return os.environ.get("API_TOKEN", "").strip()


def auth_headers() -> dict[str, str]:
    """Headers for calls between our own services."""
    token = api_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _signature(token: str, path: str, expires: int) -> str:
    return hmac.new(token.encode(), f"{path}\n{expires}".encode(), hashlib.sha256).hexdigest()


def sign_path(path: str, ttl: int = SIGNED_URL_TTL_SECONDS) -> str:
    expires = int(time.time()) + ttl
    return f"{path}?exp={expires}&sig={_signature(api_token(), path, expires)}"


def _valid_signature(token: str, path: str, query: bytes) -> bool:
    params = parse_qs(query.decode("latin-1"))
    try:
        expires = int(params["exp"][0])
        given = params["sig"][0]
    except (KeyError, ValueError):
        return False
    if expires < time.time():
        return False
    return hmac.compare_digest(given.encode(), _signature(token, path, expires).encode())


class RequireToken:
    """ASGI middleware. Add it before CORSMiddleware so CORS stays outermost."""

    def __init__(self, app: ASGIApp, signable: re.Pattern[str] | None = None) -> None:
        self.app = app
        self.signable = signable

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or self._allowed(scope):
            await self.app(scope, receive, send)
            return
        detail = (
            "missing or wrong API token" if api_token()
            else "API_TOKEN is not set on the server"
        )
        await JSONResponse({"detail": detail}, status_code=401)(scope, receive, send)

    def _allowed(self, scope: Scope) -> bool:
        if scope["type"] != "http":
            return False
        path: str = scope["path"]
        if path == "/health":
            return True
        token = api_token()
        if not token:
            return False
        header = dict(scope["headers"]).get(b"authorization", b"")
        if hmac.compare_digest(header, f"Bearer {token}".encode()):
            return True
        return (
            scope["method"] == "GET"
            and self.signable is not None
            and self.signable.fullmatch(path) is not None
            and _valid_signature(token, path, scope["query_string"])
        )
