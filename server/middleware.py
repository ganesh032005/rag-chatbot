"""Request ids, access logs, security headers and a cross-site request check.

Written as plain ASGI, because Starlette's BaseHTTPMiddleware interferes with
detecting that a client has closed a streaming response.
"""
from __future__ import annotations

import logging
import time
import uuid
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

log = logging.getLogger("ragbot.access")

_CSP = (
    "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
_SAFE = {"GET", "HEAD", "OPTIONS"}


class RequestMiddleware:
    def __init__(self, app: ASGIApp, max_body: int):
        self.app, self.max_body = app, max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        request_id = uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = request_id
        started, status = time.perf_counter(), 500
        path, method = scope["path"], scope["method"]

        async def send_with_headers(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                h = MutableHeaders(scope=message)
                h["X-Request-ID"] = request_id
                h["X-Content-Type-Options"] = "nosniff"
                h["Referrer-Policy"] = "same-origin"
                # Private answers must not be cached; the interface files are revalidated each time.
                h["Cache-Control"] = "no-store" if path.startswith("/api") else "no-cache"
                if path not in ("/docs", "/redoc"):  # those pages load their scripts from a CDN
                    h["Content-Security-Policy"] = _CSP
            await send(message)

        try:
            rejection = self._reject(method, headers)
            if rejection:
                await rejection(scope, receive, send_with_headers)
            else:
                await self.app(scope, receive, send_with_headers)
        finally:
            if path != "/health":
                log.info("%s %s %d %dms id=%s", method, path, status,
                         (time.perf_counter() - started) * 1000, request_id)

    def _reject(self, method: str, headers: Headers) -> JSONResponse | None:
        # Browsers send Origin on every cross-site write. The login cookie is SameSite=Lax too;
        # this is the second layer against another website acting as the signed-in user.
        origin = headers.get("origin")
        if method not in _SAFE and origin and urlsplit(origin).netloc != headers.get("host"):
            return JSONResponse({"detail": "Cross-site request blocked"}, 403)
        length = headers.get("content-length", "0")
        if length.isdigit() and int(length) > self.max_body:
            return JSONResponse({"detail": "That upload is too large. Send fewer files at once."}, 413)
        return None
