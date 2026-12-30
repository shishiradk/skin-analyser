"""
Auth, rate limiting, request IDs and access logging.

API KEY
The app sends `X-API-Key: <key>`. Keys live in the API_KEYS env var, never in code. This is
the standard for a mobile app talking to its own backend, and it is honest about what it is:
a key embedded in an app can be extracted by a determined person, so it is NOT a secret in
the cryptographic sense. Its job is to stop the whole internet from spending your CPU, and
to let you rotate a leaked key without redeploying the server. A shared key does not authorize access to another person's records. Subject endpoints
are disabled by default until an authenticated backend enforces user ownership.

RATE LIMIT
Sliding window per client, in memory. One uvicorn worker owns the models, so one process
owns the counters and there is nothing to share. Client identity uses the resolved peer and, when configured, a validated API key.
Raw forwarding headers are ignored here. Configure trusted proxies in the ASGI server.

REQUEST ID
Every response carries X-Request-ID (echoed if the client sent one, generated otherwise) and
every access log line carries the same value, so a user's "it failed" can be matched to a
log line.
"""
from __future__ import annotations

import base64
import asyncio
from pathlib import Path
import collections
import hashlib
import hmac
import re
import logging
import threading
import time
import uuid
from typing import Deque, Dict, Optional

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from serve import config

log = logging.getLogger("skin.access")

# Hash the bundled script so injected inline scripts cannot run.
_ui_path = Path(__file__).with_name("ui.html")
_ui = _ui_path.read_text(encoding="utf-8") if _ui_path.is_file() else ""
_scripts = re.findall(r"<script>(.*?)</script>", _ui, re.S)
_SCRIPT_SOURCES = " ".join("'sha256-" + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() + "'" for script in _scripts)

# Declared as an OpenAPI security scheme so /docs shows an "Authorize" button and sends the
# header on every "Try it out" - without this Swagger has nowhere to enter the key.
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False,
                               description="Set API_KEYS on the server; paste one of them here.")


# --------------------------------------------------------------------------- identity
def client_id(request: Request) -> str:
    # Never accept forwarding headers here. Uvicorn resolves the peer only when
    # its explicitly configured trusted proxy supplied them.
    peer = request.client.host if request.client else "unknown"
    key = request.headers.get("x-api-key", "")
    if config.AUTH_REQUIRED and key and any(hmac.compare_digest(key.encode(), k.encode()) for k in config.API_KEYS):
        return "key:" + hashlib.sha256(key.encode()).hexdigest()[:24] + ":ip:" + peer
    return "ip:" + peer



# --------------------------------------------------------------------------- auth
def require_api_key(key: Optional[str] = Security(_api_key_header)) -> None:
    """FastAPI dependency. No-op when API_KEYS is unset (local / research Space)."""
    if not config.AUTH_REQUIRED:
        return
    if not key or not any(hmac.compare_digest(key.encode(), k.encode()) for k in config.API_KEYS):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key.",
                            headers={"WWW-Authenticate": "ApiKey"})


# --------------------------------------------------------------------------- rate limit
class SlidingWindow:
    def __init__(self, per_minute: int):
        self.limit = per_minute
        self._hits: Dict[str, Deque[float]] = collections.defaultdict(collections.deque)
        self._lock = threading.Lock()

    def check(self, who: str) -> Optional[float]:
        """None if allowed (and the hit is recorded); else seconds until the next slot."""
        if self.limit <= 0:
            return None
        now = time.time()
        with self._lock:
            q = self._hits[who]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= self.limit:
                return max(0.0, 60.0 - (now - q[0]))
            q.append(now)
            # keep the dict from growing forever under a scan of random IPs
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > 60.0][:5000]:
                    self._hits.pop(k, None)
            return None


_limiter = SlidingWindow(config.RATE_LIMIT_PER_MINUTE)


class UploadGateMiddleware:
    """Bound body bytes and concurrent uploads before multipart parsing starts."""

    def __init__(self, app, max_bytes=13 * 1024 * 1024, max_active=2, timeout=30,
                 paths=("/analyze", "/v2/scans"), accounts=True, json_body=False):
        self.app = app
        self.max_bytes = max_bytes
        self.max_active = max_active
        self.timeout = timeout
        self.paths = paths
        self.accounts = accounts
        self.json_body = json_body
        self.active = 0

    async def __call__(self, scope, receive, send):
        is_account = self.accounts and scope.get('path', '').startswith('/account/')
        if scope["type"] != "http" or scope["method"] != "POST" or (scope["path"] not in self.paths and not is_account):
            return await self.app(scope, receive, send)
        byte_limit = 16384 if is_account else self.max_bytes

        async def reject(code, message):
            from starlette.responses import JSONResponse
            response = JSONResponse({"detail": message}, status_code=code,
                                    headers={"Retry-After": "5"} if code == 503 else {})
            await response(scope, receive, send)

        headers = dict(scope.get("headers", []))
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await reject(400, "Invalid Content-Length.")
        if length < 0:
            return await reject(400, "Invalid Content-Length.")
        if length > byte_limit:
            return await reject(413, 'Account request exceeds 16 KiB.' if is_account else f"Upload request exceeds {self.max_bytes // 1024} KiB.")
        if (is_account or self.json_body) and length and not headers.get(b'content-type', b'').lower().startswith(b'application/json'):
            return await reject(415, 'Use JSON for this request.')
        if not is_account and not self.json_body and not headers.get(b"content-type", b"").lower().startswith(b"multipart/form-data"):
            return await reject(415, "Use multipart/form-data with a JPEG or PNG file.")
        if self.active >= self.max_active:
            return await reject(503, "Upload capacity reached. Try again shortly.")
        self.active += 1
        try:
            chunks = []
            total = 0

            async def collect():
                nonlocal total
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return False
                    chunk = message.get("body", b"")
                    total += len(chunk)
                    if total > byte_limit:
                        return False
                    chunks.append(chunk)
                    if not message.get("more_body", False):
                        return True

            try:
                complete = await asyncio.wait_for(collect(), self.timeout)
            except asyncio.TimeoutError:
                return await reject(408, "Upload timed out.")
            if total > byte_limit:
                return await reject(413, 'Account request exceeds 16 KiB.' if is_account else f"Upload request exceeds {self.max_bytes // 1024} KiB.")
            if not complete:
                return
            body = b"".join(chunks)
            chunks.clear()
            delivered = False

            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
        finally:
            self.active -= 1


def rate_limit(request: Request) -> None:
    """FastAPI dependency for the endpoints that cost CPU."""
    wait = _limiter.check(client_id(request))
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests - limit is {config.RATE_LIMIT_PER_MINUTE}/min per client.",
            headers={"Retry-After": str(int(wait) + 1)},
        )


# The live camera guide polls ~1-2 times a second while the preview is open. It is cheap (face
# detection only, no model, no queue), so it gets its own, much larger budget instead of eating
# the scan limit - otherwise a minute of framing would lock a person out of the scan itself.
# POST /v2/routine runs no model either and shares this budget, so changing an answer never does.
_precheck_limiter = SlidingWindow(config.PRECHECK_RATE_PER_MINUTE)


def precheck_rate_limit(request: Request) -> None:
    wait = _precheck_limiter.check(client_id(request))
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests - limit is {config.PRECHECK_RATE_PER_MINUTE}/min.",
            headers={"Retry-After": str(int(wait) + 1)},
        )


# --------------------------------------------------------------------------- middleware
class RequestContextMiddleware(BaseHTTPMiddleware):
    """Request ID in, request ID + version out, one access-log line per request."""

    async def dispatch(self, request: Request, call_next) -> Response:
        supplied = request.headers.get("x-request-id", "")
        rid = supplied if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", supplied) else uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t0 = time.time()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("rid=%s %s %s -> 500 client=%s", rid, request.method,
                          _log_path(request.url.path), client_id(request))
            from starlette.responses import JSONResponse
            response = JSONResponse({"detail": "The service could not complete this request."}, status_code=500)
        response.headers["X-Request-ID"] = rid
        response.headers["X-API-Version"] = config.APP_VERSION
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        response.headers["Cache-Control"] = "no-store"
        from serve import firebase_auth
        firebase = firebase_auth.settings()
        auth_domain = 'https://' + firebase['config']['authDomain'] if firebase['ready'] else ''
        auth_scripts = ' https://apis.google.com' if firebase['ready'] else ''
        auth_connections = f' {auth_domain} https://identitytoolkit.googleapis.com https://securetoken.googleapis.com https://apis.google.com https://www.googleapis.com' if firebase['ready'] else ''
        frames = auth_domain or "'none'"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; script-src 'self' 'wasm-unsafe-eval' {_SCRIPT_SOURCES}{auth_scripts}; worker-src 'self'; style-src 'self' 'unsafe-inline'; "
            f"img-src 'self' blob: data:; font-src 'self'; media-src 'self' blob:; connect-src 'self'{auth_connections}; frame-src {frames}; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'; object-src 'none'"
        )
        # Swagger loads its own external assets; do not apply the homepage script
        # hashes to that development-only page. Production disables docs entirely.
        if request.url.path == "/docs" and config.DOCS_ENABLED:
            del response.headers["Content-Security-Policy"]
        # Do not log the health poll from the proxy/uptime monitor at INFO - it is noise.
        level = logging.DEBUG if request.url.path == "/health" else logging.INFO
        log.log(level, "rid=%s %s %s -> %d %.0fms client=%s", rid, request.method,
                _log_path(request.url.path), response.status_code, (time.time() - t0) * 1000,
                client_id(request))
        return response


def _log_path(path: str) -> str:
    if path.startswith("/v2/scans/"):
        return "/v2/scans/[redacted]"
    if path.startswith("/v2/subjects/"):
        return "/v2/subjects/[redacted]"
    return path


def configure_logging() -> None:
    """One line per request, machine-readable enough for grep and journalctl."""
    fmt = "%(asctime)s %(levelname)s %(name)s %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt)
    logging.getLogger("uvicorn.access").disabled = True      # ours has the request id
