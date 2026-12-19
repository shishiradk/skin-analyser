"""
Auth, rate limiting, request IDs and access logging.

API KEY
The app sends `X-API-Key: <key>`. Keys live in the API_KEYS env var, never in code. This is
the standard for a mobile app talking to its own backend, and it is honest about what it is:
a key embedded in an app can be extracted by a determined person, so it is NOT a secret in
the cryptographic sense. Its job is to stop the whole internet from spending your CPU, and
to let you rotate a leaked key without redeploying the server. Anything that must be
per-USER (history deletion, for instance) is keyed on the subject_id the app chooses, not on
the API key.

RATE LIMIT
Sliding window per client, in memory. One uvicorn worker owns the models, so one process
owns the counters and there is nothing to share. Client identity = API key if present else
the remote IP as the reverse proxy reports it (X-Forwarded-For, first hop). Behind Caddy or
nginx that header is trustworthy; exposed directly to the internet it is not, which is one
of several reasons the compose file puts a proxy in front.

REQUEST ID
Every response carries X-Request-ID (echoed if the client sent one, generated otherwise) and
every access log line carries the same value, so a user's "it failed" can be matched to a
log line.
"""
from __future__ import annotations

import collections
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

# Declared as an OpenAPI security scheme so /docs shows an "Authorize" button and sends the
# header on every "Try it out" - without this Swagger has nowhere to enter the key.
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False,
                               description="Set API_KEYS on the server; paste one of them here.")


# --------------------------------------------------------------------------- identity
def client_id(request: Request) -> str:
    key = request.headers.get("x-api-key")
    if key:
        return "key:" + key[-6:]                      # never log a whole key
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return "ip:" + fwd.split(",")[0].strip()
    return "ip:" + (request.client.host if request.client else "unknown")


# --------------------------------------------------------------------------- auth
def require_api_key(key: Optional[str] = Security(_api_key_header)) -> None:
    """FastAPI dependency. No-op when API_KEYS is unset (local / research Space)."""
    if not config.AUTH_REQUIRED:
        return
    if not key or key not in config.API_KEYS:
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
_precheck_limiter = SlidingWindow(config.PRECHECK_RATE_PER_MINUTE)


def precheck_rate_limit(request: Request) -> None:
    wait = _precheck_limiter.check(client_id(request))
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail=f"Too many preview frames - limit is {config.PRECHECK_RATE_PER_MINUTE}/min.",
            headers={"Retry-After": str(int(wait) + 1)},
        )


# --------------------------------------------------------------------------- middleware
class RequestContextMiddleware(BaseHTTPMiddleware):
    """Request ID in, request ID + version out, one access-log line per request."""

    async def dispatch(self, request: Request, call_next) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t0 = time.time()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("rid=%s %s %s -> 500 client=%s", rid, request.method,
                          request.url.path, client_id(request))
            raise
        response.headers["X-Request-ID"] = rid
        response.headers["X-API-Version"] = config.APP_VERSION
        # Do not log the health poll from the proxy/uptime monitor at INFO - it is noise.
        level = logging.DEBUG if request.url.path == "/health" else logging.INFO
        log.log(level, "rid=%s %s %s -> %d %.0fms client=%s", rid, request.method,
                request.url.path, response.status_code, (time.time() - t0) * 1000,
                client_id(request))
        return response


def configure_logging() -> None:
    """One line per request, machine-readable enough for grep and journalctl."""
    fmt = "%(asctime)s %(levelname)s %(name)s %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt)
    logging.getLogger("uvicorn.access").disabled = True      # ours has the request id
