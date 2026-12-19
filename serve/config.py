"""
Runtime configuration. Every knob the server reads from the environment, in one place, with
its default and the reason it exists.

Nothing here is secret except API_KEYS. Set them in deploy/.env (never committed) for the VPS,
or in the Space's Settings -> Variables and secrets. Unset = the documented default, which is
tuned for a single-machine deployment behind a reverse proxy.

The rule for defaults: SAFE when unset. Auth open by default would silently expose a paid
server; so an unset API_KEYS logs a loud warning at startup and is intended only for local
runs and the public research Space.
"""
from __future__ import annotations

import os
from typing import List


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _list(name: str) -> List[str]:
    return [x.strip() for x in os.environ.get(name, "").split(",") if x.strip()]


# --------------------------------------------------------------------------- identity
APP_VERSION = "2.1"                    # sent as X-API-Version on every response
SCHEMA_VERSION_SUPPORTED = ["2.0"]     # v2 envelope versions this server will emit

# --------------------------------------------------------------------------- auth
# Comma-separated list of accepted keys for the X-API-Key header. Several so a key can be
# rotated without downtime: add the new one, ship the app, remove the old one. Empty = open.
API_KEYS: List[str] = _list("API_KEYS")
AUTH_REQUIRED = bool(API_KEYS)

# --------------------------------------------------------------------------- abuse limits
# Per-client submit rate. Client = API key if present, else remote IP. The QUEUE bounds how
# much work runs; this bounds how fast one client can fill it.
RATE_LIMIT_PER_MINUTE = _int("RATE_LIMIT_PER_MINUTE", 20)
# Refuse new scans (429) once this many are waiting. At ~5 s each, 30 waiting = 2.5 minutes
# of backlog - beyond that, telling people to try later is kinder than a 5-minute ETA.
MAX_QUEUE = _int("MAX_QUEUE", 30)
# Live camera guidance frames (POST /v2/precheck): detection only, so a separate, larger budget.
PRECHECK_RATE_PER_MINUTE = _int("PRECHECK_RATE_PER_MINUTE", 150)

# --------------------------------------------------------------------------- surface
# OpenAPI docs are a map of the attack surface. On by default for development; set
# DOCS_ENABLED=0 on a public VPS and give the app team docs/API.md instead.
DOCS_ENABLED = os.environ.get("DOCS_ENABLED", "1") not in ("0", "false", "no")
# Browser origins allowed to call the API. A native app is not a browser and is unaffected.
# "*" is right for the research Space; a VPS serving a web frontend should list it.
CORS_ORIGINS: List[str] = _list("CORS_ORIGINS") or ["*"]
# Serve the bundled test page at "/". Off on a VPS unless you want the public to use it.
UI_ENABLED = os.environ.get("UI_ENABLED", "1") not in ("0", "false", "no")

# --------------------------------------------------------------------------- storage
DB_PATH = os.environ.get("SCAN_DB_PATH", "/tmp/skin_analyser_scans.db")
# Score history older than this is deleted. Both app stores want a stated retention period;
# this is it. 0 = keep forever (not recommended).
HISTORY_RETENTION_DAYS = _int("HISTORY_RETENTION_DAYS", 365)

# --------------------------------------------------------------------------- inference
INFERENCE_WORKERS = max(1, _int("INFERENCE_WORKERS", 1))
SYNC_WAIT_SECONDS = float(os.environ.get("SYNC_WAIT_SECONDS", "90"))


def summary() -> dict:
    """Non-secret view for /health, so an operator can see what the running server believes."""
    return {
        "version": APP_VERSION,
        "auth_required": AUTH_REQUIRED,
        "api_keys_configured": len(API_KEYS),
        "rate_limit_per_minute": RATE_LIMIT_PER_MINUTE,
        "max_queue": MAX_QUEUE,
        "precheck_rate_per_minute": PRECHECK_RATE_PER_MINUTE,
        "docs_enabled": DOCS_ENABLED,
        "ui_enabled": UI_ENABLED,
        "cors_origins": CORS_ORIGINS,
        "history_retention_days": HISTORY_RETENTION_DAYS,
        "inference_workers": INFERENCE_WORKERS,
    }
