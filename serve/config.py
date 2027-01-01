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
import tempfile
from pathlib import Path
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
CORS_ORIGINS: List[str] = _list("CORS_ORIGINS") or ([] if os.environ.get("APP_ENV") == "production" else ["*"])
# Serve the bundled test page at "/". Off on a VPS unless you want the public to use it.
UI_ENABLED = os.environ.get("UI_ENABLED", "1") not in ("0", "false", "no")

# --------------------------------------------------------------------------- storage
DB_PATH = os.environ.get("SCAN_DB_PATH") or str(Path(tempfile.mkdtemp(prefix="skin-analyser-")) / "scans.db")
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

# Public site has no user identity system. Keep subject data APIs disabled.
SUBJECT_HISTORY_ENABLED = os.environ.get("SUBJECT_HISTORY_ENABLED", "0") == "1"

# Explicit production mode rejects incomplete or accidentally open deployments.
PRODUCTION = os.environ.get("APP_ENV", "development") == "production"
BACKGROUND_MODEL_LOADING = os.environ.get(
    "BACKGROUND_MODEL_LOADING", "1" if PRODUCTION else "0") not in ("0", "false", "no")
SESSION_COOKIE_SECURE = os.environ.get('SESSION_COOKIE_SECURE', '1' if PRODUCTION else '0') != '0'
# One button signs a visitor in, with no username or password, into an account of their own that only
# that browser can open. A stand-in until Firebase is set up; off in production unless asked for.
QUICK_SIGN_IN = os.environ.get('QUICK_SIGN_IN', '0' if PRODUCTION else '1') == '1'
MODEL_RELEASE = os.environ.get('MODEL_RELEASE', 'unversioned')[:100]
PUBLIC_SCANS = os.environ.get("PUBLIC_SCANS", "0") == "1"
ALLOWED_HOSTS = _list("ALLOWED_HOSTS")
MAX_QUEUE_BYTES = max(1, _int("MAX_QUEUE_MIB", 128)) * 1024 * 1024
# Skin type is OFF by default since 2026-12-30: on 584 photos it had never seen the deployed
# checkpoint was right 36.5% of the time (always answering one class gives 40.2%). The published
# 90.95% was measured mostly on copies of its own training photos. While off, the result is left out of
# every response, so no page, routine or product match can use it. SKIN_TYPE_ENABLED=1 turns it
# back on - only do that for a checkpoint tested on people it never saw (docs/03-skin-type.md).
SKIN_TYPE_ENABLED = os.environ.get("SKIN_TYPE_ENABLED", "0").lower() in ("1", "true", "yes")
# The skin reader (serve/skin_reader.py) reads breakouts, redness, pores and dark circles with one model
# that AI graders taught on computer-made faces. Tested on 196 photos graded by one person: closer to that person
# than the acne model and the colour rules it stands in for (docs/NEW-CONCERNS.md). Dark spots stay with
# their rule. It is OFF until the owner decides: AI-taught models are never called ready to ship here
# (docs/TRAINING-RUNBOOK.md), and it has not been tested on photos from this app. SKIN_READER=1 turns
# it on when its file is in checkpoints/.
SKIN_READER = os.environ.get("SKIN_READER", "0").lower() in ("1", "true", "yes")
REQUIRED_MODELS = {"skin_type", "acne_severity", "oily_seg", "age", "wrinkle"}


def validate_production():
    if not PRODUCTION:
        return
    if not AUTH_REQUIRED and not PUBLIC_SCANS:
        raise RuntimeError("Production needs API_KEYS or explicit PUBLIC_SCANS=1.")
    if any(len(key) < 32 or key.startswith("change-me") for key in API_KEYS):
        raise RuntimeError("Production API keys must be strong random values of at least 32 characters.")
    if SUBJECT_HISTORY_ENABLED:
        raise RuntimeError("Public production subject history requires per-user authorization; keep it disabled.")
    if not ALLOWED_HOSTS or "*" in ALLOWED_HOSTS:
        raise RuntimeError("Set explicit ALLOWED_HOSTS for production.")
    if not SESSION_COOKIE_SECURE and any(host not in ('localhost', '127.0.0.1', '[::1]') for host in ALLOWED_HOSTS):
        raise RuntimeError('Public production accounts require Secure session cookies over HTTPS.')
    if RATE_LIMIT_PER_MINUTE <= 0 or MAX_QUEUE <= 0:
        raise RuntimeError("Production abuse limits must be positive.")
    if DOCS_ENABLED:
        raise RuntimeError("Disable development docs with DOCS_ENABLED=0 in production.")
