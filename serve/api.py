"""
Skin Analyser — FastAPI inference service.

Wraps serve/analyzer.py in HTTP so it can run as a container (Hugging Face Spaces CPU today,
GPU host later) and be called from the browser testing UI or the Flutter app.

Run locally:
    pip install -r requirements.txt
    uvicorn serve.api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /                       -> the self-contained testing UI (camera + upload)
    GET  /health                 -> models loaded, device, face-detector backend, queue stats
    POST /analyze                -> v1, synchronous: multipart 'file'; waits, returns raw JSON
    POST /v2/scans               -> submit; 202 with scan_id + queue position + ETA
    GET  /v2/scans/{id}          -> poll; queue position while pending, result when ready
    GET  /v2/subjects/{id}/scans -> score history for one subject (never images)
    GET  /v2/metrics             -> what is measured, label provenance, what is NOT measured
    GET  /v2/queue               -> pending count + rolling average latency
    GET  /v2/subjects/{id}/export -> complete record for a subject (data-access request)
    GET  /v2/subjects/{id}/progress -> trends over usable scans, change vs noise, diary counts
    POST /v2/precheck            -> live camera guidance on a small preview frame (no models)
    POST /v2/ingredients/check   -> check a product's INCI list against a scan and a routine
    DELETE /v2/subjects/{id}     -> erase a subject (app-store "delete my data" requirement)

Auth: X-API-Key on every endpoint except / and /health when API_KEYS is set (serve/config.py).
Rate limit per client and a hard queue cap return 429 with Retry-After.
Every response carries X-Request-ID and X-API-Version.

Every inference, v1 or v2, runs through ONE FIFO queue (serve/inference_queue.py): on a CPU host,
parallel inference only makes everyone slower. The queue is what lets a phone show
"3 ahead of you, ~15 s" instead of a spinner.
"""
from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps

from serve import config, progress, quality, recommend, schema, security, store
from serve.analyzer import SkinAnalyzer
from serve.inference_queue import InferenceQueue

log = logging.getLogger("skin.api")

# A face selfie is well under this. The cap exists so a huge upload can't exhaust RAM before
# we ever get to decode it.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024          # 12 MB
MAX_PIXELS = 50_000_000                       # decompression-bomb guard (~50 MP)
UI_PATH = Path(__file__).resolve().parent / "ui.html"
UI_FEATURES_PATH = Path(__file__).resolve().parent / "ui_features.js"


@asynccontextmanager
async def lifespan(app: FastAPI):
    security.configure_logging()
    if not config.AUTH_REQUIRED:
        log.warning("API_KEYS is not set - every endpoint is OPEN. Fine for local runs and the "
                    "public research Space; set API_KEYS before exposing a VPS.")
    pruned = store.prune_history()
    if pruned:
        log.info("pruned %d history rows older than %d days", pruned, config.HISTORY_RETENTION_DAYS)

    # Load all available checkpoints once at startup (slow: ~0.5 GB of weights). Uvicorn does
    # not accept connections until this returns, so a proxy health check cannot see a
    # half-loaded server.
    analyzer = SkinAnalyzer(checkpoint_dir="checkpoints")
    app.state.analyzer = analyzer
    log.info("models loaded=%s missing=%s face=%s device=%s",
             analyzer.loaded, analyzer.missing, analyzer._face_backend, analyzer.device)

    # Every inference - v1 and v2 alike - goes through ONE FIFO queue. See serve/inference_queue.py for
    # why parallel inference on a CPU host is strictly worse than serial.
    def _done(scan_id: str, raw: dict) -> None:
        store.finish_job(scan_id, schema.normalise(raw), raw=raw)

    app.state.queue = InferenceQueue(analyzer.analyze, _done, store.fail_job,
                                     workers=config.INFERENCE_WORKERS)
    yield


app = FastAPI(
    title="Skin Analyser API",
    version=config.APP_VERSION,
    lifespan=lifespan,
    # The OpenAPI page is a map of the attack surface: off on a public VPS (DOCS_ENABLED=0).
    docs_url="/docs" if config.DOCS_ENABLED else None,
    redoc_url=None,
    openapi_url="/openapi.json" if config.DOCS_ENABLED else None,
)

app.add_middleware(security.RequestContextMiddleware)
# A native app is not a browser and is unaffected by CORS; this is for the bundled page and
# any web frontend. "*" for the research Space; list the real origins on a VPS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-API-Version"],
)

# Endpoints that cost CPU or touch user data carry both of these.
protected = [Depends(security.require_api_key), Depends(security.rate_limit)]
authed = [Depends(security.require_api_key)]


@app.get("/", include_in_schema=False)
def ui():
    """The testing UI. Same origin as the API, so the page needs no CORS and no API host."""
    if not config.UI_ENABLED or not UI_PATH.is_file():
        return JSONResponse({"detail": "See /health. API contract: docs/API.md"}, status_code=404)
    return FileResponse(UI_PATH, media_type="text/html")


@app.get("/ui/features.js", include_in_schema=False)
def ui_features():
    """Live guide, routine, progress, ingredient check and report for the bundled page."""
    if not config.UI_ENABLED or not UI_FEATURES_PATH.is_file():
        return JSONResponse({"detail": "Not found"}, status_code=404)
    return FileResponse(UI_FEATURES_PATH, media_type="text/javascript")


@app.get("/health")
def health(request: Request):
    """Liveness + readiness in one. 200 only when models are loaded; a proxy or uptime
    monitor should treat anything else as down."""
    a: SkinAnalyzer = request.app.state.analyzer
    body = {
        "status": "ok" if a.loaded else "no_models",
        "device": str(a.device),
        "loaded": a.loaded,
        "missing": a.missing,
        "face_detection": {
            "backend": a._face_backend,
            "detector_ready": a._face_detector is not None,
            "init_error": a.face_init_error,
            "last_detect_status": a.last_face_status,
        },
        "queue": request.app.state.queue.stats(),
        "storage": store.storage_info(),
        "config": config.summary(),
    }
    return JSONResponse(body, status_code=200 if a.loaded else 503)


def _decode(raw: bytes) -> np.ndarray:
    """Validate and decode an upload. Raises the right HTTP error for each way it can be bad."""
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large ({len(raw) // (1024 * 1024)} MB). "
                   f"Max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    try:
        img = Image.open(io.BytesIO(raw))
        # size before decoding pixels: a small PNG can claim enormous dimensions
        w, h = img.size
        if w * h > MAX_PIXELS:
            raise HTTPException(status_code=413, detail=f"Image too large: {w}x{h} pixels.")
        # Apply the EXIF orientation tag. Phone cameras store portrait shots sideways plus a
        # "rotate me" tag; browsers honour it when they show the photo, so without this the
        # face-map overlay (drawn in these pixel coordinates) would land rotated on the
        # picture the user sees - and the models would be fed a sideways face.
        img = ImageOps.exif_transpose(img)
        return np.array(img.convert("RGB"))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image.")


def _submit(request: Request, arr: np.ndarray, subject_id: Optional[str],
            tags: Optional[list] = None) -> tuple:
    """Shared by v1 and v2: create the job and enqueue, or 429 when the backlog is full."""
    q: InferenceQueue = request.app.state.queue
    scan_id = store.create_job(subject_id, tags)
    try:
        ahead = q.submit(scan_id, arr, max_pending=config.MAX_QUEUE)
    except InferenceQueue.Full:
        store.pop_job(scan_id)
        stats = q.stats()
        retry = int(stats["pending"] * stats["avg_seconds"] / 2) + 1
        raise HTTPException(
            status_code=429,
            detail={"message": "Server is at capacity - try again shortly.",
                    "pending": stats["pending"], "retry_after_seconds": retry},
            headers={"Retry-After": str(retry)},
        )
    return scan_id, ahead


@app.post("/analyze", dependencies=protected)
async def analyze(request: Request, file: UploadFile = File(...)):
    """v1: synchronous. Upload, wait, get the analysis JSON.

    Goes through the same FIFO queue as v2, so a burst of uploads is served in order rather
    than all at once. If the wait exceeds SYNC_WAIT_SECONDS the caller gets a 503 that carries
    the scan_id and where it stands - the result is still coming and can be fetched from
    /v2/scans/{scan_id}. Under a crowd, use v2 and poll instead.
    """
    a: SkinAnalyzer = request.app.state.analyzer
    if not a.loaded:
        raise HTTPException(status_code=503, detail="No models loaded (checkpoints/ empty).")
    arr = _decode(await file.read())
    q: InferenceQueue = request.app.state.queue
    scan_id, _ = _submit(request, arr, None)
    # Wait in the threadpool, not on the event loop, or one slow request would stall every
    # other coroutine (health checks, polls) for the duration.
    from starlette.concurrency import run_in_threadpool
    finished = await run_in_threadpool(q.wait, scan_id, config.SYNC_WAIT_SECONDS)
    if not finished:
        raise HTTPException(
            status_code=503,
            detail={"message": "Still queued - the server is busy. Poll for the result.",
                    "scan_id": scan_id, "poll": f"/v2/scans/{scan_id}",
                    "queue": q.status(scan_id)},
        )
    job = store.pop_job(scan_id)
    if not job or job["status"] != "ready":
        raise HTTPException(status_code=500,
                            detail=(job or {}).get("error") or "Analysis failed.")
    return job["raw"]


# ---------------------------------------------------------------------------
# v2 — async scans, per-subject history, and a normalised metric envelope.
#
# The shape documented commercial APIs use, and the right one for a phone app on a busy
# server: submit -> poll (with queue position + ETA) -> optionally accumulate under a subject.
# ---------------------------------------------------------------------------
@app.post("/v2/scans", status_code=202, dependencies=protected)
async def create_scan(request: Request,
                      file: UploadFile = File(...),
                      subject_id: Optional[str] = Form(None),
                      tags: Optional[str] = Form(None)):
    """Submit an image for analysis. Returns immediately with a scan_id and queue position.

    The image is decoded and validated synchronously (so a bad upload fails fast with a real
    error); the inference runs in the FIFO queue. Pass an optional `subject_id` to accumulate
    results for one person over time - no image is ever stored, only scores. Optional `tags`
    is a comma-separated list from the fixed skin-diary vocabulary (GET /v2/subjects/{id}/progress
    lists it); unknown tags are dropped, free text is never stored.
    """
    a: SkinAnalyzer = request.app.state.analyzer
    if not a.loaded:
        raise HTTPException(status_code=503, detail="No models loaded (checkpoints/ empty).")
    if subject_id is not None and not (1 <= len(subject_id) <= 128):
        raise HTTPException(status_code=400, detail="subject_id must be 1-128 characters.")
    arr = _decode(await file.read())
    q: InferenceQueue = request.app.state.queue
    scan_id, ahead = _submit(request, arr, subject_id, progress.clean_tags(tags) if subject_id else None)
    return {"scan_id": scan_id, "status": "pending", "poll": f"/v2/scans/{scan_id}",
            "queue": {"ahead": ahead, "eta_seconds": round((ahead + 1) * q.stats()["avg_seconds"], 1)},
            "note": "Poll every 1-2 s. `queue.ahead` is how many scans run before yours."}


@app.get("/v2/scans/{scan_id}", dependencies=authed)
def get_scan(request: Request, scan_id: str, format: str = "v2"):
    """Poll a scan. `format=raw` returns the analyzer's v1-shaped output instead of the v2
    envelope - it exists for the bundled test page, whose renderer predates v2. Apps should
    leave it at the default."""
    job = store.get_job(scan_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown or expired scan_id.")
    out = {k: job[k] for k in ("scan_id", "subject_id", "status", "created_at", "finished_at")}
    if job["status"] == "ready":
        out["result"] = job["raw"] if format == "raw" and job.get("raw") else job["result"]
        if format == "raw" and isinstance(job.get("result"), dict):
            # the bundled page renders the raw shape but still wants the derived extras
            out["recommendations"] = job["result"].get("recommendations")
    elif job["status"] == "failed":
        out["error"] = job["error"]
    else:
        # still waiting: tell the phone exactly where it stands so it can show a real
        # progress message instead of a spinner
        out["queue"] = request.app.state.queue.status(scan_id) or {"ahead": 0, "running": True}
    return out


@app.get("/v2/queue")
def queue_stats(request: Request):
    """How busy the server is right now. An app can show this before the user even taps."""
    return request.app.state.queue.stats()


@app.get("/v2/subjects/{subject_id}/scans", dependencies=authed)
def subject_scans(subject_id: str, limit: int = 50):
    """Score history for one subject, newest first. Scores only - never images."""
    return {"subject_id": subject_id, "scans": store.subject_history(subject_id, limit),
            "storage": store.storage_info()}


@app.get("/v2/subjects/{subject_id}/export", dependencies=authed)
def subject_export(subject_id: str):
    """Everything the server holds for this subject, complete. There are no images and no
    other tables, so this response IS the full data-access answer."""
    rows = store.export_subject(subject_id)
    return {"subject_id": subject_id, "scans": rows, "count": len(rows),
            "what_this_is": "Every record held for this subject. No images are ever stored.",
            "retention_days": config.HISTORY_RETENTION_DAYS}


@app.delete("/v2/subjects/{subject_id}", dependencies=authed)
def subject_delete(subject_id: str):
    """Erase all stored data for a subject. Immediate and irreversible.

    Both app stores require that a user who can create data in the app can delete it from
    the app. This is the server half: the app calls it from a 'Delete my data' button, then
    forgets the subject_id. After this call the subject's history endpoint returns empty and
    any in-flight scans for it are dropped."""
    n = store.delete_subject(subject_id)
    return {"subject_id": subject_id, "deleted": n, "status": "erased"}


@app.get("/v2/metrics")
def metrics_catalogue():
    """What this API measures, each metric's label provenance, and what it deliberately does not."""
    return schema.catalogue()


@app.get("/v2/subjects/{subject_id}/progress", dependencies=authed)
def subject_progress(subject_id: str, limit: int = 100):
    """Trends for one subject: only scans whose photo passed the quality gate count, every
    change is compared with the metric's noise band, and diary tags are counted, not read."""
    return {"subject_id": subject_id,
            **progress.summarise(store.subject_history(subject_id, limit)),
            "storage": store.storage_info()}


@app.post("/v2/precheck", dependencies=[Depends(security.require_api_key),
                                         Depends(security.precheck_rate_limit)])
async def precheck(request: Request, file: UploadFile = File(...),
                   source_long_side: Optional[int] = Form(None)):
    """Live capture guidance for a camera preview. Runs face detection and the geometric /
    lighting checks only - no skin model, no queue - so it answers in tens of milliseconds and
    can be called a couple of times a second. Send a downscaled preview frame (~480 px) and the
    camera's real long side in `source_long_side` so the face-size advice refers to the photo
    the shutter will take. Nothing is stored."""
    a = request.app.state.analyzer
    arr = _decode(await file.read())
    if max(arr.shape[:2]) > 1280:
        raise HTTPException(status_code=413, detail="Send a preview frame of at most 1280 px.")
    if source_long_side is not None and not (16 <= source_long_side <= 20000):
        source_long_side = None
    from starlette.concurrency import run_in_threadpool
    detect = getattr(a, "detect_face", None)
    if detect is None:
        raise HTTPException(status_code=503, detail="Face detector unavailable.")
    box, lm = await run_in_threadpool(detect, arr)
    return quality.guidance(arr, box, lm, source_long_side)


@app.post("/v2/ingredients/check", dependencies=protected)
def ingredients_check(payload: dict = Body(...)):
    """Check one product's ingredient list. Body: {"ingredients": "<INCI list>",
    "routine": "<optional: ingredient lists you already use>", "scan_id": "<optional>"}.
    With a scan_id whose result is still held (30 min), cautions are tailored to that scan."""
    text = payload.get("ingredients") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(status_code=400, detail="`ingredients` must be a non-empty string.")
    if len(text) > 5000:
        raise HTTPException(status_code=413, detail="Ingredient list too long (max 5000 chars).")
    routine = payload.get("routine") if isinstance(payload.get("routine"), str) else None
    result = None
    sid = payload.get("scan_id")
    if isinstance(sid, str) and sid:
        job = store.get_job(sid)
        if job and job.get("status") == "ready":
            result = job.get("result")
    return recommend.check_ingredients(text, result, (routine or "")[:5000] or None)
