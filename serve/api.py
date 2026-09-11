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

Every inference, v1 or v2, runs through ONE FIFO queue (serve/queue.py): on a CPU host,
parallel inference only makes everyone slower. The queue is what lets a phone show
"3 ahead of you, ~15 s" instead of a spinner.
"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from serve import schema, store
from serve.analyzer import SkinAnalyzer
from serve.queue import InferenceQueue

# A face selfie is well under this. The cap exists so a huge upload can't exhaust RAM on the
# free 2-vCPU / 16 GB Space before we ever get to decode it.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024          # 12 MB
MAX_PIXELS = 50_000_000                       # decompression-bomb guard (~50 MP)
UI_PATH = Path(__file__).resolve().parent / "ui.html"
# v1 is synchronous: how long a caller may sit on the socket before we tell them to use v2.
# 8 people ahead x ~5-8 s each is the worst case a demo crowd produces; beyond that the app
# should be polling, not holding a connection open.
SYNC_WAIT_SECONDS = 90.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all available checkpoints once at startup (slow: ~0.5 GB of weights).
    analyzer = SkinAnalyzer(checkpoint_dir="checkpoints")
    app.state.analyzer = analyzer

    # Every inference - v1 and v2 alike - goes through ONE FIFO queue. See serve/queue.py for
    # why parallel inference on a CPU host is strictly worse than serial.
    def _done(scan_id: str, raw: dict) -> None:
        store.finish_job(scan_id, schema.normalise(raw), raw=raw)

    app.state.queue = InferenceQueue(analyzer.analyze, _done, store.fail_job)
    yield


app = FastAPI(title="Skin Analyser API", version="2.0", lifespan=lifespan)

# The UI is served same-origin so it needs no CORS, but the Flutter app and any externally
# hosted page do. Nothing here is authenticated or user-specific, so * is appropriate.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def ui():
    """The testing UI. Same origin as /analyze, so the page needs no CORS and no API host."""
    if not UI_PATH.is_file():
        return JSONResponse(
            {"detail": "UI not bundled in this image. API endpoints: GET /health, POST /analyze"},
            status_code=404,
        )
    return FileResponse(UI_PATH, media_type="text/html")


@app.get("/health")
def health(request: Request):
    a: SkinAnalyzer = request.app.state.analyzer
    return {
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
    }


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
        return np.array(img.convert("RGB"))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image.")


@app.post("/analyze")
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
    scan_id = store.create_job(None)
    q.submit(scan_id, arr)
    # Wait in the threadpool, not on the event loop, or one slow request would stall every
    # other coroutine (health checks, polls) for the duration.
    from starlette.concurrency import run_in_threadpool
    finished = await run_in_threadpool(q.wait, scan_id, SYNC_WAIT_SECONDS)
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
@app.post("/v2/scans", status_code=202)
async def create_scan(request: Request,
                      file: UploadFile = File(...),
                      subject_id: Optional[str] = Form(None)):
    """Submit an image for analysis. Returns immediately with a scan_id and queue position.

    The image is decoded and validated synchronously (so a bad upload fails fast with a real
    error); the inference runs in the FIFO queue. Pass an optional `subject_id` to accumulate
    results for one person over time - no image is ever stored, only scores.
    """
    a: SkinAnalyzer = request.app.state.analyzer
    if not a.loaded:
        raise HTTPException(status_code=503, detail="No models loaded (checkpoints/ empty).")
    arr = _decode(await file.read())
    q: InferenceQueue = request.app.state.queue
    scan_id = store.create_job(subject_id)
    ahead = q.submit(scan_id, arr)
    return {"scan_id": scan_id, "status": "pending", "poll": f"/v2/scans/{scan_id}",
            "queue": {"ahead": ahead, "eta_seconds": round((ahead + 1) * q.stats()["avg_seconds"], 1)},
            "note": "Poll every 1-2 s. `queue.ahead` is how many scans run before yours."}


@app.get("/v2/scans/{scan_id}")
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


@app.get("/v2/subjects/{subject_id}/scans")
def subject_scans(subject_id: str, limit: int = 50):
    """Score history for one subject, newest first. Scores only - never images."""
    return {"subject_id": subject_id, "scans": store.subject_history(subject_id, limit),
            "storage": store.storage_info()}


@app.get("/v2/metrics")
def metrics_catalogue():
    """What this API measures, each metric's label provenance, and what it deliberately does not."""
    return schema.catalogue()
