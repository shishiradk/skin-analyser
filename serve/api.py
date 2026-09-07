"""
Skin Analyser — FastAPI inference service.

Wraps serve/analyzer.py in HTTP so it can run as a container (Hugging Face Spaces CPU today,
GPU host later) and be called from the browser testing UI or the Flutter app.

Run locally:
    pip install -r requirements.txt
    uvicorn serve.api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /          -> the self-contained testing UI (camera + upload)
    GET  /health    -> which models loaded, device, face-detector backend
    POST /analyze   -> multipart 'file' = face image; returns the analysis JSON
"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from serve import schema, store
from serve.analyzer import SkinAnalyzer

# A face selfie is well under this. The cap exists so a huge upload can't exhaust RAM on the
# free 2-vCPU / 16 GB Space before we ever get to decode it.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024          # 12 MB
MAX_PIXELS = 50_000_000                       # decompression-bomb guard (~50 MP)
UI_PATH = Path(__file__).resolve().parent / "ui.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all available checkpoints once at startup (slow: ~0.5 GB of weights).
    app.state.analyzer = SkinAnalyzer(checkpoint_dir="checkpoints")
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
    }


@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):
    a: SkinAnalyzer = request.app.state.analyzer
    if not a.loaded:
        raise HTTPException(status_code=503, detail="No models loaded (checkpoints/ empty).")

    raw = await file.read()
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
        # verify()/size before decoding pixels: a small PNG can claim enormous dimensions
        w, h = img.size
        if w * h > MAX_PIXELS:
            raise HTTPException(status_code=413, detail=f"Image too large: {w}x{h} pixels.")
        image = img.convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image.")

    return a.analyze(np.array(image))


# ---------------------------------------------------------------------------
# v2 — async scans, per-subject history, and a normalised metric envelope.
#
# The v1 POST /analyze above stays exactly as it is (the bundled UI uses it, and it is the
# simplest thing that works for a single image). v2 adds the shape documented commercial APIs
# use: submit -> poll -> optionally accumulate under a subject.
# ---------------------------------------------------------------------------
def _decode(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large.")
    try:
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if w * h > MAX_PIXELS:
            raise HTTPException(status_code=413, detail=f"Image too large: {w}x{h} pixels.")
        return np.array(img.convert("RGB"))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image.")


def _run_scan(analyzer: SkinAnalyzer, scan_id: str, arr: np.ndarray) -> None:
    """Executed in FastAPI's threadpool via BackgroundTasks. Must never raise out."""
    try:
        store.finish_job(scan_id, schema.normalise(analyzer.analyze(arr)))
    except Exception as e:
        store.fail_job(scan_id, f"{type(e).__name__}: {e}")


@app.post("/v2/scans", status_code=202)
async def create_scan(request: Request, background: BackgroundTasks,
                      file: UploadFile = File(...),
                      subject_id: Optional[str] = Form(None)):
    """Submit an image for analysis. Returns immediately with a scan_id to poll.

    The image is decoded and validated synchronously (so a bad upload fails fast with a real
    error) and only the inference runs in the background. Pass an optional `subject_id` to
    accumulate results for one person over time - no image is ever stored, only scores.
    """
    a: SkinAnalyzer = request.app.state.analyzer
    if not a.loaded:
        raise HTTPException(status_code=503, detail="No models loaded (checkpoints/ empty).")
    arr = _decode(await file.read())
    scan_id = store.create_job(subject_id)
    background.add_task(_run_scan, a, scan_id, arr)
    return {"scan_id": scan_id, "status": "pending", "poll": f"/v2/scans/{scan_id}",
            "typical_seconds": 10, "note": "First request after idle includes a cold start."}


@app.get("/v2/scans/{scan_id}")
def get_scan(scan_id: str):
    job = store.get_job(scan_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown or expired scan_id.")
    out = {k: job[k] for k in ("scan_id", "subject_id", "status", "created_at", "finished_at")}
    if job["status"] == "ready":
        out["result"] = job["result"]
    elif job["status"] == "failed":
        out["error"] = job["error"]
    return out


@app.get("/v2/subjects/{subject_id}/scans")
def subject_scans(subject_id: str, limit: int = 50):
    """Score history for one subject, newest first. Scores only - never images."""
    return {"subject_id": subject_id, "scans": store.subject_history(subject_id, limit),
            "storage": store.storage_info()}


@app.get("/v2/metrics")
def metrics_catalogue():
    """What this API measures, each metric's label provenance, and what it deliberately does not."""
    return schema.catalogue()
