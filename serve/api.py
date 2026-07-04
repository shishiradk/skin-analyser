"""
Skin Analyser — FastAPI inference service.

Wraps serve/analyzer.py in HTTP so it can run as a container (e.g. on Salad GPU)
and be called from the Flutter app.

Run locally:
    pip install -r requirements-app.txt fastapi "uvicorn[standard]" python-multipart
    uvicorn serve.api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health    -> which models loaded, device
    POST /analyze   -> multipart 'file' = face image; returns the analysis JSON
"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image

from serve.analyzer import SkinAnalyzer


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all available checkpoints once at startup (slow: ~1.5 GB of weights).
    app.state.analyzer = SkinAnalyzer(checkpoint_dir="checkpoints")
    yield


app = FastAPI(title="Skin Analyser API", version="1.0", lifespan=lifespan)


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
            "mediapipe_available": a.mp_available,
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
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image.")
    return a.analyze(np.array(image))
