"""
Test fixtures. The API is tested WITHOUT the 580 MB of model weights: a FakeAnalyzer stands in
for SkinAnalyzer and returns a realistic raw result after a configurable delay. That keeps the
suite at a few seconds, so it can run on every push and gate every deploy, and lets the queue
be tested deterministically (a 0.3 s "inference" is long enough to observe a position, short
enough to not slow the run).

`make_client(env)` builds a fresh app for the given environment. Config is read at import, so
the serve modules are reloaded per call - which also resets the in-memory rate limiter and
job table between tests.
"""
from __future__ import annotations

import importlib
import io
import os
import sys
import time
from typing import Dict, Iterator, Optional

import numpy as np
import pytest
from PIL import Image


# a real 2x2 RGBA PNG, so a client test could decode it
FAKE_PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFElEQVQIHWP8DwQMQMD4HwgYgAAAV9UH+14vURUAAAAASUVORK5CYII="


class FakeAnalyzer:
    """Mirrors the SkinAnalyzer surface serve/api.py touches, and the raw output shape
    serve/schema.normalise consumes (captured from the real thing)."""
    delay = 0.0
    loaded = ["skin_type", "acne_severity", "oily_seg", "age", "wrinkle"]
    missing: list = []
    device = "cpu"
    _face_backend = "fake"
    _face_detector = object()
    face_init_error = None
    last_face_status = "ok"
    calls = 0

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        pass

    def detect_face(self, image_rgb: np.ndarray, record_status: bool = False):
        """A centred face filling ~25% of the frame, with level eyes and a centred nose."""
        h, w = image_rgb.shape[:2]
        bw, bh = w * 0.4, h * 0.6
        bx, by = (w - bw) / 2, (h - bh) / 2
        cx = w / 2
        lm = np.array([[cx - bw * 0.2, by + bh * 0.4], [cx + bw * 0.2, by + bh * 0.4],
                       [cx, by + bh * 0.55], [cx - bw * 0.15, by + bh * 0.75],
                       [cx + bw * 0.15, by + bh * 0.75]], dtype=np.float32)
        return (bx, by, bw, bh), lm

    def analyze(self, image_rgb: np.ndarray) -> Dict:
        FakeAnalyzer.calls += 1
        if self.delay:
            time.sleep(self.delay)
        h, w = image_rgb.shape[:2]
        return {
            "status": "success", "face_detected": True,
            "image_quality": {"score": 0.9, "usable": True, "checks": [
                {"id": cid, "label": cid, "pass": True, "score": 1.0, "value": "ok", "hint": ""}
                for cid in ("face_detected", "face_size", "sharpness", "exposure",
                            "frontality", "framing")]},
            "skin_type": {"class_index": 2, "label": "normal", "confidence": 0.8,
                          "low_confidence": False,
                          "probabilities": {"oily": 0.1, "dry": 0.1, "normal": 0.8}},
            "acne": {"grade": 1, "label": "moderate", "confidence": 0.7, "low_confidence": False,
                     "probabilities": {"mild": 0.2, "moderate": 0.7, "severe": 0.08,
                                       "very_severe": 0.02}},
            "wrinkle": {"severity_class": 1, "label": "mild", "coverage_percent": 0.45,
                        "confidence": 0.75, "confidence_basis": "fake", "low_confidence": False,
                        "_thresholds": [0.32, 0.54, 0.82], "method": "fake"},
            "age": {"predicted_age": 31.4, "mae_years": 4.23},
            "oily_regions": {"t_zone_percent_of_face": 30.0, "face_area_percent_of_crop": 40.0,
                             "class_areas": {"background": 0.6, "t_zone": 0.12,
                                             "general_oily": 0.28},
                             "measures": "fake", "for_skin_type_see": "skin_type"},
            "skin_tone": {"status": "ok", "ita_degrees": 30.2, "category": "intermediate",
                          "range_degrees": [27.0, 33.1], "reliability": "ok",
                          "reliability_reasons": [], "scale": "fake", "note": "fake"},
            "beta": {"under_eye_darkness": {"status": "ok", "darker_by_L": 3.1,
                                            "display": "a little darker than your cheeks",
                                            "measures": "fake", "limits": "fake",
                                            "validated": False},
                     "pores": {"status": "abstained", "reason": "face too small",
                               "validated": False}},
            "overlays": {"image_size": [w, h], "skipped": {}, "no_map": ["skin_type", "acne"],
                         "layers": [{"id": "wrinkle", "label": "Lines", "source": "wrinkle",
                                     "bbox": [0, 0, w, h], "size": [2, 2], "png": FAKE_PNG,
                                     "percent": 0.45, "percent_of": "crop",
                                     "default_on": True}]},
            "_loaded": list(self.loaded), "_missing": [], "_size": [h, w],
        }


def png_bytes(w: int = 64, h: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    """Factory: make_client(env={...}, delay=0.0) -> TestClient with the app started."""
    from fastapi.testclient import TestClient

    clients = []

    def _make(env: Optional[Dict[str, str]] = None, delay: float = 0.0):
        base = {
            "SCAN_DB_PATH": str(tmp_path / "scans.db"),
            "SUBJECT_HISTORY_ENABLED": "1",
            "APP_ENV": "development", "ALLOWED_HOSTS": "", "PUBLIC_SCANS": "0",
            "BACKGROUND_MODEL_LOADING": "0",
            "MODEL_RELEASE": "test-models-v1",
            "API_KEYS": "", "RATE_LIMIT_PER_MINUTE": "1000", "MAX_QUEUE": "30",
            "DOCS_ENABLED": "1", "UI_ENABLED": "1", "HISTORY_RETENTION_DAYS": "365",
        }
        base.update(env or {})
        for k, v in base.items():
            monkeypatch.setenv(k, v)
        for m in ("serve.config", "serve.security", "serve.store", "serve.inference_queue", "serve.accounts", "serve.firebase_auth", "serve.dashboard_api", "serve.api"):
            if m in sys.modules:
                importlib.reload(sys.modules[m])
            else:
                importlib.import_module(m)
        api = sys.modules["serve.api"]
        FakeAnalyzer.delay = delay
        FakeAnalyzer.calls = 0
        monkeypatch.setattr(api, "SkinAnalyzer", FakeAnalyzer)
        c = TestClient(api.app)
        c.__enter__()                                   # runs lifespan (loads the fake)
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)
