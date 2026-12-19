"""
Consent-based photo collection and labelling for under-eye dark circles and puffiness.

Run it on YOUR machine or a private server, never on the public Space:

    pip install -r requirements.txt
    export COLLECT_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
    uvicorn collect.app:app --host 0.0.0.0 --port 8090

    participants open   http://<host>:8090/            consent -> photo -> done
    raters open         http://<host>:8090/label       (asks for the admin token)
    export              GET /api/export?token=...      labels.csv
    delete on request   participants use the deletion code they were shown

Everything is stored under COLLECT_DATA_DIR (default ./collect_data, git-ignored):
    participants.jsonl   one consent record per person (no name, no email, no phone)
    photos.jsonl         one row per accepted photo (quality score, pose, size)
    labels.jsonl         one row per rater grade
    deletions.jsonl      participant ids that were deleted (ids only)
    images/              JPEGs re-encoded WITHOUT EXIF (no GPS, no device tags)

docs/DATA-COLLECTION.md is the guide: consent wording, capture protocol, grading scale, how
many photos, and how to check rater agreement before training anything.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from PIL import Image, ImageOps

from serve import concerns as C
from serve import quality

CONSENT_VERSION = "2026-12-19.v1"
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 50_000_000
PHOTOS_PER_PERSON = 3
DATA = Path(os.environ.get("COLLECT_DATA_DIR", "collect_data"))
ADMIN_TOKEN = os.environ.get("COLLECT_ADMIN_TOKEN", "")
HERE = Path(__file__).resolve().parent
YUNET = HERE.parent / "models" / "yunet.onnx"

GRADES = {
    "dark_circles": ["0 none: under-eye same colour as cheek",
                     "1 faint: slightly darker, only noticed when looking for it",
                     "2 mild: clearly darker, visible at normal distance",
                     "3 moderate: obvious dark band",
                     "4 marked: very dark, extends below the eye socket"],
    "puffiness": ["0 none: smooth, flat under the eye",
                  "1 faint: slight fullness",
                  "2 mild: visible bulge under the lower lid",
                  "3 moderate: clear bag with a shadow line below it",
                  "4 marked: large bag, deep fold"],
}

_lock = threading.Lock()
_det = None


def _paths():
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    return {k: DATA / f"{k}.jsonl" for k in ("participants", "photos", "labels", "deletions")}


def _append(kind: str, row: Dict[str, Any]) -> None:
    with _lock:
        with open(_paths()[kind], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read(kind: str) -> List[Dict[str, Any]]:
    p = _paths()[kind]
    if not p.exists():
        return []
    with _lock:
        lines = p.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def _rewrite(kind: str, rows: List[Dict[str, Any]]) -> None:
    p = _paths()[kind]
    tmp = p.with_suffix(".tmp")
    with _lock:
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(p)


def _hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _participant(pid: str) -> Optional[Dict[str, Any]]:
    gone = {d["participant_id"] for d in _read("deletions")}
    if pid in gone:
        return None
    return next((p for p in _read("participants") if p.get("participant_id") == pid), None)


def _need_admin(token: Optional[str]) -> None:
    if not ADMIN_TOKEN:
        raise HTTPException(503, "Set COLLECT_ADMIN_TOKEN to enable labelling and export.")
    if not token or not secrets.compare_digest(token, ADMIN_TOKEN):
        raise HTTPException(403, "Wrong token.")


def _detector():
    global _det
    if _det is None:
        _det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320))
    return _det


def _detect(img: np.ndarray):
    h, w = img.shape[:2]
    s = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    small = cv2.resize(bgr, (int(w * s), int(h * s))) if s < 1 else bgr
    with _lock:
        d = _detector()
        d.setInputSize((small.shape[1], small.shape[0]))
        _, f = d.detect(small)
    if f is None or not len(f):
        return None, None, 0
    big = max(f, key=lambda r: r[2] * r[3])
    # count only faces at least a quarter the size of the main one (ignores tiny false hits)
    n = sum(1 for r in f if r[2] * r[3] >= 0.25 * big[2] * big[3])
    box = tuple(float(v / s) for v in big[:4])
    lm = (np.asarray(big[4:14], np.float32) / s).reshape(5, 2)
    return box, lm, n


def _decode(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(400, "Empty upload.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Photo is larger than 12 MB.")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.size[0] * im.size[1] > MAX_PIXELS:
            raise HTTPException(413, "Photo has too many pixels.")
        im = ImageOps.exif_transpose(im)
        return np.array(im.convert("RGB"))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Could not read the photo.")


def eye_strip(img: np.ndarray, lm: np.ndarray, width: int = 900) -> np.ndarray:
    """Both eyes and the skin under them, levelled and scaled the same way for every photo, so
    raters compare like with like."""
    M, _ = C.align(lm, scale=2.0)
    canon = cv2.warpAffine(img, M, (1024, 1024), flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
    u, ey = C.U * 2, C.EYE_Y * 2
    x1, x2 = int(C.EYE_X[0] * 2 - 0.65 * u), int(C.EYE_X[1] * 2 + 0.65 * u)
    y1, y2 = int(ey - 0.35 * u), int(ey + 0.85 * u)
    strip = canon[max(0, y1):y2, max(0, x1):x2]
    s = width / float(strip.shape[1])
    return cv2.resize(strip, (width, int(strip.shape[0] * s)), interpolation=cv2.INTER_AREA)


app = FastAPI(title="Skin Analyser - consented photo collection", docs_url=None, redoc_url=None)


def _page(name: str) -> str:
    return (HERE / "pages" / name).read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def consent_page():
    body = _page("consent.html")
    ne = HERE / "consent_ne.md"
    en = (HERE / "consent_en.md").read_text(encoding="utf-8")
    text = en + ("\n\n---\n\n" + ne.read_text(encoding="utf-8") if ne.exists() else "")
    return body.replace("{{CONSENT_TEXT}}", json.dumps(text)).replace("{{VERSION}}", CONSENT_VERSION)


@app.get("/capture", response_class=HTMLResponse)
def capture_page():
    return _page("capture.html").replace("{{N}}", str(PHOTOS_PER_PERSON))


@app.get("/label", response_class=HTMLResponse)
def label_page():
    return _page("label.html").replace("{{GRADES}}", json.dumps(GRADES))


@app.post("/api/consent")
async def consent(request: Request):
    b = await request.json()
    # The participant ticks these themselves on the consent page; the server only refuses
    # to continue without them.
    if b.get("adult") is not True or b.get("agree_collection") is not True or b.get("agree_training") is not True:
        raise HTTPException(400, "All three required boxes must be ticked to take part.")
    pid = uuid.uuid4().hex[:12]
    code = secrets.token_urlsafe(9)
    keep = {k: b.get(k) for k in ("age_band", "sex", "self_tone_monk", "makeup_under_eyes", "city")
            if b.get(k) not in (None, "")}
    _append("participants", {
        "participant_id": pid, "consent_version": CONSENT_VERSION, "consented_at": time.time(),
        "adult_confirmed_by_participant": True, "agree_collection": True, "agree_training": True,
        "agree_show_examples": bool(b.get("agree_show_examples")),
        "deletion_code_sha256": _hash(code), "self_reported": keep,
    })
    return {"participant_id": pid, "deletion_code": code,
            "message": "Save this deletion code. It is the only way to have your photos deleted later."}


@app.post("/api/photo")
async def photo(participant_id: str = Form(...), file: UploadFile = File(...)):
    p = _participant(participant_id)
    if p is None:
        raise HTTPException(404, "Unknown participant. Start again from the consent page.")
    mine = [r for r in _read("photos") if r["participant_id"] == participant_id]
    if len(mine) >= PHOTOS_PER_PERSON:
        raise HTTPException(409, "Thank you, all photos are in.")
    img = _decode(await file.read())
    box, lm, n_faces = _detect(img)
    if box is None:
        return {"accepted": False, "hint": "No face found. Face the camera, eyes open, in good light."}
    if n_faces > 1:
        return {"accepted": False, "hint": "More than one face is in the photo. Only you, please."}
    q = quality.assess(img, box, True, lm)
    iod = float(np.hypot(*(lm[1] - lm[0])))
    hints = [c["hint"] for c in q.get("checks", []) if not c.get("pass") and c.get("id") != "framing"]
    if iod < 200:
        hints.insert(0, "Come closer: your eyes should be at least 200 pixels apart (now %d)." % iod)
    if (q.get("color_cast") or {}).get("tinted"):
        hints.append(q["color_cast"]["hint"])
    if not q.get("usable") or iod < 200:
        return {"accepted": False, "hint": " ".join(hints[:2]) or "Please retake the photo."}
    fname = f"{participant_id}_{len(mine) + 1}.jpg"
    # re-encode: drops EXIF (GPS, device) and any other metadata
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise HTTPException(500, "Could not save the photo.")
    (DATA / "images" / fname).write_bytes(buf.tobytes())
    _append("photos", {"participant_id": participant_id, "file": fname, "taken_at": time.time(),
                       "quality_score": q.get("score"), "pose": q.get("pose"),
                       "inter_eye_px": round(iod, 1), "size": [img.shape[1], img.shape[0]],
                       "color_cast": (q.get("color_cast") or {}).get("distance"),
                       "landmarks": lm.round(1).tolist()})
    left = PHOTOS_PER_PERSON - len(mine) - 1
    return {"accepted": True, "remaining": left, "advice": " ".join(hints[:1])}


@app.post("/api/delete")
async def delete(request: Request):
    b = await request.json()
    code = str(b.get("deletion_code") or "")
    h = _hash(code)
    who = next((p for p in _read("participants") if secrets.compare_digest(p.get("deletion_code_sha256", ""), h)), None)
    if who is None:
        raise HTTPException(404, "That code was not found.")
    pid = who["participant_id"]
    for r in _read("photos"):
        if r["participant_id"] == pid:
            try:
                (DATA / "images" / r["file"]).unlink()
            except FileNotFoundError:
                pass
    files = {r["file"] for r in _read("photos") if r["participant_id"] == pid}
    _rewrite("photos", [r for r in _read("photos") if r["participant_id"] != pid])
    _rewrite("labels", [r for r in _read("labels") if r.get("file") not in files])
    _rewrite("participants", [p for p in _read("participants") if p["participant_id"] != pid])
    _append("deletions", {"participant_id": pid, "deleted_at": time.time()})
    return {"deleted": True, "photos_removed": len(files)}


@app.get("/api/next")
def next_item(token: str, rater: str):
    _need_admin(token)
    rater = rater.strip()[:40]
    if not rater:
        raise HTTPException(400, "Enter a rater name or code.")
    done = {r["file"] for r in _read("labels") if r["rater"] == rater}
    photos = [r for r in _read("photos") if r["file"] not in done]
    total = len(_read("photos"))
    if not photos:
        return {"done": True, "total": total}
    # stable shuffle per rater, so two raters do not see photos in the same order
    photos.sort(key=lambda r: hashlib.sha256((rater + r["file"]).encode()).hexdigest())
    return {"done": False, "file": photos[0]["file"], "remaining": len(photos), "total": total}


@app.get("/api/strip/{fname}")
def strip(fname: str, token: str):
    _need_admin(token)
    row = next((r for r in _read("photos") if r["file"] == fname), None)
    if row is None:
        raise HTTPException(404, "not found")
    bgr = cv2.imread(str(DATA / "images" / fname))
    if bgr is None:
        raise HTTPException(404, "image missing")
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    s = eye_strip(img, np.asarray(row["landmarks"], np.float32))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(s, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/label")
async def label(request: Request):
    b = await request.json()
    _need_admin(b.get("token"))
    rater = str(b.get("rater") or "").strip()[:40]
    fname = str(b.get("file") or "")
    if not rater or not any(r["file"] == fname for r in _read("photos")):
        raise HTTPException(400, "bad rater or file")
    row: Dict[str, Any] = {"file": fname, "rater": rater, "labelled_at": time.time()}
    if b.get("cannot_grade"):
        row["cannot_grade"] = str(b.get("reason") or "")[:120]
    else:
        for k in GRADES:
            v = b.get(k)
            if not isinstance(v, int) or not 0 <= v < len(GRADES[k]):
                raise HTTPException(400, f"{k} must be 0-{len(GRADES[k]) - 1}")
            row[k] = v
    _append("labels", row)
    return {"saved": True}


@app.get("/api/export", response_class=PlainTextResponse)
def export(token: str):
    _need_admin(token)
    lines = ["file,participant_id,rater,dark_circles,puffiness,cannot_grade"]
    pid = {r["file"]: r["participant_id"] for r in _read("photos")}
    for r in _read("labels"):
        lines.append(",".join([r["file"], pid.get(r["file"], ""), r["rater"].replace(",", " "),
                               str(r.get("dark_circles", "")), str(r.get("puffiness", "")),
                               (r.get("cannot_grade") or "").replace(",", " ")]))
    return "\n".join(lines) + "\n"


@app.get("/api/stats")
def stats(token: str):
    _need_admin(token)
    parts = _read("participants")
    photos = _read("photos")
    labels = _read("labels")
    by = lambda k: {str(v): sum(1 for p in parts if (p.get("self_reported") or {}).get(k) == v)  # noqa: E731
                    for v in sorted({(p.get("self_reported") or {}).get(k) for p in parts}, key=str)}
    return {"participants": len(parts), "photos": len(photos), "labels": len(labels),
            "raters": sorted({r["rater"] for r in labels}),
            "by_age_band": by("age_band"), "by_sex": by("sex"), "by_self_tone_monk": by("self_tone_monk")}
