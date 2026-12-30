"""
Load graded photos, cut the same aligned crops the app uses, and split by PERSON.

Two sources:
  * collect  - the consented collection kit's export: labels_mean.csv from
               eval/rater_agreement.py --mean, plus collect_data/photos.jsonl (landmarks, person,
               self-reported Monk) and collect_data/images/. This is the real training data.
  * killa92  - the Kaggle "facial skin analysis" set (Apache 2.0): 200 images with 0-5 grades
               from one unnamed annotator. Only for shaking out the pipeline; ROADMAP 2.1 shows
               its labels are too weak to train a model worth shipping.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import concerns as C  # noqa: E402

EYE_ATTRS = ("dark_circles", "puffiness")
FACE_ATTRS = ("dark_spots", "redness", "pores", "acne")
KILLA92_COLUMNS = {"dark_circles": r"dark[\s_]*circle", "puffiness": r"puff",
                   "redness": r"redness", "dark_spots": r"dark[\s_]*spot|pigmentation", "pores": r"pore",
                   "acne": r"acne[\s_]*severity"}
MONK_GROUPS = {"1-3": (1, 3), "4-5": (4, 5), "6-7": (6, 7), "8-10": (8, 10)}


@dataclass
class Record:
    path: Path
    grade: float
    person: str
    monk_group: Optional[str] = None
    landmarks: Optional[np.ndarray] = field(default=None, repr=False)


def monk_group(v) -> Optional[str]:
    if isinstance(v, str) and v in MONK_GROUPS:
        return v
    try:
        m = int(v)
    except (TypeError, ValueError):
        return None
    return next((g for g, (lo, hi) in MONK_GROUPS.items() if lo <= m <= hi), None)


def load_collect(labels_mean: Path, images: Path, photos_jsonl: Path, attr: str) -> List[Record]:
    photos: Dict[str, Dict] = {}
    if photos_jsonl and Path(photos_jsonl).exists():
        for ln in Path(photos_jsonl).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
                photos[r["file"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
    out: List[Record] = []
    with open(labels_mean, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get(attr) in (None, ""):
                continue
            f = row["file"]
            ph = photos.get(f, {})
            lm = np.asarray(ph["landmarks"], np.float32) if ph.get("landmarks") else None
            person = ph.get("participant_id") or f.rsplit("_", 1)[0]
            grp = monk_group(row.get("monk_group")) or monk_group((ph.get("self_reported") or {}).get("self_tone_monk"))
            out.append(Record(Path(images) / f, float(row[attr]), person, grp, lm))
    return out


def load_killa92(sheet: Path, images: Path, attr: str) -> List[Record]:
    from eval.probe_new_concerns import _read_labels, image_key
    rows = _read_labels(Path(sheet))
    if not rows:
        return []
    col = next((h for h in rows[0] if re.search(KILLA92_COLUMNS[attr], str(h), re.I)), None)
    if col is None:
        raise SystemExit(f"no column for {attr} in {sheet}; headers: {list(rows[0])}")
    index = {image_key(p.name): p for p in Path(images).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    out = []
    for row in rows:
        stem = next((image_key(v) for k, v in row.items()
                     if v is not None and re.search(r"image|file|id", str(k), re.I)
                     and image_key(v) in index), None)
        if stem is None or row.get(col) in (None, ""):
            continue
        try:
            g = float(row[col])
        except (TypeError, ValueError):
            continue
        # The set holds several augmented copies of one photo (name + ".rf.<hash>"). They must
        # share a person, or copies of the same face land in both train and test.
        source = re.sub(r"(-copy)?(_jpe?g|_png)?\.rf\..*$", "", stem)
        out.append(Record(index[stem], g, source, None, None))   # one source photo per person assumed
    return out


_DET = None


def detect_landmarks(img: np.ndarray) -> Optional[np.ndarray]:
    global _DET
    h, w = img.shape[:2]
    s = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    small = cv2.resize(bgr, (int(w * s), int(h * s))) if s < 1 else bgr
    if _DET is None:
        _DET = cv2.FaceDetectorYN.create(str(ROOT / "models" / "yunet.onnx"), "", (320, 320))
    _DET.setInputSize((small.shape[1], small.shape[0]))
    _, f = _DET.detect(small)
    if f is None or not len(f):
        return None
    f = max(f, key=lambda r: r[2] * r[3])
    return (np.asarray(f[4:14], np.float32) / s).reshape(5, 2)


def crop_for(attr: str, img: np.ndarray, lm: np.ndarray, width: int) -> np.ndarray:
    return (C.eye_strip if attr in EYE_ATTRS else C.face_crop)(img, lm, width)


def build_crops(records: Sequence[Record], attr: str, cache: Path, width: int = 448) -> List[Tuple[Record, Path]]:
    """Cut and cache one crop per photo. Photos with no detectable face are dropped (counted)."""
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for r in records:
        key = hashlib.sha1(f"{r.path}|{attr}|{width}".encode()).hexdigest()[:16]
        dst = cache / f"{key}.png"
        if not dst.exists():
            bgr = cv2.imread(str(r.path))
            if bgr is None:
                continue
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lm = r.landmarks if r.landmarks is not None else detect_landmarks(img)
            if lm is None:
                continue
            cv2.imwrite(str(dst), cv2.cvtColor(crop_for(attr, img, lm, width), cv2.COLOR_RGB2BGR))
        out.append((r, dst))
    return out


def split_by_person(records: Sequence[Record], test_frac: float = 0.15, val_frac: float = 0.15,
                    seed: int = 42) -> Dict[str, List[Record]]:
    """Every photo of one person lands in the same split. Stratified by Monk group, and
    deterministic: the order comes from a hash of the person id, not from file order."""
    by_group: Dict[Optional[str], List[str]] = {}
    for r in records:
        by_group.setdefault(r.monk_group, [])
        if r.person not in by_group[r.monk_group]:
            by_group[r.monk_group].append(r.person)
    assign: Dict[str, str] = {}
    for g, people in by_group.items():
        people = sorted(people, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())
        n = len(people)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        for i, p in enumerate(people):
            assign.setdefault(p, "test" if i < n_test else "val" if i < n_test + n_val else "train")
    out: Dict[str, List[Record]] = {"train": [], "val": [], "test": []}
    for r in records:
        out[assign[r.person]].append(r)
    return out
