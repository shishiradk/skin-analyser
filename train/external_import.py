"""
Bring an outside face-photo set into the same layout the collection kit uses, so the training
code, the draft labeller and the grading page all read it the same way.

    python -m train.external_import --source london_set --images /path/to/london_set --out external_data

It refuses any source that train/external_sources.json marks "excluded", and needs
--prototype-only for one marked "prototype_only" (the rows are then tagged so they can never be
mixed into a shipped model by accident). Every photo is re-encoded (no EXIF / location), its
landmarks found with the same YuNet detector as the app, and recorded with source, licence and
URL in external_data/photos.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.data import detect_landmarks  # noqa: E402

MANIFEST = ROOT / "train" / "external_sources.json"
MIN_IOD = 120          # px between the eyes; smaller faces show too little under-eye detail


def load_manifest(path: Path = MANIFEST):
    return {s["id"]: s for s in json.loads(Path(path).read_text())["sources"]}


def run(source_id: str, images: Path, out: Path, prototype_only: bool = False, manifest: Path = MANIFEST):
    src = load_manifest(manifest).get(source_id)
    if src is None:
        raise SystemExit(f"{source_id!r} is not in {manifest}; add it there with its licence first")
    if src["verdict"] == "excluded":
        raise SystemExit(f"{source_id} is excluded: {src['reason']}")
    if src["verdict"] == "prototype_only" and not prototype_only:
        raise SystemExit(f"{source_id} is research-prototype only ({src['reason']}); pass --prototype-only")
    (out / "images").mkdir(parents=True, exist_ok=True)
    seen = set()
    pj = out / "photos.jsonl"
    if pj.exists():
        seen = {json.loads(l)["file"] for l in pj.read_text().splitlines() if l.strip()}
    added, skipped = 0, {"no_face": 0, "too_small": 0, "unreadable": 0}
    with open(pj, "a", encoding="utf-8") as fh:
        for p in sorted(Path(images).rglob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            fname = f"{source_id}__{p.stem}.jpg"
            if fname in seen:
                continue
            bgr = cv2.imread(str(p))
            if bgr is None:
                skipped["unreadable"] += 1
                continue
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lm = detect_landmarks(img)
            if lm is None:
                skipped["no_face"] += 1
                continue
            iod = float(np.hypot(*(lm[1] - lm[0])))
            if iod < MIN_IOD:
                skipped["too_small"] += 1
                continue
            cv2.imwrite(str(out / "images" / fname), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            fh.write(json.dumps({
                "file": fname, "participant_id": f"{source_id}:{p.stem.split('_')[0]}",
                "source": source_id, "source_file": p.name, "licence": src["licence"], "url": src["url"],
                "subject_consent": src["subject_consent"], "use": src["verdict"],
                "landmarks": lm.round(1).tolist(), "inter_eye_px": round(iod, 1),
                "imported_at": time.time(), "self_reported": {}}) + "\n")
            added += 1
    print(json.dumps({"source": source_id, "added": added, "skipped": skipped, "use": src["verdict"]}))
    return added, skipped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="external_data")
    ap.add_argument("--prototype-only", action="store_true")
    a = ap.parse_args(argv)
    run(a.source, Path(a.images), Path(a.out), a.prototype_only)


if __name__ == "__main__":
    main()
