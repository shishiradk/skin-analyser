"""
Draft dark-circle grades from a model (e.g. Claude looking at contact sheets), kept apart from
human grades, plus the 10% sample a dermatologist checks before any draft grade is trusted.

    # 1. numbered contact sheets of eye strips (12 per sheet), for the drafter to look at
    python -m train.draft_label sheets --data external_data --attr dark_circles

    # 2. the drafter writes grades.csv (sheet,cell,grade[,note]); record them
    python -m train.draft_label record --data external_data --attr dark_circles \
        --grades grades.csv --labeller claude-draft-v1

    # 3. pick a stratified ~10% sample and load it into the collection kit's grading page
    python -m train.draft_label review-sample --data external_data --attr dark_circles --frac 0.1 \
        --to collect_data            # then the dermatologist grades it at /label

    # 4. after the dermatologist has graded: do the drafts agree well enough to use?
    python -m train.draft_label compare --data external_data --attr dark_circles --labels labels.csv

Files: external_data/draft_labels.csv (file, <attr>, label_kind=model_draft, labeller, created,
note) - never mixed into labels.jsonl, which holds human grades only. A model trained on
draft labels is reported as not shippable by train/train_concern.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.data import EYE_ATTRS, crop_for  # noqa: E402
from eval.rater_agreement import krippendorff_interval, weighted_kappa  # noqa: E402

PER_SHEET = 12
BAR = 0.667


def _photos(data: Path) -> List[Dict]:
    return [json.loads(l) for l in (data / "photos.jsonl").read_text().splitlines() if l.strip()]


def sheets(data: Path, attr: str, width: int = 420) -> Path:
    out = data / "sheets" / attr
    out.mkdir(parents=True, exist_ok=True)
    photos = sorted(_photos(data), key=lambda r: hashlib.sha256(r["file"].encode()).hexdigest())
    index = []
    for s in range(math.ceil(len(photos) / PER_SHEET)):
        cells = []
        for c, r in enumerate(photos[s * PER_SHEET:(s + 1) * PER_SHEET]):
            img = cv2.cvtColor(cv2.imread(str(data / "images" / r["file"])), cv2.COLOR_BGR2RGB)
            crop = crop_for(attr, img, np.asarray(r["landmarks"], np.float32), width)
            h = crop.shape[0]
            tile = np.full((h + 28, width, 3), 255, np.uint8)
            tile[28:] = crop
            cv2.putText(tile, f"{s + 1}-{c + 1}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            cells.append(tile)
            index.append({"sheet": s + 1, "cell": c + 1, "file": r["file"]})
        while len(cells) % 3:
            cells.append(np.full_like(cells[0], 255))
        rows = [np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)]
        grid = np.vstack(rows)
        cv2.imwrite(str(out / f"sheet_{s + 1:03d}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sheet", "cell", "file"])
        w.writeheader()
        w.writerows(index)
    print(f"{len(index)} photos on {math.ceil(len(index) / PER_SHEET)} sheets in {out}")
    return out


def record(data: Path, attr: str, grades: Path, labeller: str) -> Path:
    idx = {(int(r["sheet"]), int(r["cell"])): r["file"]
           for r in csv.DictReader(open(data / "sheets" / attr / "index.csv"))}
    dst = data / "draft_labels.csv"
    old = list(csv.DictReader(open(dst))) if dst.exists() else []
    keep = [r for r in old if not (r.get("labeller") == labeller and r.get("attr") == attr)]
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    new = []
    for r in csv.DictReader(open(grades)):
        f = idx.get((int(r["sheet"]), int(r["cell"])))
        if f is None or r.get("grade") in (None, ""):
            continue
        g = r["grade"].strip()
        if g.lower() in ("x", "na", "cannot"):
            new.append({"file": f, "attr": attr, "grade": "", "label_kind": "model_draft", "labeller": labeller,
                        "created": now, "note": "cannot grade: " + (r.get("note") or "")})
            continue
        v = int(g)
        if not 0 <= v <= 4:
            raise SystemExit(f"grade {v} out of range 0-4")
        new.append({"file": f, "attr": attr, "grade": v, "label_kind": "model_draft", "labeller": labeller,
                    "created": now, "note": r.get("note") or ""})
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "attr", "grade", "label_kind", "labeller", "created", "note"])
        w.writeheader()
        w.writerows(keep + new)
    # a training-ready view: file,<attr>,label_kind (what train_concern.py reads)
    with open(data / f"draft_{attr}_for_training.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", attr, "label_kind", "monk_group"])
        for r in keep + new:
            if r["attr"] == attr and r["grade"] != "":
                w.writerow([r["file"], r["grade"], "model_draft", ""])
    print(f"recorded {sum(1 for r in new if r['grade'] != '')} draft grades ({labeller})")
    return dst


def review_sample(data: Path, attr: str, frac: float, to: Path, seed: int = 7) -> List[str]:
    """Stratified by draft grade (and by source), so the dermatologist sees every grade, not
    mostly the common ones. At least 2 photos per grade where they exist."""
    drafts = [r for r in csv.DictReader(open(data / "draft_labels.csv")) if r["attr"] == attr and r["grade"] != ""]
    photos = {p["file"]: p for p in _photos(data)}
    by: Dict[str, List[str]] = {}
    for r in drafts:
        key = f'{r["grade"]}|{photos.get(r["file"], {}).get("source", "")}'
        by.setdefault(key, []).append(r["file"])
    pick: List[str] = []
    for key, files in sorted(by.items()):
        files = sorted(files, key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())
        pick += files[:max(2, int(round(len(files) * frac)))]
    (to / "images").mkdir(parents=True, exist_ok=True)
    pj = to / "photos.jsonl"
    have = {json.loads(l)["file"] for l in pj.read_text().splitlines() if l.strip()} if pj.exists() else set()
    with open(pj, "a", encoding="utf-8") as fh:
        for f in pick:
            if f in have:
                continue
            shutil.copy2(data / "images" / f, to / "images" / f)
            row = dict(photos[f])
            row["review_of_draft"] = True               # graders do NOT see the draft grade
            fh.write(json.dumps(row) + "\n")
    print(f"{len(pick)} photos ({len(pick) / max(1, len(drafts)):.0%}) queued for review in {to}")
    return pick


def compare(data: Path, attr: str, labels: Path) -> Dict:
    drafts = {r["file"]: int(r["grade"]) for r in csv.DictReader(open(data / "draft_labels.csv"))
              if r["attr"] == attr and r["grade"] != ""}
    human: Dict[str, List[int]] = {}
    for r in csv.DictReader(open(labels)):
        if r.get(attr) not in (None, "") and not r.get("cannot_grade"):
            human.setdefault(r["file"], []).append(int(r[attr]))
    both = [f for f in drafts if f in human]
    if len(both) < 10:
        return {"n": len(both), "verdict": "need at least 10 photos graded by both"}
    hm = [int(round(float(np.mean(human[f])))) for f in both]
    dr = [drafts[f] for f in both]
    alpha = krippendorff_interval({f: [drafts[f], float(np.mean(human[f]))] for f in both})
    kap = weighted_kappa(dr, hm)
    bias = float(np.mean(np.array(dr) - np.array(hm)))
    rep = {"n": len(both), "alpha_interval": round(alpha, 3) if alpha is not None else None,
           "kappa_quadratic": round(kap, 3) if kap is not None else None,
           "mean_draft_minus_human": round(bias, 2),
           "verdict": ("drafts usable for a prototype" if alpha is not None and alpha >= BAR
                       else "drafts NOT usable: re-grade or use human grades only")}
    (data / f"draft_review_{attr}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sheets", "record", "review-sample", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="external_data")
        p.add_argument("--attr", default="dark_circles")
        if name == "record":
            p.add_argument("--grades", required=True)
            p.add_argument("--labeller", required=True)
        if name == "review-sample":
            p.add_argument("--frac", type=float, default=0.1)
            p.add_argument("--to", default="collect_data")
        if name == "compare":
            p.add_argument("--labels", required=True, help="collect/ export with the dermatologist's grades")
    a = ap.parse_args(argv)
    d = Path(a.data)
    if a.cmd == "sheets":
        sheets(d, a.attr)
    elif a.cmd == "record":
        record(d, a.attr, Path(a.grades), a.labeller)
    elif a.cmd == "review-sample":
        review_sample(d, a.attr, a.frac, Path(a.to))
    else:
        compare(d, a.attr, Path(a.labels))


if __name__ == "__main__":
    main()
