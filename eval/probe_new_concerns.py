"""
Do the rule-based beta checks agree with human grades? Run this on your PC, where Kaggle works.

    # 1. graded faces (Apache 2.0): 200 images with 0-5 grades from one annotator
    kaggle datasets download -d killa92/facial-skin-analysis-and-type-classification -p data/killa92 --unzip
    python -m eval.probe_new_concerns grades --images data/killa92 --labels data/killa92/<sheet>.xlsx

    # 2. skin-tone sanity check (CC BY 4.0): folders dark / light / fair
    kaggle datasets download -d adityakammati/skintone-dataset -p data/skintone --unzip
    python -m eval.probe_new_concerns tone --images data/skintone/train

    # 3. your own collected photos (collect/ kit), once graded by 2+ raters
    python -m eval.probe_new_concerns grades --images collect_data/images --labels labels_mean.csv

PRE-REGISTERED CRITERIA - written down before any real result was seen (2026-12-19). Do not
edit them after looking at a result; if they change, say so in the commit and why.

  A beta check is PROMOTED (validated) only if ALL hold:
    1. Spearman rho with the human grade >= 0.35
    2. the bootstrap 95% CI lower bound of rho > 0.15
    3. rho with each confound (sharpness, mean face lightness, face size) is smaller in
       absolute value than rho with the grade - otherwise it is measuring the camera
    4. it measured (did not abstain on) at least 50% of the graded photos
  It is REMOVED if rho < 0.15 or the CI includes 0. Otherwise it stays beta.
  Skin tone passes its sanity check if Spearman rho between the ordinal folder label
  (dark=0, light=1, fair=2) and ITA is >= 0.5 (lighter label, higher ITA).

Reading the killa92 grades honestly (ROADMAP 2.1-2.4): one unnamed annotator, halo between
attributes, few high grades, images stretched to 640x640. A pass on it is encouraging, not
proof; a fail is strong evidence the check should not ship. 640 px images are too small for the
pores check (it needs 260 px between the eyes), so expect it to abstain there.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import concerns as C, quality  # noqa: E402

CRITERIA = {"min_rho": 0.35, "min_ci_low": 0.15, "min_measured_share": 0.5,
            "remove_below": 0.15, "tone_min_rho": 0.5}

# which column holds the grade for each check (case-insensitive regex on the header)
COLUMNS = {
    "under_eye_darkness": r"dark[\s_]*circle",
    "redness": r"redness",
    "dark_spots": r"dark[\s_]*spot|pigmentation",
    "pores": r"pore",
}
VALUE_KEY = {"under_eye_darkness": "darker_by_L", "redness": "redder_area_percent",
             "dark_spots": "count", "pores": "visible_per_cm2"}


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x))
    # average ties
    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / cnt)[inv]


def spearman(x, y) -> Optional[float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def boot_ci(x, y, n: int = 2000, seed: int = 0) -> Optional[Tuple[float, float]]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 10:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        r = spearman(x[i], y[i])
        if r is not None:
            vals.append(r)
    if not vals:
        return None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _detector():
    p = Path(__file__).resolve().parents[1] / "models" / "yunet.onnx"
    return cv2.FaceDetectorYN.create(str(p), "", (320, 320))


def run_one(det, path: Path) -> Optional[Dict[str, Any]]:
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
    small = cv2.resize(bgr, (int(w * s), int(h * s))) if s < 1 else bgr
    det.setInputSize((small.shape[1], small.shape[0]))
    _, f = det.detect(small)
    if f is None or not len(f):
        return {"face": False}
    f = max(f, key=lambda r: r[2] * r[3])
    box = tuple(float(v / s) for v in f[:4])
    lm = (np.asarray(f[4:14], np.float32) / s).reshape(5, 2)
    q = quality.assess(img, box, True, lm)
    r = C.measure(img, lm, q, overlays=False)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    x, y, bw, bh = (int(max(0, v)) for v in box)
    crop = gray[y:y + bh, x:x + bw]
    return {"face": True, "result": r,
            "confounds": {"sharpness": float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else None,
                          "mean_L": float(np.mean(crop)) if crop.size else None,
                          "face_size": float(bw * bh) / float(w * h)}}


def _read_labels(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            sys.exit("reading .xlsx needs: pip install openpyxl  (or save the sheet as CSV)")
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        head = [str(h or "").strip() for h in rows[0]]
        return [dict(zip(head, r)) for r in rows[1:] if any(v is not None for v in r)]
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def image_key(name: Any) -> str:
    """A file name without its image extension, for matching label rows to photos. Path.stem is
    wrong here: most killa92 rows name the photo without ".jpg" ("..._jpg.rf.<hash>"), and stem
    then cuts the hash off, so 128 of the 150 rows in the train sheet matched no photo."""
    base = re.split(r"[\\/]", str(name).strip())[-1].lower()
    return re.sub(r"\.(jpe?g|png)$", "", base)


def _image_for(row: Dict[str, Any], images: Path, index: Dict[str, Path]) -> Optional[Path]:
    for k, v in row.items():
        if v is None:
            continue
        if re.search(r"image|file|id", str(k), re.I):
            key = image_key(v)
            if key in index:
                return index[key]
    return None


def cmd_grades(a) -> Dict[str, Any]:
    images = Path(a.images)
    index = {image_key(p.name): p for p in images.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    rows = _read_labels(Path(a.labels))
    if not rows:
        sys.exit("no label rows")
    cols = {k: next((h for h in rows[0] if re.search(rx, str(h), re.I)), None) for k, rx in COLUMNS.items()}
    det = _detector()
    data: Dict[str, Dict[str, List[float]]] = {k: {"value": [], "grade": [], "sharpness": [], "mean_L": [], "face_size": []}
                                                for k in COLUMNS}
    tried = {k: 0 for k in COLUMNS}
    missing_img = 0
    for row in rows:
        p = _image_for(row, images, index)
        if p is None:
            missing_img += 1
            continue
        out = run_one(det, p)
        if not out or not out.get("face"):
            for k in COLUMNS:
                tried[k] += 1
            continue
        for k, col in cols.items():
            if col is None or row.get(col) in (None, ""):
                continue
            try:
                g = float(row[col])
            except (TypeError, ValueError):
                continue
            tried[k] += 1
            b = out["result"]["beta"].get(k) or {}
            if b.get("status") != "ok":
                continue
            data[k]["value"].append(float(b[VALUE_KEY[k]]))
            data[k]["grade"].append(g)
            for c, v in out["confounds"].items():
                data[k][c].append(v if v is not None else np.nan)
    report: Dict[str, Any] = {"criteria": CRITERIA, "columns_used": cols, "rows": len(rows),
                              "rows_without_image": missing_img, "checks": {}}
    for k, d in data.items():
        n = len(d["value"])
        rho = spearman(d["value"], d["grade"])
        ci = boot_ci(d["value"], d["grade"])
        conf = {c: spearman(d[c], d["grade"]) for c in ("sharpness", "mean_L", "face_size")}
        share = n / tried[k] if tried[k] else 0.0
        if rho is None:
            verdict = "not enough data"
        elif rho < CRITERIA["remove_below"] or (ci and ci[0] <= 0 <= ci[1]):
            verdict = "REMOVE"
        elif (rho >= CRITERIA["min_rho"] and ci and ci[0] > CRITERIA["min_ci_low"]
              and all(c is None or abs(c) < rho for c in conf.values())
              and share >= CRITERIA["min_measured_share"]):
            verdict = "PROMOTE"
        else:
            verdict = "KEEP BETA"
        report["checks"][k] = {"n_measured": n, "n_graded": tried[k], "measured_share": round(share, 3),
                               "rho": None if rho is None else round(rho, 3),
                               "ci95": None if ci is None else [round(ci[0], 3), round(ci[1], 3)],
                               "confound_rho_with_grade": {c: None if v is None else round(v, 3) for c, v in conf.items()},
                               "verdict": verdict}
    return report


def cmd_tone(a) -> Dict[str, Any]:
    order = {"dark": 0, "light": 1, "fair": 2}
    det = _detector()
    itas, labels, abst = [], [], 0
    for cls, rank in order.items():
        for p in sorted((Path(a.images) / cls).glob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            out = run_one(det, p)
            t = (out or {}).get("result", {}).get("skin_tone") or {}
            if t.get("status") != "ok":
                abst += 1
                continue
            itas.append(t["ita_degrees"])
            labels.append(rank)
    rho = spearman(labels, itas)
    by = {c: (round(float(np.median([i for i, l in zip(itas, labels) if l == r])), 1)
              if any(l == r for l in labels) else None) for c, r in order.items()}
    return {"criteria": {"tone_rho_at_least": CRITERIA["tone_min_rho"]}, "n": len(itas), "abstained": abst,
            "rho_label_vs_ita": None if rho is None else round(rho, 3), "median_ita_by_label": by,
            "verdict": "PASS" if rho is not None and rho >= CRITERIA["tone_min_rho"] else "FAIL"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grades")
    g.add_argument("--images", required=True)
    g.add_argument("--labels", required=True)
    g.add_argument("--out", default="reports/new_concerns_probe.json")
    t = sub.add_parser("tone")
    t.add_argument("--images", required=True)
    t.add_argument("--out", default="reports/skin_tone_probe.json")
    a = ap.parse_args(argv)
    rep = cmd_grades(a) if a.cmd == "grades" else cmd_tone(a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
