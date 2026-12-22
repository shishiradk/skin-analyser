"""
Engineering checks for serve/concerns.py: inject known changes into faces and see whether the
measurements recover them, and how much global lighting moves them.

    python -m eval.validate_concerns_synthetic [--out reports/new_concerns_synthetic.json]

Faces used:
  * synthetic   - drawn in the canonical frame (eval/synthetic_face.py), then sensor noise and
                  JPEG q85. Always available.
  * astronaut   - scikit-image's "astronaut" photo (NASA portrait of Eileen Collins, public
                  domain), upscaled 4x (and 6x for pores) with noise + JPEG. Only if
                  scikit-image is installed. One real face is a weak sample: it is studio-lit
                  from one side, which is useful for seeing the lighting guards fire.

This is NOT clinical validation. It shows the code measures what it claims to measure. Whether
that measurement agrees with human grades is eval/probe_new_concerns.py's job.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import concerns as C  # noqa: E402
from eval import synthetic_face as S  # noqa: E402


def _fit(x: List[float], y: List[float]) -> Dict[str, float]:
    x_, y_ = np.asarray(x, float), np.asarray(y, float)
    A = np.vstack([x_, np.ones_like(x_)]).T
    (m, c), *_ = np.linalg.lstsq(A, y_, rcond=None)
    pred = m * x_ + c
    ss = float(((y_ - y_.mean()) ** 2).sum()) or 1e-9
    return {"slope": round(float(m), 3), "intercept": round(float(c), 2),
            "r2": round(1.0 - float(((y_ - pred) ** 2).sum()) / ss, 3)}


def _faces(use_astronaut: bool) -> Dict[str, Dict[str, Any]]:
    faces: Dict[str, Dict[str, Any]] = {}
    for tone, lab in (("synthetic_light", (70.0, 9.0, 16.0)), ("synthetic_medium", (58.0, 12.0, 20.0)),
                      ("synthetic_dark", (40.0, 12.0, 18.0))):
        img, lm = S.synthetic_face(lab, scale=1.25)
        faces[tone] = {"img": S.phone_pipeline(img), "lm": lm, "real": False}
        img2, lm2 = S.synthetic_face(lab, scale=2.0)
        faces[tone]["hi"] = (S.phone_pipeline(img2), lm2)
    if use_astronaut:
        try:
            from skimage import data
            base = data.astronaut()
        except Exception:
            base = None
        if base is not None:
            det = cv2.FaceDetectorYN.create(str(Path(__file__).resolve().parents[1] / "models" / "yunet.onnx"),
                                            "", (base.shape[1], base.shape[0]))
            _, f = det.detect(cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
            if f is not None and len(f):
                lm0 = f[0][4:14].reshape(5, 2).astype(np.float32)
                big = cv2.resize(base, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                hi = cv2.resize(base, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
                faces["astronaut_x4"] = {"img": S.phone_pipeline(big), "lm": lm0 * 4, "real": True,
                                         "hi": (S.phone_pipeline(hi), lm0 * 6)}
    return faces


def check_lab() -> Dict[str, Any]:
    cases = {"red": ((255, 0, 0), (53.24, 80.09, 67.20)), "white": ((255, 255, 255), (100.0, 0.0, 0.0)),
             "mid_grey": ((119, 119, 119), (50.0, 0.0, 0.0))}
    out = {}
    for k, (rgb, ref) in cases.items():
        lab = C.srgb_to_lab(np.array(rgb, float))
        out[k] = {"got": [round(float(v), 2) for v in lab], "expected": list(ref),
                  "max_err": round(float(np.max(np.abs(lab - np.array(ref)))), 2)}
    return out


def check_tone(faces) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, f in faces.items():
        base = C.measure(f["img"], f["lm"], None)["skin_tone"]
        row = {"ita": base.get("ita_degrees"), "category": base.get("category"),
               "range": base.get("range_degrees"), "reliability": base.get("reliability")}
        if not f["real"]:
            L, _, b = {"synthetic_light": (70, 9, 16), "synthetic_medium": (58, 12, 20),
                       "synthetic_dark": (40, 12, 18)}[name]
            row["true_ita"] = round(math.degrees(math.atan2(L - 50, b)), 1)
        shifts = {}
        for lbl, im in (("exposure_x0.7", S.exposure(f["img"], 0.7)), ("exposure_x1.4", S.exposure(f["img"], 1.4)),
                        ("warm_light", S.white_balance(f["img"], 1.12, 0.85)),
                        ("cool_light", S.white_balance(f["img"], 0.9, 1.15))):
            r = C.measure(im, f["lm"], None)["skin_tone"]
            if r.get("status") == "ok" and base.get("status") == "ok":
                shifts[lbl] = {"ita": r["ita_degrees"], "shift": round(r["ita_degrees"] - base["ita_degrees"], 1),
                               "category": r["category"]}
        row["lighting_shifts"] = shifts
        out[name] = row
    return out


def check_under_eye(faces) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, f in faces.items():
        M, _ = C.align(f["lm"])
        w = S.under_eye_weight(M, f["img"].shape)
        xs, ys, status = [], [], []
        for k in (0, 2, 4, 6, 8, 12):
            im = S.shift_lab(f["img"], w, dL=-k) if k else f["img"]
            r = C.measure(im, f["lm"], None)["beta"]["under_eye_darkness"]
            status.append(r.get("status"))
            if r.get("status") == "ok":
                xs.append(k)
                ys.append(r["darker_by_L"])
        row = {"injected": [0, 2, 4, 6, 8, 12], "measured": ys, "status": status}
        if len(xs) >= 3:
            row["fit"] = _fit(xs, ys)
        rr = []
        for lbl, im in (("exposure_x0.7", S.exposure(f["img"], 0.7)), ("warm_light", S.white_balance(f["img"], 1.12, 0.85))):
            r = C.measure(S.shift_lab(im, w, dL=-6), f["lm"], None)["beta"]["under_eye_darkness"]
            rr.append({lbl: r.get("darker_by_L", r.get("reason"))})
        row["with_6_injected_under_lighting_change"] = rr
        out[name] = row
    return out


def _match(truth_centres, diam_mm, det: np.ndarray, skin: np.ndarray):
    """Recall over injected spots that landed on measured skin; precision over detections."""
    n, lab_cc = cv2.connectedComponents(det.astype(np.uint8), connectivity=8)
    px_per_mm = C.U / C.MM_PER_IOD
    hit_comp, eligible, found = set(), 0, 0
    for (x, y), d in zip(truth_centres, diam_mm):
        xi, yi = int(round(x)), int(round(y))
        if not skin[yi, xi]:
            continue
        eligible += 1
        r = int(math.ceil(d * px_per_mm / 2.0)) + 1
        win = lab_cc[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1]
        ids = set(np.unique(win[win > 0]).tolist())
        if ids:
            found += 1
            hit_comp |= ids
    fp = (n - 1) - len(hit_comp)
    return {"on_skin": eligible, "found": found,
            "recall": round(found / eligible, 3) if eligible else None,
            "false_detections": int(fp)}


def check_spots(faces) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rng = np.random.default_rng(7)
    for name, f in faces.items():
        M, _ = C.align(f["lm"])
        clean = C.measure(f["img"], f["lm"], None)["beta"]["dark_spots"]
        row: Dict[str, Any] = {"clean_face_count": clean.get("count", clean.get("reason"))}
        for contrast in (4, 6, 10, 16):
            centres = S.spot_centres(15, seed=contrast)
            diam = list(rng.uniform(1.5, 8.0, len(centres)))
            w, truth = S.spots_weight(M, f["img"].shape, centres, diam)
            for lbl, im in (("", S.shift_lab(f["img"], w, dL=-contrast, db=contrast * 0.3)),
                            ("_dim_light", S.exposure(S.shift_lab(f["img"], w, dL=-contrast, db=contrast * 0.3), 0.7))):
                r = C.measure(im, f["lm"], None)["beta"]["dark_spots"]
                if r.get("status") != "ok":
                    row[f"contrast_{contrast}{lbl}"] = r.get("reason")
                    continue
                row[f"contrast_{contrast}{lbl}"] = {"count": r["count"],
                                                    **_match(centres, diam, C._DEBUG["spots"], C._DEBUG["skin_tight"])}
        out[name] = row
    return out


def check_redness(faces) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, f in faces.items():
        M, _ = C.align(f["lm"])
        clean = C.measure(f["img"], f["lm"], None)["beta"]["redness"]
        row: Dict[str, Any] = {"clean": clean.get("redder_area_percent", clean.get("reason"))}
        w, truth = S.region_weight(M, f["img"].shape, ["cheek_l"], frac=0.8)
        for da in (3, 6, 10, 15):
            r = C.measure(S.shift_lab(f["img"], w, da=da), f["lm"], None)["beta"]["redness"]
            row[f"cheek_a_plus_{da}"] = r.get("redder_area_percent", r.get("reason"))
        # what share of the measured skin the injected patch actually covers
        sk = C._DEBUG.get("skin_tight")
        if sk is not None:
            row["true_patch_percent_of_measured_skin"] = round(100.0 * float((truth & sk).sum()) / max(1, int(sk.sum())), 1)
        im = S.white_balance(S.shift_lab(f["img"], w, da=10), 1.12, 0.85)
        r = C.measure(im, f["lm"], None)["beta"]["redness"]
        row["a_plus_10_under_warm_light"] = r.get("redder_area_percent", r.get("reason"))
        out[name] = row
    return out


def check_pores(faces) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, f in faces.items():
        img, lm = f["hi"]
        M, _ = C.align(lm)
        M2 = M * 2.0
        row: Dict[str, Any] = {}
        xs, ys = [], []
        for d in (0, 20, 50, 100):
            im = S.shift_lab(img, S.pores_weight(M2, img.shape, d), dL=-8) if d else img
            r = C.measure(im, lm, None)["beta"]["pores"]
            row[f"injected_{d}_per_cm2"] = r.get("visible_per_cm2", r.get("reason"))
            if r.get("status") == "ok":
                xs.append(d)
                ys.append(r["visible_per_cm2"])
        if len(xs) >= 3:
            row["fit"] = _fit(xs, ys)
        small = cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        r = C.measure(small, lm * 0.6, None)["beta"]["pores"]
        row["smaller_photo_abstains"] = r.get("status") == "abstained"
        out[name] = row
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/new_concerns_synthetic.json")
    ap.add_argument("--no-astronaut", action="store_true")
    a = ap.parse_args(argv)
    faces = _faces(not a.no_astronaut)
    rep = {
        "what_this_is": "injection checks of the rule-based measurements; NOT agreement with human grades",
        "faces": list(faces),
        "lab_conversion": check_lab(),
        "skin_tone": check_tone(faces),
        "under_eye_darkness": check_under_eye(faces),
        "dark_spots": check_spots(faces),
        "redness": check_redness(faces),
        "pores": check_pores(faces),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
