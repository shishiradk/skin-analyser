"""
Label-free falsification harness.

THE PROBLEM THIS SOLVES
You cannot VERIFY a skin model on photos of strangers, because you do not know their real
age, or whether that shadow is a wrinkle. But you can FALSIFY it: there are facts about face
photographs that hold no matter who is in them, and a model that breaks one is provably wrong
with zero labels and zero consent paperwork.

  INVARIANCE    The same face, mirrored / re-saved as JPEG / 3 degrees off / slightly brighter,
                is the same face. Scores that move are measuring the camera, not the skin.
  DIRECTION     Blur a face and the wrinkles are gone from the pixels. A wrinkle score that
                does not FALL is keying on something that is not a wrinkle. This is the exact
                failure that was reported by hand ("shows wrinkles even if it is not there"),
                and it is detectable without a single label.
  CONTRADICTION Two of our models disagreeing about the same face (predicted age 22, wrinkles
                "severe") means at least one is wrong, even though we cannot say which.
  REPEATABILITY Photos of one person taken seconds apart must agree. Spread within a burst is
                a pure noise floor: no score difference smaller than it can ever be trusted.

Every threshold below is PRE-REGISTERED in TOLERANCE / DIRECTIONAL_MIN_DROP so a run cannot be
rationalised after seeing the numbers. Change them in a commit, not in your head.

USAGE
    # against the deployed Space (all 5 models)
    python -m eval.invariants --images eval/images --api https://shishir11-skin-analyser-api.hf.space

    # against local checkpoints (faster; only the models present in checkpoints/)
    python -m eval.invariants --images eval/images --local

    # repeatability, if you shot bursts: eval/images/<subject>/*.jpg
    python -m eval.invariants --images eval/images --local --bursts

Any face photos work. They need no labels, so they need no ground truth and no annotator.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# --------------------------------------------------------------------------- pre-registration
#
# metric -> (comparison kind, tolerance, unit). A transform that should not change the face
# must not move a metric by more than this. Set BEFORE looking at any result.
#
#   abs         absolute difference in the metric's own unit
#   rel         relative difference, |a-b| / max(|a|,|b|, eps)
#   ordinal     integer grade; tolerance is the max allowed grade change
#   categorical string label; any flip is a violation
TOLERANCE: Dict[str, Tuple[str, Optional[float], str]] = {
    "age_years":            ("abs",         1.5,  "years"),
    "wrinkle_coverage_pct": ("rel",         0.25, "relative"),
    "wrinkle_class":        ("ordinal",     0,    "grades"),
    "acne_grade":           ("ordinal",     0,    "grades"),
    "skin_type_label":      ("categorical", None, ""),
    "t_zone_pct_of_face":   ("abs",         3.0,  "pp"),
}

# A transform that destroys wrinkle pixels must reduce the wrinkle score by at least this much,
# relatively. 0.30 = the heaviest blur has to cut coverage by 30%+. Anything less means the
# score is not driven by the thin high-frequency structures that wrinkles physically are.
DIRECTIONAL_MIN_DROP = 0.30

# ...but you cannot destroy a signal that was never there. A face the model already scores at
# essentially zero coverage has nothing to remove, so demanding a 30% drop from it would
# manufacture a failure. Such images are SKIPPED, not failed. The floor sits below the
# checkpoint's own "none" quartile (0.32% coverage), so no gradeable face is excluded.
DIRECTIONAL_MIN_BASELINE_PCT = 0.10

# Cross-model contradictions. (young age + heavy wrinkles) and (old age + no wrinkles) cannot
# both be right. These are reported as findings, not hard failures: skin genuinely varies.
CONTRADICTION_YOUNG_AGE = 25.0
CONTRADICTION_YOUNG_MAX_WRINKLE_CLASS = 1     # >= 2 ("moderate") on a face read as under 25
CONTRADICTION_OLD_AGE = 60.0
CONTRADICTION_OLD_MIN_WRINKLE_CLASS = 1       # 0 ("none") on a face read as over 60

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# --------------------------------------------------------------------------- transforms
def _pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a)


def _np(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _center_crop(a: np.ndarray, keep: float) -> np.ndarray:
    """Trim a border. Used after rotation so the black corners it creates are not fed to the
    model as if they were image content."""
    h, w = a.shape[:2]
    ch, cw = int(h * keep), int(w * keep)
    y, x = (h - ch) // 2, (w - cw) // 2
    return a[y:y + ch, x:x + cw]


def t_identity(a: np.ndarray) -> np.ndarray:
    return a.copy()


def t_hflip(a: np.ndarray) -> np.ndarray:
    return a[:, ::-1].copy()


def _t_jpeg(q: int) -> Callable[[np.ndarray], np.ndarray]:
    def f(a: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        _pil(a).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return _np(Image.open(buf))
    return f


def _t_rotate(deg: float) -> Callable[[np.ndarray], np.ndarray]:
    def f(a: np.ndarray) -> np.ndarray:
        r = _pil(a).rotate(deg, resample=Image.BICUBIC, expand=False)
        return _center_crop(_np(r), 0.92)
    return f


def _t_brightness(factor: float) -> Callable[[np.ndarray], np.ndarray]:
    def f(a: np.ndarray) -> np.ndarray:
        return _np(ImageEnhance.Brightness(_pil(a)).enhance(factor))
    return f


def _t_scale(factor: float) -> Callable[[np.ndarray], np.ndarray]:
    """Downscale then restore size: simulates a lower-resolution camera. Thin structures that
    survive this were never resolution-limited; wrinkles should not."""
    def f(a: np.ndarray) -> np.ndarray:
        im = _pil(a)
        w, h = im.size
        small = im.resize((max(8, int(w * factor)), max(8, int(h * factor))), Image.BICUBIC)
        return _np(small.resize((w, h), Image.BICUBIC))
    return f


def _t_blur(sigma: float) -> Callable[[np.ndarray], np.ndarray]:
    def f(a: np.ndarray) -> np.ndarray:
        if sigma <= 0:
            return a.copy()
        return _np(_pil(a).filter(ImageFilter.GaussianBlur(radius=sigma)))
    return f


def _t_shift(frac: float) -> Callable[[np.ndarray], np.ndarray]:
    """Crop the frame off-centre: the subject is the same, the framing is not."""
    def f(a: np.ndarray) -> np.ndarray:
        h, w = a.shape[:2]
        dy, dx = int(h * frac), int(w * frac)
        return a[dy:h, dx:w].copy()
    return f


# Transforms under which every score MUST hold still.
INVARIANCE: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity":       t_identity,          # catches nondeterminism in the model itself
    "hflip":          t_hflip,
    "jpeg_q90":       _t_jpeg(90),
    "jpeg_q70":       _t_jpeg(70),
    "rotate_+3deg":   _t_rotate(3),
    "rotate_-3deg":   _t_rotate(-3),
    "brightness_0.9": _t_brightness(0.9),
    "brightness_1.1": _t_brightness(1.1),
    "shift_3pct":     _t_shift(0.03),
}

# Ladders where the wrinkle score MUST fall monotonically: each step removes more of the
# high-frequency detail that a wrinkle physically is.
DIRECTIONAL_LADDERS: Dict[str, List[Tuple[str, Callable[[np.ndarray], np.ndarray]]]] = {
    "blur": [("sigma_0", _t_blur(0)), ("sigma_1", _t_blur(1.0)),
             ("sigma_2", _t_blur(2.0)), ("sigma_4", _t_blur(4.0))],
    "downscale": [("scale_1.00", _t_scale(1.0)), ("scale_0.50", _t_scale(0.5)),
                  ("scale_0.25", _t_scale(0.25))],
}


# --------------------------------------------------------------------------- scoring backends
class Backend:
    """Anything that turns an RGB array into the /analyze JSON."""
    name = "?"

    def analyze(self, arr: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError


class LocalBackend(Backend):
    def __init__(self, checkpoint_dir: str):
        from serve.analyzer import SkinAnalyzer
        self.a = SkinAnalyzer(checkpoint_dir=checkpoint_dir)
        if not self.a.loaded:
            raise SystemExit(f"No checkpoints loaded from {checkpoint_dir!r}.")
        self.name = f"local:{checkpoint_dir} loaded={','.join(self.a.loaded)}"

    def analyze(self, arr: np.ndarray) -> Dict[str, Any]:
        return self.a.analyze(arr, overlays=False)   # scores only; skip the PNG encoding


class ApiBackend(Backend):
    def __init__(self, base: str):
        try:
            import requests
        except ImportError:
            raise SystemExit("--api needs `pip install requests` (or use --local).")
        self._requests = requests
        self.base = base.rstrip("/")
        self.name = f"api:{self.base}"

    def analyze(self, arr: np.ndarray) -> Dict[str, Any]:
        buf = io.BytesIO()
        # PNG so the transport does not add its own JPEG artefacts on top of the transform
        # we are actually trying to measure.
        _pil(arr).save(buf, format="PNG")
        buf.seek(0)
        r = self._requests.post(f"{self.base}/analyze",
                                files={"file": ("t.png", buf, "image/png")}, timeout=180)
        r.raise_for_status()
        return r.json()


# --------------------------------------------------------------------------- comparison
def vector(result: Dict[str, Any]) -> Dict[str, Any]:
    """The comparable scalars from one analysis. A model that did not load is simply absent."""
    v: Dict[str, Any] = {"face_detected": result.get("face_detected")}
    if isinstance(result.get("age"), dict):
        v["age_years"] = result["age"].get("predicted_age")
    if isinstance(result.get("wrinkle"), dict):
        v["wrinkle_coverage_pct"] = result["wrinkle"].get("coverage_percent")
        v["wrinkle_class"] = result["wrinkle"].get("severity_class")
    if isinstance(result.get("acne"), dict):
        v["acne_grade"] = result["acne"].get("grade")
    if isinstance(result.get("skin_type"), dict):
        v["skin_type_label"] = result["skin_type"].get("label")
    if isinstance(result.get("oily_regions"), dict):
        v["t_zone_pct_of_face"] = result["oily_regions"].get("t_zone_percent_of_face")
    return v


def delta(metric: str, a: Any, b: Any) -> Optional[Tuple[float, bool]]:
    """(magnitude, violates_tolerance) for one metric between baseline a and transformed b."""
    kind, tol, _ = TOLERANCE[metric]
    if a is None or b is None:
        return None
    if kind == "categorical":
        return (0.0 if a == b else 1.0, a != b)
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return None
    if kind == "abs":
        d = abs(fa - fb)
    elif kind == "rel":
        d = abs(fa - fb) / max(abs(fa), abs(fb), 1e-9)
    else:                                                   # ordinal
        d = abs(fa - fb)
    return (d, d > (tol if tol is not None else 0))


# --------------------------------------------------------------------------- the suite
def run_invariance(backend: Backend, images: List[Path], verbose: bool) -> Dict[str, Any]:
    """Score every image under every no-op transform and collect the drift."""
    per_transform: Dict[str, Dict[str, List[float]]] = {}
    detector_flips: List[Dict[str, Any]] = []
    baselines: Dict[str, Dict[str, Any]] = {}

    for p in images:
        arr = _np(Image.open(p))
        base = vector(backend.analyze(arr))
        baselines[str(p)] = base
        if verbose:
            print(f"  {p.name:28s} baseline {_fmt(base)}")

        for tname, fn in INVARIANCE.items():
            got = vector(backend.analyze(fn(arr)))
            if base.get("face_detected") and not got.get("face_detected"):
                detector_flips.append({"image": p.name, "transform": tname})
            for metric in TOLERANCE:
                d = delta(metric, base.get(metric), got.get(metric))
                if d is None:
                    continue
                per_transform.setdefault(tname, {}).setdefault(metric, []).append(d[0])

    out: Dict[str, Any] = {"detector_flips": detector_flips, "transforms": {}}
    for tname, metrics in per_transform.items():
        row: Dict[str, Any] = {}
        for metric, vals in metrics.items():
            kind, tol, unit = TOLERANCE[metric]
            limit = tol if tol is not None else 0
            viol = [v for v in vals if v > limit]
            row[metric] = {
                "n": len(vals),
                "mean": round(float(np.mean(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "tolerance": limit,
                "unit": unit,
                "n_violations": len(viol),
                "pass": not viol,
            }
        out["transforms"][tname] = row
    out["baselines"] = baselines
    return out


def run_directional(backend: Backend, images: List[Path], verbose: bool) -> Dict[str, Any]:
    """Wrinkle coverage must fall as we destroy the pixels a wrinkle is made of."""
    out: Dict[str, Any] = {}
    for ladder, steps in DIRECTIONAL_LADDERS.items():
        rows: List[Dict[str, Any]] = []
        for p in images:
            arr = _np(Image.open(p))
            cov: List[Optional[float]] = []
            for _, fn in steps:
                cov.append(vector(backend.analyze(fn(arr))).get("wrinkle_coverage_pct"))
            if any(c is None for c in cov):
                continue
            c = [float(x) for x in cov]
            first, last = c[0], c[-1]
            # nothing to destroy -> the test is inapplicable, not failed
            if first < DIRECTIONAL_MIN_BASELINE_PCT:
                rows.append({"image": p.name, "coverage": [round(x, 3) for x in c],
                             "skipped": "baseline coverage below "
                                        f"{DIRECTIONAL_MIN_BASELINE_PCT}% - no wrinkle signal "
                                        "to remove"})
                if verbose:
                    print(f"  skip {ladder:10s} {p.name:24s} baseline {first:.3f}% too low")
                continue
            drop = (first - last) / first
            # monotone means every step is <= the one before (small slack for model noise)
            inversions = sum(1 for i in range(1, len(c)) if c[i] > c[i - 1] * 1.05)
            rows.append({
                "image": p.name,
                "coverage": [round(x, 3) for x in c],
                "relative_drop": round(drop, 3),
                "inversions": inversions,
                "pass": drop >= DIRECTIONAL_MIN_DROP and inversions == 0,
            })
            if verbose:
                mark = "ok  " if rows[-1]["pass"] else "FAIL"
                print(f"  {mark} {ladder:10s} {p.name:24s} {rows[-1]['coverage']} "
                      f"drop={drop:+.0%} inv={inversions}")
        graded = [r for r in rows if "skipped" not in r]
        n_pass = sum(1 for r in graded if r["pass"])
        out[ladder] = {
            "steps": [s[0] for s in steps],
            "n": len(graded),
            "n_pass": n_pass,
            "n_skipped": len(rows) - len(graded),
            "min_relative_drop_required": DIRECTIONAL_MIN_DROP,
            # no gradeable image is not a pass; it means the test never ran
            "pass": bool(graded) and n_pass == len(graded),
            "detail": rows,
        }
    return out


def run_contradictions(baselines: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Two models on one face that cannot both be right."""
    found = []
    for img, v in baselines.items():
        age, wc = v.get("age_years"), v.get("wrinkle_class")
        if age is None or wc is None:
            continue
        if age < CONTRADICTION_YOUNG_AGE and wc > CONTRADICTION_YOUNG_MAX_WRINKLE_CLASS:
            found.append({"image": Path(img).name, "age": age, "wrinkle_class": wc,
                          "why": f"read as under {CONTRADICTION_YOUNG_AGE:.0f} but graded "
                                 f"moderate/severe wrinkles"})
        if age > CONTRADICTION_OLD_AGE and wc < CONTRADICTION_OLD_MIN_WRINKLE_CLASS:
            found.append({"image": Path(img).name, "age": age, "wrinkle_class": wc,
                          "why": f"read as over {CONTRADICTION_OLD_AGE:.0f} but graded no "
                                 f"wrinkles at all"})
    return found


def run_bursts(backend: Backend, root: Path, verbose: bool) -> Dict[str, Any]:
    """Spread within one person's burst = the noise floor. No difference smaller than this
    is real, so it is the smallest change the product may ever report as progress."""
    out: Dict[str, Any] = {}
    for sub in sorted(d for d in root.iterdir() if d.is_dir()):
        shots = sorted(p for p in sub.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if len(shots) < 2:
            continue
        vecs = [vector(backend.analyze(_np(Image.open(p)))) for p in shots]
        row: Dict[str, Any] = {"n_shots": len(shots)}
        for metric, (kind, _tol, unit) in TOLERANCE.items():
            vals = [v.get(metric) for v in vecs if v.get(metric) is not None]
            if len(vals) < 2:
                continue
            if kind == "categorical":
                row[metric] = {"distinct_labels": sorted(set(map(str, vals))),
                               "stable": len(set(map(str, vals))) == 1}
            else:
                f = [float(x) for x in vals]
                row[metric] = {"min": round(min(f), 3), "max": round(max(f), 3),
                               "spread": round(max(f) - min(f), 3),
                               "std": round(float(np.std(f)), 3), "unit": unit}
        out[sub.name] = row
        if verbose:
            print(f"  burst {sub.name}: {row}")
    return out


# --------------------------------------------------------------------------- reporting
def _fmt(v: Dict[str, Any]) -> str:
    bits = []
    for k in ("age_years", "wrinkle_coverage_pct", "wrinkle_class", "acne_grade",
              "skin_type_label", "t_zone_pct_of_face"):
        if v.get(k) is not None:
            bits.append(f"{k}={v[k]}")
    return " ".join(bits) or "(no models)"


def summarise(report: Dict[str, Any]) -> List[str]:
    findings: List[str] = []
    for tname, metrics in report.get("invariance", {}).get("transforms", {}).items():
        for metric, r in metrics.items():
            if not r["pass"]:
                findings.append(
                    f"INVARIANCE {tname}: {metric} moved past tolerance on "
                    f"{r['n_violations']}/{r['n']} images (max {r['max']} {r['unit']}, "
                    f"tolerance {r['tolerance']})")
    flips = report.get("invariance", {}).get("detector_flips", [])
    if flips:
        names = sorted({f["transform"] for f in flips})
        findings.append(f"FACE DETECTION lost the face under a no-op transform "
                        f"{len(flips)} time(s): {', '.join(names)}")
    for ladder, r in report.get("directional", {}).items():
        if r["pass"]:
            continue
        if r["n"] == 0:
            # not a model failure - we simply had no image with enough wrinkle signal to test
            findings.append(
                f"DIRECTIONAL {ladder}: NOT RUN - all {r['n_skipped']} image(s) had baseline "
                f"coverage too low to test. Add faces that actually show wrinkles.")
        else:
            findings.append(
                f"DIRECTIONAL {ladder}: wrinkle coverage failed to fall as required on "
                f"{r['n'] - r['n_pass']}/{r['n']} images "
                f"(needs >={r['min_relative_drop_required']:.0%} drop, monotone) - "
                f"the score is not driven by wrinkle pixels")
    n_contra = len(report.get("contradictions", []))
    if n_contra:
        findings.append(f"CONTRADICTION: age and wrinkle disagree on {n_contra} image(s)")
    return findings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory of face photos (no labels needed)")
    ap.add_argument("--api", help="base URL of a running API, e.g. https://...hf.space")
    ap.add_argument("--local", action="store_true", help="load checkpoints in-process")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--bursts", action="store_true",
                    help="treat subdirectories as per-subject bursts and measure repeatability")
    ap.add_argument("--limit", type=int, default=0, help="cap number of images (0 = all)")
    ap.add_argument("--out", default="reports/invariants.json")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    if bool(args.api) == bool(args.local):
        ap.error("pass exactly one of --api or --local")

    root = Path(args.images)
    if not root.is_dir():
        ap.error(f"{root} is not a directory")
    images = sorted(p for p in root.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if args.limit:
        images = images[:args.limit]
    if not images and not args.bursts:
        ap.error(f"no images in {root} (looked for {sorted(IMAGE_SUFFIXES)})")

    backend: Backend = ApiBackend(args.api) if args.api else LocalBackend(args.checkpoints)
    verbose = not args.quiet
    t0 = time.time()

    n_calls = len(images) * (1 + len(INVARIANCE)
                             + sum(len(s) for s in DIRECTIONAL_LADDERS.values()))
    print(f"backend : {backend.name}")
    print(f"images  : {len(images)}   ~{n_calls} model calls\n")

    if verbose:
        print("[1/3] invariance")
    inv = run_invariance(backend, images, verbose)
    if verbose:
        print("\n[2/3] directional (blur / downscale must reduce wrinkle coverage)")
    direc = run_directional(backend, images, verbose)
    if verbose:
        print("\n[3/3] cross-model contradictions")
    contra = run_contradictions(inv["baselines"])

    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": backend.name,
        "n_images": len(images),
        "preregistered": {
            "tolerance": {k: {"kind": v[0], "limit": v[1], "unit": v[2]}
                          for k, v in TOLERANCE.items()},
            "directional_min_relative_drop": DIRECTIONAL_MIN_DROP,
        },
        "invariance": inv,
        "directional": direc,
        "contradictions": contra,
    }
    if args.bursts:
        report["repeatability"] = run_bursts(backend, root, verbose)

    findings = summarise(report)
    report["findings"] = findings
    report["verdict"] = "PASS" if not findings else "FAIL"
    report["elapsed_seconds"] = round(time.time() - t0, 1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print(f"VERDICT: {report['verdict']}   ({len(findings)} finding(s), "
          f"{report['elapsed_seconds']}s)")
    for f in findings:
        print(f"  - {f}")
    if not findings:
        print("  no invariant violated - this does NOT mean the model is accurate,")
        print("  only that it is self-consistent. Accuracy still needs labels.")
    print(f"\nreport: {out}")
    print("=" * 74)
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
