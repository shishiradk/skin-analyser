"""
Score the deployed models against a LABELLED set of real photos (eval/PROTOCOL.md §9).

    python -m eval.score_labelled --images eval/images --labels eval/labels.csv --local
    python -m eval.score_labelled --images eval/images --labels eval/labels.csv --api https://...

The label file needs only `file` and `birth_year`; every optional column (fitzpatrick, lighting,
wrinkle_rank, acne_present, skin_type) adds a section. Thresholds are PROTOCOL §5, held here as
constants so the code and the document cannot drift apart silently. Each line prints PASS/FAIL;
the exit code is the number of failed lines.

WHAT THIS IS FOR - and the one line that validates the rest
Every number this project has quoted so far is on a dataset's own held-out split. This is the
first measurement on phone photos of real people with known truth. PROTOCOL §0: before the
scorer's silence on anything means anything, it must catch the bug we already know about - the
wrinkle model firing on young, clear faces. That is the "wrinkle false positives on under-25s"
line. If the set contains no under-25s, that line prints NOT RUN, and you should read the whole
report with that in mind.

Sample-size honesty is printed with every number: at n=60 and ~5 y residual spread the age MAE
has a standard error of ~0.65 y, and zero failures in 20 under-25s bounds the false-positive
rate at ~15% (rule of three), not at zero.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from eval.invariants import ApiBackend, Backend, LocalBackend, _np
from serve import schema

# --------------------------------------------------------------------------- PROTOCOL §5
THRESH = {
    "age_mae_years_max":            6.0,    # val is 4.15; expect domain shift
    "wrinkle_fp_under25_max":       0,      # severity >= 2 on an under-25: the known bug
    "wrinkle_spearman_min":         0.5,    # vs the pairwise-consensus rank
    "acne_balanced_acc_min":        0.55,   # vs acne_present
    "skin_type_acc_min":            0.50,   # vs self-report (3 classes, chance 0.33)
    "face_detect_rate_min":         0.95,   # of usable photos
}
UNDER = 25                                   # "young, clear" for the wrinkle false-positive test
WRINKLE_FP_CLASS = 2                         # severity_class >= this counts as a false positive
N_BOOT = 2000


# --------------------------------------------------------------------------- helpers
def _boot_ci(x: np.ndarray, seed: int = 0):
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(N_BOOT)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _balanced_acc(y: np.ndarray, p: np.ndarray) -> float:
    accs = []
    for c in sorted(set(y.tolist())):
        m = y == c
        accs.append(float((p[m] == c).mean()))
    return float(np.mean(accs)) if accs else float("nan")


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _verdict(name: str, ok: Optional[bool], detail: str) -> Dict[str, Any]:
    tag = "PASS" if ok else ("FAIL" if ok is False else "NOT RUN")
    print(f"  [{tag:7s}] {name:36s} {detail}")
    return {"check": name, "status": tag, "detail": detail}


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--api")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--out", default="reports/real_world_eval.json")
    ap.add_argument("--photo-year", type=int, default=time.localtime().tm_year,
                    help="used when a row has no photo_year")
    a = ap.parse_args()
    if bool(a.api) == bool(a.local):
        ap.error("pass exactly one of --api or --local")

    root = Path(a.images)
    with open(a.labels, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh)]
    if not rows or "file" not in rows[0] or "birth_year" not in rows[0]:
        ap.error("labels CSV needs at least columns: file, birth_year")

    backend: Backend = ApiBackend(a.api) if a.api else LocalBackend(a.checkpoints)
    print(f"backend : {backend.name}")
    print(f"labels  : {len(rows)} rows from {a.labels}\n")

    # ---- run every photo once, keep the raw + normalised result ---------------------------
    recs: List[Dict[str, Any]] = []
    missing = 0
    t0 = time.time()
    for r in rows:
        p = root / r["file"]
        if not p.is_file():
            missing += 1
            print(f"  missing: {p}")
            continue
        raw = backend.analyze(_np(Image.open(p)))
        norm = schema.normalise(raw)
        mets = {m["id"]: m for m in norm.get("metrics", [])}
        by = _f(r.get("birth_year")); py = _f(r.get("photo_year")) or a.photo_year
        recs.append({
            "file": r["file"],
            "true_age": (py - by) if by is not None else None,
            "fitzpatrick": _f(r.get("fitzpatrick")),
            "lighting": (r.get("lighting") or "").strip().lower() or None,
            "wrinkle_rank": _f(r.get("wrinkle_rank")),
            "acne_present": _f(r.get("acne_present")),
            "skin_type_self": (r.get("skin_type") or "").strip().lower() or None,
            "face_detected": bool(raw.get("face_detected")),
            "quality_usable": bool((raw.get("image_quality") or {}).get("usable")),
            "quality_score": (raw.get("image_quality") or {}).get("score"),
            "pred_age": (raw.get("age") or {}).get("predicted_age"),
            "age_uncertainty": mets.get("age", {}).get("uncertainty"),
            "wrinkle_class": (raw.get("wrinkle") or {}).get("severity_class"),
            "wrinkle_coverage": (raw.get("wrinkle") or {}).get("coverage_percent"),
            "acne_category": mets.get("acne", {}).get("category"),
            "acne_grade": (raw.get("acne") or {}).get("grade"),
            "skin_type_pred": (raw.get("skin_type") or {}).get("label"),
        })
    print(f"\nscored {len(recs)} photos in {time.time() - t0:.0f}s ({missing} listed but missing)\n")
    if not recs:
        print("nothing to score"); return 1

    checks: List[Dict[str, Any]] = []
    sections: Dict[str, Any] = {}
    print("PROTOCOL §5 thresholds")

    # ---- face detection + quality gate ---------------------------------------------------
    fd = np.array([x["face_detected"] for x in recs], dtype=float)
    q = np.array([x["quality_usable"] for x in recs], dtype=float)
    rate = float(fd.mean())
    checks.append(_verdict("face detected", rate >= THRESH["face_detect_rate_min"],
                           f"{rate:.1%} of {len(recs)} (min {THRESH['face_detect_rate_min']:.0%})"))
    sections["face_detect_rate"] = rate
    sections["quality_usable_rate"] = float(q.mean())
    print(f"  [info   ] {'quality gate usable':36s} {q.mean():.1%} - not a threshold; photos it "
          f"rejects are the ones to look at by eye")

    # ---- age ------------------------------------------------------------------------------
    aged = [x for x in recs if x["true_age"] is not None and x["pred_age"] is not None and x["face_detected"]]
    if aged:
        t = np.array([x["true_age"] for x in aged]); p = np.array([x["pred_age"] for x in aged])
        ae = np.abs(p - t); mae = float(ae.mean()); lo, hi = _boot_ci(ae)
        se = float(ae.std(ddof=1) / np.sqrt(len(ae))) if len(ae) > 1 else float("nan")
        checks.append(_verdict("age MAE", mae <= THRESH["age_mae_years_max"],
                               f"{mae:.2f} y  95% CI [{lo:.2f}, {hi:.2f}]  n={len(ae)}  "
                               f"(max {THRESH['age_mae_years_max']}; SE ~{se:.2f} y - differences "
                               f"smaller than that are noise)"))
        signed = float((p - t).mean())
        dec = (np.clip(t, 0, 99) // 10 * 10).astype(int)
        by_dec = {int(d): {"n": int((dec == d).sum()), "mae": float(ae[dec == d].mean()),
                           "signed": float((p - t)[dec == d].mean())} for d in sorted(set(dec.tolist()))}
        inband = float(np.mean([abs(x["pred_age"] - x["true_age"]) <= (x["age_uncertainty"] or 0)
                                for x in aged if x["age_uncertainty"] is not None])) if any(
            x["age_uncertainty"] is not None for x in aged) else None
        sections["age"] = {"n": len(ae), "mae": mae, "ci95": [lo, hi], "se": se, "mean_signed": signed,
                           "by_decade": by_dec, "within_stated_uncertainty": inband}
        print(f"  [info   ] {'age signed error':36s} {signed:+.2f} y (negative = reads too young)")
        if inband is not None:
            print(f"  [info   ] {'age inside its own +/- band':36s} {inband:.0%} of faces "
                  f"(a calibrated band would put ~55-60% inside)")
        fz = [x for x in aged if x["fitzpatrick"] is not None]
        if len(fz) >= 5:
            byf: Dict[int, List[float]] = defaultdict(list)
            for x in fz:
                byf[int(x["fitzpatrick"])].append(abs(x["pred_age"] - x["true_age"]))
            sections["age"]["by_fitzpatrick"] = {k: {"n": len(v), "mae": float(np.mean(v))} for k, v in sorted(byf.items())}
            print("  [info   ] age MAE by Fitzpatrick: " + "  ".join(f"{k}:{np.mean(v):.1f}(n{len(v)})" for k, v in sorted(byf.items())))
    else:
        checks.append(_verdict("age MAE", None, "no rows with birth_year + a detected face"))

    # ---- wrinkle: the known bug -------------------------------------------------------------
    young = [x for x in recs if x["true_age"] is not None and x["true_age"] < UNDER
             and x["wrinkle_class"] is not None and x["face_detected"]]
    if young:
        fp = [x["file"] for x in young if x["wrinkle_class"] >= WRINKLE_FP_CLASS]
        ub = 3.0 / len(young) if not fp else None                       # rule of three
        detail = (f"{len(fp)}/{len(young)} under-{UNDER}s graded severity>={WRINKLE_FP_CLASS}"
                  + (f"  (0 seen -> 95% upper bound on the rate ~{ub:.0%}, not zero)" if ub else
                     f"  -> {fp[:5]}"))
        checks.append(_verdict("wrinkle false positives on under-25s",
                               len(fp) <= THRESH["wrinkle_fp_under25_max"], detail))
        sections["wrinkle_fp_under25"] = {"n": len(young), "false_positives": fp,
                                          "rule_of_three_upper_bound": ub}
    else:
        n_young_any = sum(1 for x in recs if x["true_age"] is not None and x["true_age"] < UNDER)
        why = (f"no under-{UNDER}s in the set" if n_young_any == 0 else
               f"{n_young_any} under-{UNDER}s listed but none had a detected face")
        checks.append(_verdict("wrinkle false positives on under-25s", None,
                               f"{why} - PROTOCOL §0: this eval is UNVALIDATED"))

    ranked = [x for x in recs if x["wrinkle_rank"] is not None and x["wrinkle_coverage"] is not None and x["face_detected"]]
    if len(ranked) >= 8:
        rho = _spearman(np.array([x["wrinkle_rank"] for x in ranked]),
                        np.array([x["wrinkle_coverage"] for x in ranked]))
        checks.append(_verdict("wrinkle Spearman vs consensus rank", rho >= THRESH["wrinkle_spearman_min"],
                               f"rho={rho:.2f}  n={len(ranked)}  (min {THRESH['wrinkle_spearman_min']})"))
        sections["wrinkle_spearman"] = {"n": len(ranked), "rho": rho}
    else:
        checks.append(_verdict("wrinkle Spearman vs consensus rank", None,
                               f"needs >= 8 rows with wrinkle_rank (have {len(ranked)})"))

    # ---- acne: category vs acne_present -----------------------------------------------------
    ac = [x for x in recs if x["acne_present"] is not None and x["acne_category"] is not None and x["face_detected"]]
    if len(ac) >= 6 and len({int(x["acne_present"]) for x in ac}) == 2:
        y = np.array([int(x["acne_present"]) for x in ac])
        p = np.array([0 if x["acne_category"] == "clear" else 1 for x in ac])
        bacc = _balanced_acc(y, p)
        cm = Counter(zip(y.tolist(), p.tolist()))
        checks.append(_verdict("acne balanced accuracy", bacc >= THRESH["acne_balanced_acc_min"],
                               f"{bacc:.2f}  n={len(ac)}  clear->clear {cm[(0, 0)]}, clear->acne {cm[(0, 1)]} "
                               f"(FALSE POSITIVES), acne->clear {cm[(1, 0)]}, acne->acne {cm[(1, 1)]}"))
        sections["acne"] = {"n": len(ac), "balanced_acc": bacc,
                            "confusion": {f"{k[0]}->{k[1]}": v for k, v in cm.items()}}
    else:
        checks.append(_verdict("acne balanced accuracy", None,
                               "needs >= 6 rows with acne_present covering BOTH 0 and 1"))

    # ---- skin type vs self-report -----------------------------------------------------------
    st = [x for x in recs if x["skin_type_self"] in ("oily", "dry", "normal") and x["skin_type_pred"] and x["face_detected"]]
    if len(st) >= 6:
        acc = float(np.mean([x["skin_type_self"] == x["skin_type_pred"] for x in st]))
        checks.append(_verdict("skin type vs self-report", acc >= THRESH["skin_type_acc_min"],
                               f"{acc:.2f}  n={len(st)}  (min {THRESH['skin_type_acc_min']}; self-report is noisy - "
                               f"this is a ceiling problem as much as a model problem)"))
        sections["skin_type"] = {"n": len(st), "acc": acc}
    else:
        checks.append(_verdict("skin type vs self-report", None, "needs >= 6 rows with skin_type"))

    # ---- lighting slice (info) --------------------------------------------------------------
    lit = [x for x in aged if x["lighting"]] if aged else []
    if lit:
        byl: Dict[str, List[float]] = defaultdict(list)
        for x in lit:
            byl[x["lighting"]].append(abs(x["pred_age"] - x["true_age"]))
        sections.setdefault("age", {})["by_lighting"] = {k: {"n": len(v), "mae": float(np.mean(v))} for k, v in byl.items()}
        print("  [info   ] age MAE by lighting: " + "  ".join(f"{k}:{np.mean(v):.1f}(n{len(v)})" for k, v in byl.items()))

    # ---- verdict + write ---------------------------------------------------------------------
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_nr = sum(1 for c in checks if c["status"] == "NOT RUN")
    validated = any(c["check"].startswith("wrinkle false positives") and c["status"] != "NOT RUN" for c in checks)
    print("\n" + "=" * 78)
    print(f"{n_fail} FAIL, {len(checks) - n_fail - n_nr} PASS, {n_nr} NOT RUN   |   "
          + ("eval VALIDATED (the known-bug line ran)" if validated else
               "eval NOT VALIDATED - add under-25s before trusting any PASS"))
    print("=" * 78)
    out = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "backend": backend.name,
           "labels": a.labels, "n_scored": len(recs), "n_missing": missing,
           "thresholds": THRESH, "checks": checks, "sections": sections,
           "eval_validated_by_known_bug_line": validated, "per_image": recs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"wrote {a.out}")
    return n_fail


if __name__ == "__main__":
    sys.exit(main())
