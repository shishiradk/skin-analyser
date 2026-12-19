"""
Do the raters agree well enough to train on their grades? Run BEFORE training anything.

    python -m eval.rater_agreement labels.csv [--out reports/rater_agreement.json] [--mean labels_mean.csv]

labels.csv is collect/'s export (file, participant_id, rater, dark_circles, puffiness,
cannot_grade). Reports, per attribute:
  * Krippendorff's alpha (interval) across all raters - handles missing grades
  * quadratic-weighted Cohen's kappa for every rater pair
  * how many photos got 2+ usable grades

PRE-REGISTERED BAR (2026-12-19): train only on an attribute whose alpha >= 0.667, the lowest
value Krippendorff (Content Analysis, 2004) accepts for tentative conclusions; >= 0.8 is the
level he calls reliable. Below 0.667: rewrite the grading guide, re-train the raters on 30
practice photos, and grade again. A model cannot be more consistent than its labels.

--mean writes one row per photo with the mean grade over raters (photos with 2+ grades only),
which eval/probe_new_concerns.py and a training notebook can read.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ATTRS = ("dark_circles", "puffiness")
BAR = 0.667


def krippendorff_interval(units: Dict[str, List[float]]) -> Optional[float]:
    """units: photo -> grades from different raters. Interval metric (squared difference)."""
    pairable = [v for v in units.values() if len(v) >= 2]
    n = sum(len(v) for v in pairable)
    if n < 2 or not pairable:
        return None
    do = 0.0
    for v in pairable:
        a = np.asarray(v, float)
        do += ((a[:, None] - a[None, :]) ** 2).sum() / (len(a) - 1)
    do /= n
    allv = np.concatenate([np.asarray(v, float) for v in pairable])
    de = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n * (n - 1))
    if de == 0:
        return None
    return 1.0 - do / de


def weighted_kappa(a: List[int], b: List[int], k: int = 5) -> Optional[float]:
    if len(a) < 5:
        return None
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return None if den == 0 else 1.0 - (W * O).sum() / den


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--out", default="reports/rater_agreement.json")
    ap.add_argument("--mean", default=None)
    a = ap.parse_args(argv)
    grades: Dict[str, Dict[str, Dict[str, int]]] = {k: defaultdict(dict) for k in ATTRS}
    skipped = 0
    with open(a.labels, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("cannot_grade"):
                skipped += 1
                continue
            for k in ATTRS:
                if r.get(k) not in (None, ""):
                    grades[k][r["file"]][r["rater"]] = int(r[k])   # a re-grade replaces the old one
    rep = {"bar_alpha": BAR, "cannot_grade_rows": skipped, "attributes": {}}
    for k in ATTRS:
        units = {f: list(d.values()) for f, d in grades[k].items()}
        alpha = krippendorff_interval(units)
        raters = sorted({r for d in grades[k].values() for r in d})
        pairs = {}
        for r1, r2 in itertools.combinations(raters, 2):
            both = [(d[r1], d[r2]) for d in grades[k].values() if r1 in d and r2 in d]
            kap = weighted_kappa([x for x, _ in both], [y for _, y in both])
            pairs[f"{r1}~{r2}"] = {"n": len(both), "kappa_quadratic": None if kap is None else round(kap, 3)}
        rep["attributes"][k] = {
            "photos_with_2plus_grades": sum(1 for v in units.values() if len(v) >= 2),
            "raters": raters, "alpha_interval": None if alpha is None else round(alpha, 3),
            "pairwise": pairs,
            "verdict": ("not enough double-graded photos" if alpha is None else
                        "OK to train" if alpha >= BAR else "DO NOT TRAIN: raters disagree"),
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    if a.mean:
        files = sorted(set(grades[ATTRS[0]]) | set(grades[ATTRS[1]]))
        with open(a.mean, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file"] + list(ATTRS) + ["n_raters"])
            for f in files:
                vals = [grades[k].get(f, {}) for k in ATTRS]
                if min(len(v) for v in vals) < 2:
                    continue
                w.writerow([f] + [round(float(np.mean(list(v.values()))), 2) for v in vals]
                           + [min(len(v) for v in vals)])
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
