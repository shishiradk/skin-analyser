"""
Does a model (or a beta check) work equally well across skin tones? Run on the held-out
people only, after training.

    python -m eval.per_tone_report predictions.csv --target dark_circles [--out reports/per_tone_dark_circles.json]

predictions.csv: file, true (mean grade 0-4), pred (model output on the same 0-4 scale), and
either monk (1-10) or monk_group (1-3 / 4-5 / 6-7 / 8-10). Optional: participant_id, so the
bootstrap resamples PEOPLE, not photos (three photos of one face are not three tests).

PRE-REGISTERED BAR (2026-12-19), per attribute:
  * overall MAE beats predicting the training-set mean by >= 20%
  * every Monk group with >= 50 people has MAE <= overall MAE + 0.30 grade
  * no group's 95% CI on MAE lies entirely above another group's
A model that misses the bar for one group ships for nobody until that group is fixed: more
photos from that group, better grading for it, or an honest "not available for your skin tone".
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

GROUPS = {"1-3": (1, 3), "4-5": (4, 5), "6-7": (6, 7), "8-10": (8, 10)}
GAP_BAR = 0.30
MIN_PEOPLE = 50


def _group(row) -> Optional[str]:
    g = (row.get("monk_group") or "").strip()
    if g in GROUPS:
        return g
    try:
        m = int(row.get("monk"))
    except (TypeError, ValueError):
        return None
    return next((k for k, (lo, hi) in GROUPS.items() if lo <= m <= hi), None)


def mae_ci(rows: List[Dict], n_boot: int = 2000, seed: int = 0):
    people: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        people[r["pid"]].append(abs(r["true"] - r["pred"]))
    keys = list(people)
    if not keys:
        return None, None, 0
    rng = np.random.default_rng(seed)
    point = float(np.mean([e for k in keys for e in people[k]]))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys))
        errs = [e for i in pick for e in people[keys[i]]]
        boots.append(float(np.mean(errs)))
    return point, (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), len(keys)


def report(rows: List[Dict], baseline_mean: Optional[float] = None) -> Dict:
    overall, ci, n = mae_ci(rows)
    base = baseline_mean if baseline_mean is not None else float(np.mean([r["true"] for r in rows]))
    const = float(np.mean([abs(r["true"] - base) for r in rows]))
    groups = {}
    for g in GROUPS:
        m, c, k = mae_ci([r for r in rows if r["group"] == g])
        groups[g] = {"people": k, "mae": None if m is None else round(m, 3),
                     "ci95": None if c is None else [round(c[0], 3), round(c[1], 3)]}
    big = {g: d for g, d in groups.items() if d["people"] >= MIN_PEOPLE}
    fails = []
    if overall is None or overall > 0.8 * const:
        fails.append("does not beat a constant guess by 20%")
    for g, d in big.items():
        if d["mae"] > overall + GAP_BAR:
            fails.append(f"Monk {g} error {d['mae']} is more than {GAP_BAR} above overall {round(overall, 3)}")
    for g1, d1 in big.items():
        for g2, d2 in big.items():
            if g1 != g2 and d1["ci95"][0] > d2["ci95"][1]:
                fails.append(f"Monk {g1} is clearly worse than Monk {g2}")
    small = [g for g, d in groups.items() if d["people"] < MIN_PEOPLE]
    return {"overall_mae": None if overall is None else round(overall, 3),
            "overall_ci95": None if ci is None else [round(ci[0], 3), round(ci[1], 3)],
            "people": n, "constant_guess_mae": round(const, 3), "by_monk_group": groups,
            "groups_too_small_to_judge": small,
            "verdict": "PASS" if not fails and not small else ("FAIL" if fails else "NOT ENOUGH PEOPLE IN " + ", ".join(small)),
            "reasons": fails}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--target", default="attribute")
    ap.add_argument("--train-mean", type=float, default=None,
                    help="mean grade in the TRAINING set, for the constant baseline")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = []
    with open(a.predictions, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append({"true": float(r["true"]), "pred": float(r["pred"]), "group": _group(r),
                             "pid": r.get("participant_id") or r["file"]})
            except (KeyError, ValueError):
                continue
    rep = {"target": a.target, **report(rows, a.train_mean)}
    out = a.out or f"reports/per_tone_{a.target}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
