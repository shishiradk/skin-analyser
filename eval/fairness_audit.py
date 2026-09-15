"""
Demographic fairness audit of an age model, from stored per-image predictions.

A faithful port of notebooks/08-age-fairness-audit.ipynb Cell 8 (per-group MAE with bootstrap
CIs, direct age-standardisation, max-min gap with its caveats) - minus the forward passes. The
notebook had to run the model on a GPU to GET predictions; every training run since then
writes a per-image CSV, so the audit is now a join and some statistics. That makes it
re-runnable in seconds for every future checkpoint, and it means the audited numbers are
EXACTLY the ones the model produced under its serving crop, not a re-scoring.

USAGE
    python -m eval.fairness_audit \
        --predictions reports/age-v3/age_v3_per_image.csv --pred-col pred_v3 \
        --demographics reports/age-crop-audit/age_fairness_per_image.csv \
        --gate-mae 4.146 --label "v3 (serve crop)" \
        --out reports/age_fairness_audit_v3.json

INPUTS
  --predictions   CSV with a filename column (`name` or `filename`), `true_age`, and the
                  prediction column named by --pred-col.
  --demographics  CSV with `filename`, `gender_code`, `race_code` (the nb-08 output; the codes
                  are UTKFace's, parsed from the filename: gender 0=Male 1=Female,
                  race 0=White 1=Black 2=Asian 3=Indian 4=Others).
  Rows are joined on the filename with any `.chip.jpg` suffix stripped.

GATE
  The MAE recomputed from the CSV must equal --gate-mae to within --gate-tol, or the script
  exits non-zero and writes nothing. The gate is what proves these predictions are the ones
  the checkpoint's own `mae` field describes - i.e. that you are auditing the model you think.

CAVEATS PRINTED WITH EVERY RESULT (they are part of the result)
  * UTKFace 'race' is an annotator label, not skin tone and not Fitzpatrick.
  * 'Others' is a heterogeneous catch-all bucket, never merged.
  * max-min over K groups is an extremum of noisy estimates: its bootstrap interval is
    upward-biased and can never contain zero. Read the signed worst-minus-best interval for
    "is there a gap", and remember that pair was SELECTED as the extremes.
  * Groups differ in age composition; the age-standardised column is a point estimate with no
    CI, and its coverage is reported so you can see how much of the population it speaks for.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

RACE_NAMES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}
GENDER_NAMES = {0: "Male", 1: "Female"}
BOOT = 2000
MIN_N = 100       # below this, a row is "underpowered" and excluded from the gap statistic
MIN_CELL = 20     # per-decade cell size needed to contribute to the age-standardised MAE


def _strip(name: str) -> str:
    return str(name).replace(".chip.jpg", "")


def load(pred_csv: str, pred_col: str, demo_csv: str) -> pd.DataFrame:
    p = pd.read_csv(pred_csv)
    key = "name" if "name" in p.columns else "filename"
    if key not in p.columns or pred_col not in p.columns or "true_age" not in p.columns:
        raise SystemExit(f"--predictions needs columns {{name|filename, true_age, {pred_col}}}; "
                         f"has {list(p.columns)}")
    p = p.rename(columns={key: "_key"})
    p["_key"] = p["_key"].map(_strip)
    # the demographics file is the authority for the codes; drop any copy the predictions
    # file carries so a self-join (auditing the nb-08 csv against itself) cannot suffix them
    p = p.drop(columns=[c for c in ("gender_code", "race_code", "gender", "race") if c in p.columns])
    d = pd.read_csv(demo_csv)
    for c in ("filename", "gender_code", "race_code"):
        if c not in d.columns:
            raise SystemExit(f"--demographics needs column {c!r}; has {list(d.columns)}")
    d = d[["filename", "gender_code", "race_code"]].copy()
    d["_key"] = d["filename"].map(_strip)
    m = p.merge(d.drop(columns=["filename"]), on="_key", how="left")
    m = m.dropna(subset=["true_age", pred_col])
    return m


class Audit:
    def __init__(self, df: pd.DataFrame, pred_col: str, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.true = df["true_age"].to_numpy(dtype=float)
        self.pred = df[pred_col].to_numpy(dtype=float)
        self.err = self.pred - self.true
        self.abs_err = np.abs(self.err)
        self.race = df["race_code"].fillna(-1).astype(int).to_numpy()
        self.gender = df["gender_code"].fillna(-1).astype(int).to_numpy()
        self.attrs_ok = (self.race >= 0) & (self.gender >= 0)
        self.dec = np.minimum((self.true // 10).astype(int) * 10, 90)
        self.decades = sorted(set(int(x) for x in self.dec))

    # ---- statistics, ported verbatim from nb-08 Cell 8 -------------------------------------
    def boot_ci(self, e: np.ndarray):
        n = len(e)
        if n < 2:
            m = float(e.mean()) if n else float("nan")
            return m, m, m
        idx = self.rng.integers(0, n, size=(BOOT, n))
        b = e[idx].mean(axis=1)
        return float(e.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    def standardised_mae(self, mask: np.ndarray):
        acc = kept = 0.0
        for d in self.decades:
            w = float((self.dec == d).mean())
            cell = mask & (self.dec == d)
            if int(cell.sum()) >= MIN_CELL:
                acc += w * float(self.abs_err[cell].mean())
                kept += w
        return (acc / kept if kept > 0 else float("nan")), kept

    def row(self, label: str, code: int, mask: np.ndarray, standardise: bool = True):
        n = int(mask.sum())
        if n == 0:
            return None
        mae, lo, hi = self.boot_ci(self.abs_err[mask])
        t = self.true[mask]
        smae, cov = self.standardised_mae(mask) if standardise else (float("nan"), 0.0)
        return {"group": label, "code": code, "n": n, "mae": mae, "ci95_lo": lo, "ci95_hi": hi,
                "mean_signed_error": float(self.err[mask].mean()),
                "age_mean": float(t.mean()), "age_median": float(np.median(t)),
                "age_p10": float(np.percentile(t, 10)), "age_p90": float(np.percentile(t, 90)),
                "age_standardised_mae": smae, "age_standardised_weight_covered": cov,
                "underpowered": bool(n < MIN_N)}

    def gap_of(self, rows: List[Dict], attr: np.ndarray) -> Optional[Dict[str, Any]]:
        elig = [r for r in rows if not r["underpowered"]]
        if len(elig) < 2:
            return None
        per = [self.abs_err[attr == r["code"]] for r in elig]
        draws = np.empty(BOOT)
        for b in range(BOOT):
            ms = [float(g[self.rng.integers(0, len(g), len(g))].mean()) for g in per]
            draws[b] = max(ms) - min(ms)
        hi_i = int(np.argmax([r["mae"] for r in elig]))
        lo_i = int(np.argmin([r["mae"] for r in elig]))
        hi_r, lo_r = elig[hi_i], elig[lo_i]
        a, b_ = per[hi_i], per[lo_i]
        diff = np.array([float(a[self.rng.integers(0, len(a), len(a))].mean())
                         - float(b_[self.rng.integers(0, len(b_), len(b_))].mean())
                         for _ in range(BOOT)])
        lo_d, hi_d = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
        return {"worst": hi_r["group"], "worst_mae": hi_r["mae"],
                "best": lo_r["group"], "best_mae": lo_r["mae"],
                "gap": hi_r["mae"] - lo_r["mae"],
                "gap_ci95_lo": float(np.percentile(draws, 2.5)),
                "gap_ci95_hi": float(np.percentile(draws, 97.5)),
                "gap_ci_is_upward_biased": True,
                "worst_minus_best_ci95_lo": lo_d, "worst_minus_best_ci95_hi": hi_d,
                "worst_minus_best_ci_straddles_zero": bool(lo_d <= 0 <= hi_d),
                "pair_was_selected_as_extremes": bool(len(elig) > 2),
                "ci_overlap": bool(hi_r["ci95_lo"] <= lo_r["ci95_hi"]),
                "n_groups_compared": len(elig),
                "groups_compared": [r["group"] for r in elig]}

    def run(self) -> Dict[str, Any]:
        race_rows = [r for r in (self.row(RACE_NAMES[c], c, self.race == c)
                                 for c in sorted(RACE_NAMES)) if r]
        gender_rows = [r for r in (self.row(GENDER_NAMES[c], c, self.gender == c)
                                   for c in sorted(GENDER_NAMES)) if r]
        dec_rows = [r for r in (self.row(f"{d}-{d + 9}" if d < 90 else "90-100", int(d),
                                         self.dec == d, standardise=False)
                                for d in self.decades) if r]
        excluded = self.row("EXCLUDED", -1, ~self.attrs_ok)
        mae, lo, hi = self.boot_ci(self.abs_err)
        return {
            "overall": {"n": int(len(self.true)), "mae": mae, "ci95_lo": lo, "ci95_hi": hi,
                        "rmse": float(np.sqrt(np.mean(self.err ** 2))),
                        "within_5y": float(np.mean(self.abs_err <= 5)),
                        "mean_signed_error": float(self.err.mean())},
            "by_race": race_rows, "by_gender": gender_rows, "by_age_decade": dec_rows,
            "excluded_from_group_tables_row": excluded,
            "race_gap": self.gap_of(race_rows, self.race),
            "gender_gap": self.gap_of(gender_rows, self.gender),
        }


# ---- printing ---------------------------------------------------------------------------------
def table(title: str, rows: List[Dict], show_std: bool = True) -> None:
    print("\n" + "-" * 100 + f"\n{title}\n" + "-" * 100)
    hdr = f"{'group':<12}{'n':>6}{'MAE':>8}{'95% CI':>18}{'signed':>9}{'age mean':>10}{'age p10-p90':>14}"
    if show_std:
        hdr += f"{'std MAE':>10}{'cover':>8}"
    print(hdr)
    for r in rows:
        line = (f"{r['group']:<12}{r['n']:>6}{r['mae']:>8.3f}"
                f"{'[' + format(r['ci95_lo'], '.3f') + ', ' + format(r['ci95_hi'], '.3f') + ']':>18}"
                f"{r['mean_signed_error']:>+9.2f}{r['age_mean']:>10.1f}"
                f"{format(r['age_p10'], '.0f') + '-' + format(r['age_p90'], '.0f'):>14}")
        if show_std:
            s = r["age_standardised_mae"]
            line += f"{('n/a' if s != s else format(s, '.3f')):>10}{r['age_standardised_weight_covered']:>8.2f}"
        if r["underpowered"]:
            line += f"   [UNDERPOWERED n<{MIN_N}]"
        print(line)


def print_gap(name: str, g: Optional[Dict[str, Any]]) -> None:
    print("\n" + "-" * 100)
    if g is None:
        print(f"{name} GAP: not computed - fewer than two groups reached n >= {MIN_N}.")
        return
    print(f"{name} MAX-MIN MAE GAP: {g['gap']:.3f}y  (worst {g['worst']} {g['worst_mae']:.3f}y "
          f"vs best {g['best']} {g['best_mae']:.3f}y)")
    print(f"  bootstrap 95% CI on the gap statistic: [{g['gap_ci95_lo']:.3f}, {g['gap_ci95_hi']:.3f}]"
          f"  over {g['groups_compared']}")
    print("  (upward-biased: an extremum of noisy estimates never contains zero; descriptive only)")
    print(f"  {g['worst']} minus {g['best']}, signed, bootstrap 95% CI: "
          f"[{g['worst_minus_best_ci95_lo']:+.3f}, {g['worst_minus_best_ci95_hi']:+.3f}]"
          f"{'  (straddles zero)' if g['worst_minus_best_ci_straddles_zero'] else ''}")
    if g["pair_was_selected_as_extremes"]:
        print(f"  That pair was SELECTED as the extremes of {g['n_groups_compared']} groups, so it is optimistic.")
    print("  Best/worst CIs " + ("OVERLAP - no gap resolvable at this sample size."
                                 if g["ci_overlap"] else
                                 "do NOT overlap - evidence worth investigating, NOT proof of unfairness."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--pred-col", required=True)
    ap.add_argument("--demographics", required=True)
    ap.add_argument("--gate-mae", type=float, required=True,
                    help="MAE this CSV must reproduce (the checkpoint's own `mae` field)")
    ap.add_argument("--gate-tol", type=float, default=0.01)
    ap.add_argument("--label", default="", help="free text naming the model + crop audited")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = load(a.predictions, a.pred_col, a.demographics)
    audit = Audit(df, a.pred_col, a.seed)
    mae = float(audit.abs_err.mean())
    n_demo = int(audit.attrs_ok.sum())
    print(f"label       : {a.label or a.pred_col}")
    print(f"rows joined : {len(df)}  ({n_demo} with demographics, {len(df) - n_demo} without)")
    print(f"GATE        : MAE from CSV = {mae:.4f}  expected {a.gate_mae:.4f}  tol {a.gate_tol}")
    if abs(mae - a.gate_mae) > a.gate_tol:
        print("GATE FAIL - these predictions do not reproduce the checkpoint's MAE. Wrong column, "
              "wrong file, or wrong crop. Nothing written.")
        return 2
    print("GATE PASS")

    res = audit.run()
    table("MAE BY RACE (UTKFace annotator-assigned label - NOT skin tone, NOT Fitzpatrick)", res["by_race"])
    table("MAE BY GENDER (dataset codebook, not independently verified)", res["by_gender"])
    table("MAE BY TRUE AGE DECADE - usually the largest effect, and the confound behind any race gap",
          res["by_age_decade"], show_std=False)
    print_gap("RACE", res["race_gap"])
    print_gap("GENDER", res["gender_gap"])

    out = {"kind": "age_fairness_audit", "label": a.label, "predictions": a.predictions,
           "pred_col": a.pred_col, "demographics": a.demographics,
           "gate": {"expected_mae": a.gate_mae, "observed_mae": mae, "tol": a.gate_tol, "passed": True},
           "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "boot": BOOT, "min_n": MIN_N,
           "min_cell": MIN_CELL, **res,
           "codebooks": {"race": RACE_NAMES, "gender": GENDER_NAMES},
           "caveats": [
               "UTKFace 'race' is an annotator label, not skin tone and not Fitzpatrick.",
               "'Others' is a heterogeneous catch-all bucket and is never merged into another group.",
               "max-min gap CI is upward-biased and never contains zero; read worst_minus_best_ci95.",
               "The worst/best pair was selected as extremes; its interval is optimistic.",
               "age_standardised_mae is a point estimate with no CI; weight_covered says how much "
               "of the age distribution it speaks for.",
               "Label noise in UTKFace may itself differ by group."]}
    def _clean(o):
        """NaN -> null. Decade rows carry NaN for the standardised MAE on purpose (it would be
        a no-op there); JSON has no NaN, and a reader must see 'absent', not a poisoned float."""
        if isinstance(o, float):
            return None if o != o else o
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        return o

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_clean(out), indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
