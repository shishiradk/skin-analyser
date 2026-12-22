"""
Fit a temperature for a classifier and (optionally) stamp it into its checkpoint.

    # 1. dump held-out logits + labels (on Kaggle, in the model's own notebook):
    #      np.savez("skin_type_val_logits.npz", logits=val_logits, labels=val_labels)
    # 2. fit, report, stamp:
    python eval/calibrate.py skin_type_val_logits.npz
    python eval/calibrate.py skin_type_val_logits.npz --stamp checkpoints/classifier_dinov2_final.pt

WHY
The skin-type and acne heads report softmax probabilities that were never calibrated, so
"confidence 0.62" and the 0.5 `low_confidence` line have no stated meaning. Temperature scaling
(Guo et al., 2017) divides the logits by one constant T fitted to minimise negative
log-likelihood on held-out data. It cannot change any prediction (argmax is unchanged), only how
sure the model claims to be, which makes it the safe fix.

USE A SPLIT THE MODEL NEVER TRAINED ON. Fitting T on training images teaches it the model's
over-confidence on data it memorised, which is not the over-confidence it shows on selfies.
The notebooks' splits must be reproducible first (sorted os.listdir - see the review).

The checkpoint gains `temperature`, `temperature_basis` and the before/after ECE, which
serve/analyzer.py reads and reports in every result's `calibration` field.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, t: float) -> float:
    p = _softmax(logits / t)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0))))


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(float((pred[m] == labels[m]).mean()) - float(conf[m].mean()))
    return float(total)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Minimise NLL over log T with a golden-section search (NLL is unimodal in T for
    temperature scaling). No torch, no optimiser state - reproducible to the digit."""
    lo, hi = math.log(0.05), math.log(20.0)
    g = (math.sqrt(5) - 1) / 2
    a, b = lo + (1 - g) * (hi - lo), lo + g * (hi - lo)
    fa, fb = nll(logits, labels, math.exp(a)), nll(logits, labels, math.exp(b))
    for _ in range(80):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = lo + (1 - g) * (hi - lo)
            fa = nll(logits, labels, math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = nll(logits, labels, math.exp(b))
    return float(math.exp((lo + hi) / 2))


def report(logits: np.ndarray, labels: np.ndarray, t: float) -> Dict[str, float]:
    p0, p1 = _softmax(logits), _softmax(logits / t)
    return {
        "n": int(len(labels)), "temperature": round(t, 4),
        "accuracy": round(float((p0.argmax(1) == labels).mean()), 4),
        "nll_before": round(nll(logits, labels, 1.0), 4), "nll_after": round(nll(logits, labels, t), 4),
        "ece_before": round(ece(p0, labels), 4), "ece_after": round(ece(p1, labels), 4),
        "mean_conf_before": round(float(p0.max(1).mean()), 4),
        "mean_conf_after": round(float(p1.max(1).mean()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help=".npz with arrays `logits` (N x C) and `labels` (N,)")
    ap.add_argument("--stamp", help="checkpoint to write `temperature` into")
    ap.add_argument("--split", default="held-out validation split",
                    help="words describing the data T was fitted on (stored in the checkpoint)")
    ap.add_argument("--no-backup", action="store_true")
    a = ap.parse_args()

    d = np.load(a.npz)
    logits, labels = np.asarray(d["logits"], dtype=np.float64), np.asarray(d["labels"]).astype(int)
    if logits.ndim != 2 or len(labels) != len(logits):
        print("need logits N x C and labels N"); return 2
    t = fit_temperature(logits, labels)
    r = report(logits, labels, t)
    print(json.dumps(r, indent=2))
    if not a.stamp:
        return 0

    import torch
    p = Path(a.stamp)
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not any(k in ck for k in ("model_state", "model_state_dict", "state_dict")):
        print("checkpoint has no metadata wrapper; wrap it as {'model_state': sd, ...} first"); return 2
    if not a.no_backup:
        shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))
    ck["temperature"] = r["temperature"]
    ck["temperature_basis"] = (f"temperature scaling fitted on {r['n']} images of the {a.split}; "
                               f"ECE {r['ece_before']} -> {r['ece_after']}")
    ck["calibration_report"] = r
    torch.save(ck, str(p))
    print(f"stamped temperature={r['temperature']} into {p.name}. "
          "Re-run serve/shrink_checkpoints_fp16.py before deploying.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
