"""
Build `age_volo_v2_member_final.pt`: the v2 (MiVOLO-init VOLO) age weights as the THIRD member of
the served age ensemble, with the trio's measured numbers stamped inside it.

WHY
---
v3 and v3b read 18-24-year-olds ~+2.4 y too old (regression toward UTKFace's spike at 26). Post-hoc
calibration cannot fix it (the pair is already unbiased *given its prediction*; 5-fold CV gain
0.001 y) and an age-balanced retrain (nb-04-v4) left the 18-24 bias unchanged (+2.18). v2 served on
the `serve` crop is the opposite: worst overall (4.97) but best on young adults (+0.77). The equal
mean of v3 + v3b + v2 trades 0.11 y of overall MAE for the audience this app actually has:

    ages 15-34   3.122 -> 3.008   paired gain +0.114 y, 95% CI [+0.063, +0.170]
    ages 18-24   3.301 -> 3.021   paired gain +0.279 y, 95% CI [+0.204, +0.358]
    all ages     4.071 -> 4.179   (-0.108 y, CI [-0.152, -0.061])  <- the cost, stated

Equal weights, not fitted ones: weights fitted on 15-34 (5-fold CV) scored 3.018 - no better - and
an equal mean has nothing to overfit. The choice of audience was made after seeing these numbers.

Every number below is recomputed from the per-image validation CSVs (3,402 held-out UTKFace faces,
each member under its own serving crop), so this script IS the measurement.

USAGE (from the project root):
    python serve/stamp_age_trio.py                      # writes checkpoints/ and checkpoints_fp16/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
PRIMARY, ALT = "age_volo_v3_final.pt", "age_volo_v3_sq1.0_final.pt"
SRC, OUT = "age_volo_mivolo_final.pt", "age_volo_v2_member_final.pt"
AUDIENCE = (15, 35)


def _boot_ci(d: np.ndarray, seed: int = 0, n: int = 2000):
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def measure() -> dict:
    a = pd.read_csv(ROOT / "reports/age-v3/age_v3_per_image.csv")
    b = pd.read_csv(ROOT / "reports/age-v3b/age_v3b_per_image.csv")[["name", "pred_v3"]]
    d = a.merge(b.rename(columns={"pred_v3": "v3b"}), on="name")
    assert len(d) == 3402, len(d)
    t = d.true_age.to_numpy()
    pair = (d.pred_v3 + d.v3b).to_numpy() / 2
    trio = (d.pred_v3 + d.v3b + d.pred_v2_serving_crop).to_numpy() / 3
    # gate: the pair must reproduce the MAE stamped in the v3b checkpoint, or these are not
    # the predictions we think they are
    assert abs(np.abs(pair - t).mean() - 4.0713) < 1e-3, np.abs(pair - t).mean()
    e = trio - t
    dec = (np.clip(t, 0, 99) // 10 * 10).astype(int)
    aud = (t >= AUDIENCE[0]) & (t < AUDIENCE[1])
    gain = np.abs(pair - t) - np.abs(e)
    return {
        "ensemble_with": [PRIMARY, ALT],
        "ensemble_method": "mean of the three expected ages",
        "ensemble_mae": round(float(np.abs(e).mean()), 4),
        "ensemble_mae_by_decade": {int(k): round(float(np.abs(e)[dec == k].mean()), 3) for k in sorted(set(dec))},
        "ensemble_signed_by_decade": {int(k): round(float(e[dec == k].mean()), 3) for k in sorted(set(dec))},
        "ensemble_gain_vs_v3": round(float(gain[aud].mean()), 4),        # vs the PAIR, on 15-34
        "ensemble_gain_ci95": _boot_ci(gain[aud]),
        "ensemble_gain_overall": round(float(gain.mean()), 4),
        "ensemble_measured_on": (f"3,402 held-out UTKFace faces, each model under its own crop "
                                 f"(v3 serve, v3b sq1.0, v2 serve); gain is vs the v3+v3b pair on "
                                 f"ages {AUDIENCE[0]}-{AUDIENCE[1] - 1} (n={int(aud.sum())}), the app's "
                                 f"audience; overall MAE is {gain.mean():+.3f} y vs the pair"),
        "crop_regime": "serve",
    }


def main() -> None:
    meta = measure()
    print({k: v for k, v in meta.items() if "decade" not in k})
    for folder, half in (("checkpoints", False), ("checkpoints_fp16", True)):
        src = ROOT / folder / SRC
        if not src.exists():
            print(f"skip {folder}/: no {SRC}"); continue
        ck = torch.load(str(src), map_location="cpu", weights_only=False)
        sd = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
        if half:
            sd = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
        out = {"epoch": ck.get("epoch"), "model_state": sd, "mae": 4.967,   # v2 alone on the serve crop
               "init": f"weights of {SRC} (v2), unchanged", **meta}
        torch.save(out, str(ROOT / folder / OUT))
        print(f"wrote {folder}/{OUT}")


if __name__ == "__main__":
    sys.exit(main())
