"""
Measure photo-to-photo repeatability: how much each score moves between photos of the SAME face.

    photos/
      person_a/ 1.jpg 2.jpg 3.jpg 4.jpg 5.jpg
      person_b/ ...
    python eval/repeatability.py photos/            # writes serve/repeatability.json

WHY
Haut.AI advertises 0.97-0.98 repeatability; this project has never measured its own. It is the
cheapest trust number there is (no labels needed - just a few people taking 5 photos each, a
minute apart, moving the phone a little between shots), and it is what decides whether a
"your breakouts improved by 6 points" message is real or noise.

OUTPUT, per metric
  within_sd     pooled within-person standard deviation (the photo-to-photo wobble)
  noise_band    2 x within_sd: a change smaller than this is not distinguishable from re-taking
                the photo. serve/progress.py reads this file and labels smaller changes
                "within noise".
  icc           intraclass correlation ICC(1,1): share of the score's variance that is between
                people rather than between photos. Comparable to the vendor's "repeatability".
Only photos that pass the quality gate are used; how many were dropped is reported.

Consent: the photos are of people who agreed to it. Keep them out of the repo (.gitignore).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

METRICS = {"acne": ("acne", "score"), "wrinkle": ("wrinkle", "score"), "age": ("age", "value"),
           "under_eye_darkness": ("under_eye_darkness", "value")}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def readings(env: Dict[str, Any]) -> Dict[str, Tuple[float, Optional[str]]]:
    """{metric: (score, which reader made it)} of one scan. An early check counts only when a model graded it:
    without a `reader` its value is a colour measurement."""
    by_id = {m["id"]: m for m in env["metrics"]}
    out = {}
    for name, (mid, field) in METRICS.items():
        m = by_id.get(mid) or {}
        if isinstance(m.get(field), (int, float)) and (m.get("type") != "beta" or m.get("reader")):
            out[name] = (float(m[field]), m.get("reader"))
    return out


def stats(groups: Dict[str, List[float]]) -> Dict[str, float]:
    """Pooled within-person SD and ICC(1,1) from {person: [scores]}. Needs >=2 photos/person."""
    gs = [np.asarray(v, dtype=float) for v in groups.values() if len(v) >= 2]
    if not gs:
        return {"people": 0}
    k = len(gs)
    n_total = sum(len(g) for g in gs)
    ss_within = sum(float(((g - g.mean()) ** 2).sum()) for g in gs)
    df_within = n_total - k
    msw = ss_within / df_within if df_within > 0 else 0.0
    out = {"people": k, "photos": n_total, "within_sd": round(msw ** 0.5, 3),
           "noise_band": round(2 * msw ** 0.5, 2)}
    if k >= 2:
        grand = np.concatenate(gs).mean()
        ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in gs)
        msb = ss_between / (k - 1)
        n0 = (n_total - sum(len(g) ** 2 for g in gs) / n_total) / (k - 1)
        denom = msb + (n0 - 1) * msw
        out["icc"] = round(float((msb - msw) / denom), 3) if denom > 0 else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--out", default="serve/repeatability.json")
    a = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from PIL import Image
    from serve import schema
    from serve.analyzer import SkinAnalyzer

    an = SkinAnalyzer(checkpoint_dir=a.checkpoints)
    scores: Dict[str, Dict[str, List[float]]] = {m: {} for m in METRICS}
    readers: Dict[str, str] = {}               # which reader made the scores; the band is only for that one
    dropped = 0
    for person in sorted(p for p in Path(a.folder).iterdir() if p.is_dir()):
        for img in sorted(f for f in person.iterdir() if f.suffix.lower() in IMAGE_EXT):
            env = schema.normalise(an.analyze(np.array(Image.open(img).convert("RGB"))))
            if not env.get("face_detected") or not (env.get("image_quality") or {}).get("usable"):
                dropped += 1
                continue
            for name, (value, reader) in readings(env).items():
                scores[name].setdefault(person.name, []).append(value)
                if reader:
                    readers[name] = reader

    out = {"n_subjects": len({p for g in scores.values() for p in g}),
           "dropped_by_quality_gate": dropped, "readers": readers,
           "metrics": {m: stats(g) for m, g in scores.items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
