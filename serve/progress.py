"""
Progress over time for one subject, built from the stored score history (never images).

TroveSkin and Skin Bliss sell progress tracking as "compare your selfies". The weakness of that
pattern is that any two photos differ - light, angle, distance - so a person sees a 6-point
"improvement" that is just a different window. This module is built around that problem:

  * ONLY TRUSTWORTHY SCANS COUNT. A scan whose photo failed the quality gate is shown on the
    timeline but excluded from trends and from first-vs-latest comparisons.
  * CHANGE IS COMPARED WITH NOISE. Every delta is labelled "within noise" unless it exceeds the
    metric's noise band. The band comes from NOISE_BANDS, which eval/repeatability.py is meant to
    fill with a MEASURED photo-to-photo spread; until it has been run, the band is a stated
    placeholder and `noise_source` says so.
  * DIARY TAGS ARE COUNTED, NOT INTERPRETED. If a person tags scans (poor sleep, stress, new
    product ...) the summary shows the mean score for tagged vs untagged scans and the counts. It
    never claims a cause: with a handful of scans that would be invention.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# A fixed vocabulary keeps the diary free of free text (and so of anything sensitive a person
# might type into a box). Order is the display order.
DIARY_TAGS: List[str] = ["poor_sleep", "stress", "new_product", "period", "travel",
                         "diet_change", "sun_exposure", "exercise"]

# Smallest change treated as real, in each metric's own units. PLACEHOLDERS until
# eval/repeatability.py is run on real repeat photos - see `noise_source`.
NOISE_BANDS: Dict[str, float] = {"acne": 8.0, "wrinkle": 10.0, "age": 3.0}
NOISE_SOURCE = "placeholder (repeatability not yet measured - run eval/repeatability.py)"

_METRIC_FIELD = {"acne": "score", "wrinkle": "score", "age": "value"}
_METRIC_NAME = {"acne": "Breakouts", "wrinkle": "Lines", "age": "Perceived age"}
# Perceived age is reported as higher / lower, never better / worse: that is not ours to judge.
_LOWER_IS_BETTER = {"acne": True, "wrinkle": True, "age": None}


def _noise_bands():
    """Measured bands win over the placeholders when eval/repeatability.py has written them."""
    path = os.environ.get("REPEATABILITY_PATH", str(Path(__file__).resolve().parent / "repeatability.json"))
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        bands = {k: float(v["noise_band"]) for k, v in (data.get("metrics") or {}).items()
                 if isinstance(v, dict) and isinstance(v.get("noise_band"), (int, float))}
        if bands:
            merged = {**NOISE_BANDS, **bands}
            return merged, f"measured by eval/repeatability.py ({data.get('n_subjects', '?')} people)"
    except Exception:
        pass
    return dict(NOISE_BANDS), NOISE_SOURCE


def clean_tags(raw: Optional[str]) -> List[str]:
    """Form field -> tags from the fixed vocabulary only; anything else is dropped."""
    if not raw:
        return []
    parts = [p.strip().lower() for p in str(raw).replace(";", ",").split(",")]
    return [t for t in DIARY_TAGS if t in parts]


def _value(scan: Dict[str, Any], mid: str) -> Optional[float]:
    m = (scan.get("metrics") or {}).get(mid) or {}
    v = m.get(_METRIC_FIELD[mid])
    return float(v) if isinstance(v, (int, float)) else None


def summarise(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """`history` is store.subject_history output (newest first). Returns series oldest-first."""
    bands, noise_src = _noise_bands()
    scans = sorted(history, key=lambda s: s.get("created_at") or 0)
    timeline = []
    for s in scans:
        usable = bool(s.get("face_detected")) and s.get("quality_usable") is not False
        timeline.append({
            "scan_id": s.get("scan_id"), "created_at": s.get("created_at"),
            "usable": usable, "quality_score": s.get("quality_score"),
            "tags": s.get("tags") or [],
            "values": {mid: _value(s, mid) for mid in _METRIC_FIELD},
            "skin_type": ((s.get("metrics") or {}).get("skin_type") or {}).get("label"),
        })
    good = [t for t in timeline if t["usable"]]

    metrics: Dict[str, Any] = {}
    for mid in _METRIC_FIELD:
        pts = [(t["created_at"], t["values"][mid]) for t in good if t["values"][mid] is not None]
        entry: Dict[str, Any] = {"name": _METRIC_NAME[mid], "points": len(pts),
                                 "noise_band": bands.get(mid), "lower_is_better": _LOWER_IS_BETTER[mid]}
        if len(pts) >= 2:
            first, prev, last = pts[0][1], pts[-2][1], pts[-1][1]
            entry.update(first=first, previous=prev, latest=last,
                         change_since_first=_delta(last - first, bands.get(mid), mid),
                         change_since_previous=_delta(last - prev, bands.get(mid), mid))
        elif pts:
            entry.update(latest=pts[-1][1])
        # diary: mean score on tagged vs untagged usable scans, counts only
        by_tag = {}
        for tag in DIARY_TAGS:
            on = [t["values"][mid] for t in good if tag in t["tags"] and t["values"][mid] is not None]
            off = [t["values"][mid] for t in good if tag not in t["tags"] and t["values"][mid] is not None]
            if on and off:
                by_tag[tag] = {"with_tag_mean": round(sum(on) / len(on), 1), "with_tag_n": len(on),
                               "without_tag_mean": round(sum(off) / len(off), 1),
                               "without_tag_n": len(off)}
        if by_tag:
            entry["diary"] = by_tag
        metrics[mid] = entry

    return {
        "scans": len(timeline), "usable_scans": len(good),
        "excluded_scans": len(timeline) - len(good),
        "metrics": metrics, "timeline": timeline,
        "noise_source": noise_src,
        "diary_tags": DIARY_TAGS,
        "diary_note": "Tagged-vs-untagged means are counts, not causes. With few scans a "
                      "difference is usually chance.",
        "basis": "Only scans whose photo passed the quality check are used for trends.",
    }


def _delta(d: float, band: Optional[float], mid: str) -> Dict[str, Any]:
    d = round(float(d), 1)
    judged = _LOWER_IS_BETTER[mid]
    if band is None or abs(d) < band:
        verdict = "within_noise"
    elif judged is None:
        verdict = "lower" if d < 0 else "higher"
    elif (d < 0) == judged:
        verdict = "better"
    else:
        verdict = "worse"
    return {"delta": d, "verdict": verdict}
