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
# For the skin reader: 9 of 10 pairs of photos of one person were scored closer than this
# (docs/NEW-CONCERNS.md). They were photos from the internet, so repeat photos from the app still win.
# Redness and pores moved by about 30 points, too much to show a change, so they have no trend.
READER_BANDS: Dict[str, float] = {"acne-v2": 10.0, "under-eye-v2": 10.0}

_METRIC_FIELD = {"acne": "score", "wrinkle": "score", "age": "value", "under_eye_darkness": "value"}
_METRIC_NAME = {"acne": "Breakouts", "wrinkle": "Lines", "age": "Perceived age", "under_eye_darkness": "Dark circles"}
# Perceived age is reported as higher / lower, never better / worse: that is not ours to judge.
_LOWER_IS_BETTER = {"acne": True, "wrinkle": True, "age": None, "under_eye_darkness": True}
# Scans saved before scores carried a `reader` were all made by these.
_FIRST_READER = {"acne": "acne-v1"}


def _noise_bands():
    """Measured bands win over the placeholders when eval/repeatability.py has written them.
    Returns the bands, which reader each one was measured with, and where they come from."""
    path = os.environ.get("REPEATABILITY_PATH", str(Path(__file__).resolve().parent / "repeatability.json"))
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        bands = {k: float(v["noise_band"]) for k, v in (data.get("metrics") or {}).items()
                 if isinstance(v, dict) and isinstance(v.get("noise_band"), (int, float))}
        if bands:
            merged = {**NOISE_BANDS, **bands}
            source = f"measured by eval/repeatability.py ({data.get('n_subjects', '?')} people)"
            return merged, dict(data.get("readers") or {}), source
    except Exception:
        pass
    return dict(NOISE_BANDS), {}, NOISE_SOURCE


def _band(mid: str, reader: Optional[str], bands: Dict[str, float], measured_with: Dict[str, Any]) -> Optional[float]:
    """The band for the scores being compared. One that was measured with another reader does not count."""
    if reader != measured_with.get(mid, _FIRST_READER.get(mid)):
        return READER_BANDS.get(reader or "", NOISE_BANDS.get(mid))
    return bands.get(mid)


def clean_tags(raw: Optional[str]) -> List[str]:
    """Form field -> tags from the fixed vocabulary only; anything else is dropped."""
    if not raw:
        return []
    parts = [p.strip().lower() for p in str(raw).replace(";", ",").split(",")]
    return [t for t in DIARY_TAGS if t in parts]


def _value(scan: Dict[str, Any], mid: str) -> Optional[float]:
    m = (scan.get("metrics") or {}).get(mid) or {}
    if m.get("beta") and not m.get("reader"):          # a colour measurement, not a grade
        return None
    v = m.get(_METRIC_FIELD[mid])
    return float(v) if isinstance(v, (int, float)) else None


def _reader(scan: Dict[str, Any], mid: str) -> Optional[str]:
    return ((scan.get("metrics") or {}).get(mid) or {}).get("reader") or _FIRST_READER.get(mid)


def _same_reader_only(good: List[Dict[str, Any]], readers: Dict[int, Dict[str, Optional[str]]]) -> Dict[str, int]:
    """A new model scores the same skin differently, and that must not read as better or worse skin.
    Keep only the scores made the way the latest one was; blank the others. Returns how many went."""
    left_out: Dict[str, int] = {}
    for mid in _METRIC_FIELD:
        have = [t for t in good if t["values"][mid] is not None]
        if not have:
            continue
        now = readers[id(have[-1])][mid]
        for t in have:
            if readers[id(t)][mid] != now:
                t["values"][mid] = None
                left_out[mid] = left_out.get(mid, 0) + 1
    return left_out


def summarise(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """`history` is store.subject_history output (newest first). Returns series oldest-first."""
    bands, measured_with, noise_src = _noise_bands()
    scans = sorted(history, key=lambda s: s.get("created_at") or 0)
    timeline = []
    readers: Dict[int, Dict[str, Optional[str]]] = {}
    for s in scans:
        usable = bool(s.get("face_detected")) and s.get("quality_usable") is not False
        timeline.append({
            "scan_id": s.get("scan_id"), "created_at": s.get("created_at"),
            "usable": usable, "quality_score": s.get("quality_score"),
            "tags": s.get("tags") or [],
            "values": {mid: _value(s, mid) for mid in _METRIC_FIELD},
            "skin_type": ((s.get("metrics") or {}).get("skin_type") or {}).get("label"),
        })
        readers[id(timeline[-1])] = {mid: _reader(s, mid) for mid in _METRIC_FIELD}
    good = [t for t in timeline if t["usable"]]
    left_out = _same_reader_only(good, readers)

    metrics: Dict[str, Any] = {}
    for mid in _METRIC_FIELD:
        pts = [(t["created_at"], t["values"][mid]) for t in good if t["values"][mid] is not None]
        scored = [t for t in good if t["values"][mid] is not None]
        band = _band(mid, readers[id(scored[-1])][mid] if scored else None, bands, measured_with)
        entry: Dict[str, Any] = {"name": _METRIC_NAME[mid], "points": len(pts),
                                 "noise_band": band, "lower_is_better": _LOWER_IS_BETTER[mid]}
        if left_out.get(mid):
            entry["older_scans_not_compared"] = left_out[mid]
            entry["not_compared_because"] = "these scans were scored in another way, so the trend starts again"
        if len(pts) >= 2 and band is not None:            # without a limit nobody can say what a change means
            first, prev, last = pts[0][1], pts[-2][1], pts[-1][1]
            entry.update(first=first, previous=prev, latest=last,
                         change_since_first=_delta(last - first, band, mid),
                         change_since_previous=_delta(last - prev, band, mid))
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
