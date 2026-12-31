"""
v2 result schema — normalises the five models into one uniform metric shape.

WHY THIS EXISTS
The v1 /analyze response returns each model in whatever shape its head happened to produce:
raw softmax dicts for the classifiers, a coverage percentage for wrinkle, years for age. That is
fine for debugging and useless for a client, which then has to special-case five payloads.

The market pattern (Haut.AI's Face Skin Analysis 3.0 documents it explicitly) is that EVERY skin
parameter comes back in the same envelope — a 1-100 score, a coarse grade, a category tag, and a
mask where one exists. Clients render one component for all metrics.

We follow that, with two deliberate differences:

  1. TYPED METRICS. Not every signal is a severity. Forcing "skin type" onto a 1-100 severity
     axis would be meaningless. So each metric declares a `type`:
        severity       - has a 0-100 score and a graded band (acne, wrinkle)
        classification - a label + calibrated-ish probabilities (skin type)
        scalar         - a physical quantity with a unit and an uncertainty (age)
        region         - area shares of a segmentation (t-zone)
  2. PROVENANCE ON EVERY METRIC. Each one carries `label_provenance` and `basis` saying what its
     training labels actually were and what the number is measured against. Vendors do not
     publish this. This project has already shipped two models whose scores measured agreement
     with an invented labeller rather than reality, so the schema now makes that impossible to
     hide: a metric whose labels were synthesised says so in its own payload.

Nothing here re-runs a model. It is a pure transform over the v1 analyzer output, so it cannot
change a prediction — only how it is expressed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "2.0"

# Model provenance, stated once and attached to every response. These strings are the honest
# summary of what each model's labels are, taken from this repo's own docs/ audits.
MODEL_CARD: Dict[str, Dict[str, str]] = {
    "acne": {
        "name": "Breakouts",
        "architecture": "DINOv2 ViT-B/14 + MLP head, 4 ordinal grades",
        "validation": "83.45% exact, 100% within-1 grade on the training-style frame; 84.83% exact "
                      "on the face crop actually served (the crop does not hurt this model - "
                      "notebooks/10-serving-crop-audit-all.ipynb).",
        "label_provenance": "REAL human labels (ACNE04, 1,457 images)",
        "limits": "Small dataset, at its ceiling; 'severe' recall is the weak class (0.65). The "
                  "training scale has NO 'clear' grade - every ACNE04 face has some acne - so "
                  "grade 0 'mild' is the floor and is what clear skin receives. On 145 "
                  "photos from another source it caught strong acne but missed most mild "
                  "acne (docs/01-acne-severity.md), so its lowest band reads 'clear to "
                  "mild'. Show `display`, not `grade_label`.",
    },
    "skin_type": {
        "name": "Skin type",
        "architecture": "DINOv2 ViT-B/14 + MLP head, 3 classes; fed the frame its checkpoint records (crop_regime)",
        "validation": "FAILED on unseen photos: 36.5% accuracy on 584 photos the model had never seen "
                      "(95% CI 32.4-40.2%), measured 2026-12-30. Always answering the most common "
                      "class gives 40.2%. The 90.95% published earlier is withdrawn: about 86% of its "
                      "validation images had a copy of the same photo in the training set.",
        "label_provenance": "REAL human labels (oily / dry / normal)",
        "limits": "Not fit for use, so the API leaves it out by default (SKIN_TYPE_ENABLED=0) and the "
                  "routine uses the person's own answers instead (GET /v2/skin-questions). Three "
                  "coarse classes; no 'combination' class exists in the training data.",
    },
    "wrinkle": {
        "name": "Lines",
        "architecture": "U-Net++ EfficientNet-B4 binary segmentation @1024px",
        "validation": "Dice 0.632 on the training-style frame; 0.620 on the face crop actually "
                      "served (paired gap +0.012, CI [+0.007, +0.016] - under the 0.02 bar set "
                      "before measuring, so the crop was kept). Severity 60.0% exact / 95.5% "
                      "within-1 on the frame, 55.5% / 91.0% on the served crop.",
        "label_provenance": "REAL human-annotated masks (1,000 FFHQ-Wrinkle)",
        "limits": "Severity bands are quartiles of the FFHQ training distribution, so 'severe' "
                  "means 'top quartile of that dataset' - it is NOT a clinical grade. The model "
                  "needs its full 1024 px input: at 512 px Dice falls to 0.434 (-0.186, CI "
                  "[-0.20, -0.17]), so there is no fast mode - a crowd waits for the real one.",
    },
    "age": {
        "name": "Perceived age",
        "architecture": "Two VOLO-d1 ordinal 101-bin heads (v3 trained on the `serve` crop, v3b on "
                        "`sq1.0`; both init from v2), served as the mean of their expected ages. "
                        "Falls back to v3 alone if the second checkpoint is absent.",
        "validation": "Ensemble: MAE 4.07 years UNDER SERVING CONDITIONS on 3,402 YuNet-cropped "
                      "held-out faces (v3 alone 4.15, v3b alone 4.19; the pair beats v3 by 0.075 y, "
                      "paired 95% CI [+0.03, +0.12] - chosen after seeing both, so treat the gain as "
                      "slightly optimistic). v2 scored 4.23 on tight aligned crops but 4.97 on the "
                      "crops it was actually served; that gap is what v3 fixed.",
        "label_provenance": "REAL human labels: UTKFace (23,708) + APPA-REAL (7,591, "
                            "document-verified real ages). Validated on 3,402 held-out UTKFace "
                            "faces never trained on.",
        "limits": "Error is NOT uniform. MAE rises from ~2.8y in the 20s to ~6y past 40 and "
                  "8.7y at 90+, and the model regresses to the mean - it reads young faces older "
                  "(+1.3y under 30) and old faces younger (-4y at 70, -8y at 90). The per-"
                  "prediction `uncertainty` field carries the band for the predicted decade. "
                  "Train/serve crop geometry now matches (the checkpoint records it: "
                  "notebooks/09-age-serving-crop-audit.ipynb measured the mismatch at +0.67y). A "
                  "measured demographic gap persists in v3; see `fairness`.",
        "fairness": "Audited on v3 itself, under its serving crop (eval/fairness_audit.py on the "
                    "3,402 held-out faces; reports/age_fairness_audit_v3.json). Max-min MAE gap "
                    "across UTKFace's annotator-assigned race groups: 1.53y (Black 4.77y worst, "
                    "Others 3.24y best; Asian 3.42y, Indian 4.14y, White 4.25y; bootstrap 95% CI on "
                    "the gap [1.07, 2.14]; best/worst CIs do not overlap). v3 improved every group "
                    "EXCEPT Black faces, whose MAE was flat vs v2 (4.72y -> 4.77y) and whose mean "
                    "signed error doubled (-0.72y -> -1.54y: v3 reads Black faces ~1.5y too young). "
                    "Age-standardising leaves Black at 4.73y, so age composition does not explain "
                    "it. Gender gap narrowed 0.47y -> 0.30y (Male 4.29y, Female 3.99y) and its "
                    "signed CI [-0.01, +0.60] now straddles zero - not resolvable at this n. A "
                    "plausible, UNTESTED mechanism for the Black-group result: the 7,591 APPA-REAL "
                    "faces added in v3 shift the training prior toward that dataset's demographics. "
                    "Evidence worth investigating, NOT proof of unfairness: UTKFace 'race' is an "
                    "annotator label rather than skin tone, group sizes differ, and label noise may "
                    "itself differ by group. v2 for history: gap 1.51y (Black 4.72 / Asian 3.21), "
                    "gender 0.47y.",
    },
    "t_zone": {
        "name": "T-zone / facial regions",
        "architecture": "U-Net++ EfficientNet-B4, 3-class region segmentation @512px",
        "validation": "mIoU 0.932 against its own generated masks",
        "label_provenance": "SYNTHETIC - labels generated by a geometric rule (top 35% of the "
                            "skin bounding box + nose = t-zone). No sebum or oil was measured.",
        "limits": "This segments ANATOMY. It is a proxy for where oil tends to accumulate and is "
                  "NOT a measurement of oiliness or of skin type.",
    },
}


# Rule-based measurements (serve/concerns.py): no trained weights and no labels behind them.
# `validation` says only what HAS been checked; reports/new_concerns_synthetic.json holds it.
RULE_CARD: Dict[str, Dict[str, str]] = {
    "skin_tone": {
        "name": "Skin tone",
        "architecture": "No model. Individual Typology Angle (ITA) from the median CIELAB colour of "
                        "cheek and chin skin, found with the face landmarks",
        "validation": "Colour maths matches textbook CIELAB values. On synthetic faces ITA is "
                      "recovered within ~1.5 deg. Lighting moves it a lot: a 0.7x exposure moved ITA "
                      "by 10-23 deg and a warm/cool white-balance shift by 3-11 deg "
                      "(eval/validate_concerns_synthetic.py). Not compared with measured skin colour.",
        "label_provenance": "NONE - standard colorimetry, no labels",
        "limits": "Describes the colour of skin in this photo, not a Fitzpatrick type. Compare "
                  "only scans taken in the same daylight. `reliability` turns 'low' when the light is "
                  "tinted, too dark/bright, uneven, or the face regions disagree.",
    },
    "under_eye_darkness": {
        "name": "Under-eye darkness (beta)",
        "architecture": "No model. Lightness (L*) of the skin just under each eye minus the cheek "
                        "below it; abstains on uneven light or a turned head",
        "validation": "Recovers an injected under-eye darkening with slope 0.98 (R^2 ~1.0) on "
                      "synthetic faces and on the one real test photo, and holds within 0.3 L* under "
                      "exposure / white-balance changes. "
                      "NOT checked against human dark-circle grades; ROADMAP 2.1 found an absolute "
                      "version of this measure explained ~6% of one annotator's grades.",
        "label_provenance": "NONE - relative colour measurement",
        "limits": "Shadow and pigment look the same to it. It does not measure puffiness.",
    },
    "dark_spots": {
        "name": "Spots (beta)",
        "architecture": "No model. Compact 1.5-12 mm patches darker than the surrounding skin",
        "validation": "On synthetic faces finds 87-93% of injected spots at 6 L* contrast and "
                      "93-100% at 10+, with no false detections. On the one real test photo it found "
                      "40% at 6 L*, 67% at 10 and 100% at 16, with 0-2 false detections. NOT checked "
                      "against human grades.",
        "label_provenance": "NONE - rule-based detection",
        "limits": "Moles and freckles count. Creases, stubble and makeup confuse it.",
    },
    "redness": {
        "name": "Redness (beta)",
        "architecture": "No model. Share of skin whose a* (red-green) is more than 4.6 above the "
                        "face's own average",
        "validation": "On synthetic faces an injected a*+10 patch covering 17.5% of the measured "
                      "skin reads as 17.8%, unchanged by a warm white-balance shift; on the real "
                      "test photo 23% against a true 26%. a*+3 is below its threshold. NOT checked "
                      "against human grades; ROADMAP 2.3 found an ABSOLUTE a* index worse than a "
                      "constant, which is why this one is relative.",
        "label_provenance": "NONE - relative colour measurement",
        "limits": "Evenly red skin reads as even. Under-reports on darker skin, where redness "
                  "has less colour contrast.",
    },
    "pores": {
        "name": "Pores (beta)",
        "architecture": "No model. Count of small dark pits on the nose and cheeks per cm^2; "
                        "needs >= 260 px between the eyes",
        "validation": "Count rises linearly with injected pit density (slope ~0.75, R^2 > 0.99) "
                      "but reads 4-8 /cm^2 on pore-free synthetic skin (noise + JPEG). NOT checked "
                      "against human grades.",
        "label_provenance": "NONE - rule-based detection",
        "limits": "Measures the camera as much as the skin. Same phone, distance and light only.",
    },
}


# The skin reader (serve/skin_reader.py) stands in for the acne model and for three of the colour rules
# (not for dark spots) when SKIN_READER=1. Its cards then replace theirs. "Agreement" below is Spearman's
# rank correlation: 1 = puts people in the same order as the grader, 0 = no better than chance.
READER_BASIS = ("grade from 0 to 5 given by a model taught by AI graders, drawn as 0-100; "
                "not a clinical grade")
READER_BUILD = ("NVIDIA C-RADIOv3-B vision encoder with its last blocks and a small attention head taught "
                "here, 448 px levelled face crop")
_READER_LABELS = ("AI graders, on computer-made faces (no person graded them, and no real person is in them). "
                  "Tested on 196 photos graded 0-5 by one unnamed person")
READER_CARD: Dict[str, Dict[str, str]] = {
    "acne": {
        "name": "Breakouts",
        "architecture": READER_BUILD,
        "validation": "Agreement 0.58 (95% range 0.46-0.68) with one person's grades of 196 photos it "
                      "never saw; the acne model it stands in for has 0.17 on the same photos. It calls "
                      "1 of 101 people without breakouts mild or more (that model 7) and finds 22 of 57 "
                      "people with grade 2 or more (that model 16). On 1,124 ACNE04 faces graded by "
                      "dermatologists: 0.75. On 141 other people graded by two AI graders, not by a "
                      "person: 0.62.",
        "label_provenance": _READER_LABELS,
        "limits": "One or two small pimples are often missed. Not yet tested on photos taken with "
                  "this app. Few people with dark skin were in the test.",
    },
    "redness": {
        "name": "Redness (beta)",
        "architecture": READER_BUILD,
        "validation": "Agreement 0.75 (95% range 0.67-0.81) with one person's grades of 196 photos it "
                      "never saw; the colour rule has 0.26. On 141 other people graded by two AI graders, "
                      "not by a person: 0.92.",
        "label_provenance": _READER_LABELS,
        "limits": "Blusher and warm light look like redness. Not yet tested on photos taken with this app.",
    },
    "under_eye_darkness": {
        "name": "Under-eye darkness (beta)",
        "architecture": READER_BUILD,
        "validation": "Agreement 0.42 (95% range 0.31-0.53) with one person's grades of 196 photos it "
                      "never saw. On the 85 where the colour rule gives a value: 0.43 against 0.33, a gain "
                      "that is not proven by those photos alone. On 141 other people graded by two AI "
                      "graders, not by a person: 0.86, the rule 0.27. The person graded about 1.0 of a "
                      "step higher than this model on average.",
        "label_provenance": _READER_LABELS,
        "limits": "Shadow and pigment look the same to it, and concealer hides both. It does not measure "
                  "puffiness. Not yet tested on photos taken with this app.",
    },
    "pores": {
        "name": "Pores (beta)",
        "architecture": READER_BUILD,
        "validation": "Agreement 0.58 (95% range 0.46-0.68) with one person's grades of 196 photos it "
                      "never saw; the pore count gave no value on them. On 141 other people graded by two AI "
                      "graders, not by a person: 0.82. The person graded about 1.0 of a step higher than "
                      "this model on average.",
        "label_provenance": _READER_LABELS,
        "limits": "Small or soft photos, make-up and beauty filters hide pores. Not yet tested on photos "
                  "taken with this app.",
    },
}

# Per-decade MAE measured on the held-out split by notebooks/08-age-fairness-audit.ipynb.
# Reporting the global 4.23y for every face overstates precision for a 25-year-old and
# understates it badly for a 70-year-old, so uncertainty is conditioned on the prediction.
# Keys are the decade floor of the TRUE age; see _age_uncertainty for why that matters.
AGE_MAE_BY_DECADE: Dict[int, float] = {
    0: 1.82, 10: 3.42, 20: 3.14, 30: 4.58, 40: 6.12,
    50: 6.21, 60: 6.31, 70: 6.20, 80: 6.02, 90: 8.60,
}
AGE_DECADE_UNDERPOWERED = {80, 90}   # n=70 and n=32 in the audit - wide CIs


def _age_uncertainty(predicted_years: float,
                     by_decade: Optional[Dict[int, float]] = None,
                     global_mae: float = 4.23) -> Dict[str, Any]:
    """Uncertainty for THIS prediction, not the dataset average.

    `by_decade` is the per-decade MAE the loaded checkpoint carries (measured under the crop it
    is actually served); the module constant is the v2 audit and only the fallback.

    Honest caveat baked into the basis string: MAE is measured per TRUE-age decade, but at
    inference we only have the PREDICTED age to index with. Because the model regresses to
    the mean, a face predicted at 45 may truly be 60 - so at the extremes this lookup is an
    approximation that, if anything, understates the error. It is still much closer than
    quoting one number for everyone.
    """
    table = by_decade or AGE_MAE_BY_DECADE
    d = int(max(0, min(90, int(predicted_years) // 10 * 10)))
    mae = table.get(d, global_mae)
    return {
        "uncertainty": round(mae),
        "uncertainty_basis": (
            f"validation MAE for the {d}-{d + 9} age band ({mae:.2f}y), not the global "
            f"{global_mae:.2f}y. Indexed by the PREDICTED decade, so it is approximate at the "
            "extremes where the model regresses to the mean."
            + (" This band was underpowered in the audit (n<100) - treat it as indicative."
               if d in AGE_DECADE_UNDERPOWERED else "")
        ),
    }


ACNE_READER = "acne-v1"      # the ACNE04 classifier; the skin reader sends its own name


def _band(score: float, labels: List[str]) -> str:
    """Map a 0-100 score onto evenly spaced category tags."""
    if not labels:
        return ""
    n = len(labels)
    idx = int(min(n - 1, max(0, score / 100.0 * n)))
    return labels[idx]


def _metric(mid: str, mtype: str, **kw) -> Dict[str, Any]:
    card = MODEL_CARD.get(mid, {})
    out: Dict[str, Any] = {
        "id": mid,
        "name": card.get("name", mid),
        "type": mtype,
        "label_provenance": card.get("label_provenance", "unknown"),
    }
    out.update(kw)
    return out


def _wrinkle_percentile(coverage_frac: float, thresholds: List[float]) -> float:
    """Coverage -> 0-100 as a PERCENTILE of the training distribution.

    The severity bands come from the quartiles (Q25/Q50/Q75) of wrinkle-pixel coverage across
    the FFHQ-Wrinkle training set. Piecewise-linear interpolation between them therefore yields
    a number with an exact, statable meaning: "this face sits at the Nth percentile of the
    dataset this model was trained on". That is honest in a way an arbitrary rescale would not
    be - and it is why the metric's `basis` says so out loud rather than implying a clinical 0-100.
    """
    try:
        q25, q50, q75 = (float(t) for t in thresholds[:3])
    except Exception:
        return 0.0
    c = max(0.0, float(coverage_frac))
    if q25 <= 0 or q50 <= q25 or q75 <= q50:
        return 0.0
    if c <= q25:
        return 25.0 * (c / q25)
    if c <= q50:
        return 25.0 + 25.0 * (c - q25) / (q50 - q25)
    if c <= q75:
        return 50.0 + 25.0 * (c - q50) / (q75 - q50)
    # Above Q75 the distribution has no upper anchor, so saturate rather than extrapolate.
    return min(100.0, 75.0 + 25.0 * (c - q75) / q75)


def normalise(raw: Dict[str, Any], skin_answers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """v1 analyzer output -> v2 envelope. Pure transform; never re-runs a model. `skin_answers` are
    the person's own (serve/skin_quiz.py); they shape the routine, never a metric."""
    metrics: List[Dict[str, Any]] = []

    # -- acne: severity ------------------------------------------------------
    a = raw.get("acne")
    if isinstance(a, dict) and a.get("reader"):       # the skin reader gives the score itself
        score = round(float(a.get("score") or 0.0), 1)
        metrics.append(_metric(
            "acne", "severity",
            label_provenance=READER_CARD["acne"]["label_provenance"],
            score=score,
            reader=a["reader"],
            grade=a.get("grade"),
            grade_max=3,
            grade_label=a.get("label"),
            category=_band(score, ["clear", "mild", "moderate", "marked"]),
            display=a.get("display"),
            confidence=None,
            low_confidence=False,
            basis=READER_BASIS,
            scale_note="Show `display`. Its lowest band is 'clear to mild': one or two small pimples "
                       "are easy to miss in a photo, so a low score does not promise clear skin.",
        ))
    elif isinstance(a, dict):
        probs = a.get("probabilities") or {}
        order = ["mild", "moderate", "severe", "very_severe"]
        # expected grade over the ordinal scale -> a continuous score, rather than quantising
        # to the argmax and throwing away the distribution the model actually produced
        exp = sum(float(probs.get(k, 0.0)) * i for i, k in enumerate(order))
        score = round(exp / (len(order) - 1) * 100.0, 1)
        metrics.append(_metric(
            "acne", "severity",
            score=score,
            # names the way this score was made; it changes only when the scoring changes. Scores
            # with different readers must not be compared (serve/progress.py).
            reader=ACNE_READER,
            grade=a.get("grade"),
            grade_max=len(order) - 1,
            grade_label=a.get("label"),
            category=_band(score, ["clear", "mild", "moderate", "marked"]),
            confidence=a.get("confidence"),
            low_confidence=a.get("low_confidence", False),
            **({"margin": a["margin"]} if "margin" in a else {}),
            **({"calibration": a["calibration"]} if isinstance(a.get("calibration"), dict) else {}),
            probabilities=probs,
            basis="expected ordinal grade over the 4-grade Hayashi-style scale, rescaled to 0-100",
            # The raw scale starts at "mild": ACNE04 contains only faces WITH acne, so the model
            # cannot say "clear" - a clear face gets grade 0 with a strong probability on "mild".
            # `category` is derived from the expected-grade score and is the code clients switch on.
            # `display` is the field to show a person: the model misses most mild acne on ordinary
            # photos, so a low score must not promise clear skin. `grade_label` is the training word.
            display=_band(score, ["clear to mild", "mild", "moderate", "marked"]),
            scale_note="grade_label comes from a 4-grade scale whose lowest grade is 'mild' (the "
                       "training set has no acne-free faces). Show `display`. Its lowest band is "
                       "'clear to mild' because the model often misses mild acne.",
        ))

    # -- skin type: classification ------------------------------------------
    s = raw.get("skin_type")
    if isinstance(s, dict):
        metrics.append(_metric(
            "skin_type", "classification",
            label=s.get("label"),
            confidence=s.get("confidence"),
            low_confidence=s.get("low_confidence", False),
            **({"margin": s["margin"]} if "margin" in s else {}),
            **({"calibration": s["calibration"]} if isinstance(s.get("calibration"), dict) else {}),
            probabilities=s.get("probabilities") or {},
            basis="3-class classifier; no better than guessing on unseen photos (see models.skin_type)",
        ))

    # -- wrinkle: severity ---------------------------------------------------
    w = raw.get("wrinkle")
    if isinstance(w, dict):
        cov_pct = float(w.get("coverage_percent") or 0.0)
        thr = w.get("_thresholds") or [0.0032, 0.0054, 0.0082]
        score = round(_wrinkle_percentile(cov_pct / 100.0, thr), 1)
        metrics.append(_metric(
            "wrinkle", "severity",
            score=score,
            grade=w.get("severity_class"),
            grade_max=3,
            grade_label=w.get("label"),
            category=_band(score, ["smooth", "fine lines", "moderate", "pronounced"]),
            confidence=w.get("confidence"),
            low_confidence=w.get("low_confidence", False),
            coverage_percent=cov_pct,
            confidence_basis=w.get("confidence_basis"),
            **({"band_margin": w["band_margin"]} if isinstance(w.get("band_margin"), dict) else {}),
            basis="percentile of wrinkle-pixel coverage within the FFHQ-Wrinkle training "
                  "distribution - NOT a clinical severity scale",
        ))

    # -- age: scalar ---------------------------------------------------------
    g = raw.get("age")
    if isinstance(g, dict):
        yrs = g.get("predicted_age")
        mae = g.get("mae_years")
        val = round(float(yrs)) if isinstance(yrs, (int, float)) else None
        # the analyzer forwards the checkpoint's own per-decade table when it has one
        mbd_raw = g.get("mae_by_decade")
        mbd = ({int(k): float(v) for k, v in mbd_raw.items()}
               if isinstance(mbd_raw, dict) and mbd_raw else None)
        gmae = float(mae) if isinstance(mae, (int, float)) else 4.23
        unc = (_age_uncertainty(float(yrs), mbd, gmae) if isinstance(yrs, (int, float))
               else {"uncertainty": round(gmae),
                     "uncertainty_basis": "global validation MAE of the deployed checkpoint"})
        metrics.append(_metric(
            "age", "scalar",
            value=val,
            unit="years",
            **unc,
            global_mae_years=mae,
            crop_regime=g.get("crop_regime"),
            # when several age members are loaded the analyzer reports every estimate and the set's
            # measured gain; forwarded verbatim so the average never hides its inputs
            **({"ensemble": g["ensemble"]} if isinstance(g.get("ensemble"), dict) else {}),
            basis=(f"mean of {len(g['ensemble'].get('members') or {}) or 'several'} models' expected "
                   f"values over 101 age bins" if isinstance(g.get("ensemble"), dict)
                   else "expected value over 101 age bins") + "; rounded - a decimal would imply "
                  "precision this model does not have",
        ))

    # -- t-zone: region ------------------------------------------------------
    o = raw.get("oily_regions")
    if isinstance(o, dict):
        metrics.append(_metric(
            "t_zone", "region",
            t_zone_percent_of_face=o.get("t_zone_percent_of_face"),
            class_areas=o.get("class_areas") or {},
            measures=o.get("measures"),
            basis="anatomical region segmentation; area shares are of the detected FACE CROP",
        ))

    # -- skin tone: rule-based descriptor -------------------------------------
    t = raw.get("skin_tone")
    if isinstance(t, dict) and t.get("status") == "ok":
        metrics.append(_metric(
            "skin_tone", "scalar",
            value=t.get("ita_degrees"),
            unit="degrees ITA",
            category=t.get("category"),
            range_degrees=t.get("range_degrees"),
            reliability=t.get("reliability"),
            reliability_reasons=t.get("reliability_reasons") or [],
            validated=False,
            basis="Individual Typology Angle of cheek and chin skin in this photo; " + str(t.get("scale", "")),
        ))

    # -- beta: rule-based, unvalidated -------------------------------------------
    beta = raw.get("beta") if isinstance(raw.get("beta"), dict) else {}
    beta_value = {"under_eye_darkness": ("darker_by_L", "L* units darker than the cheek"),
                  "dark_spots": ("count", "spots"),
                  "redness": ("redder_area_percent", "% of skin redder than face average"),
                  "pores": ("visible_per_cm2", "visible pits per cm2")}
    for mid, (key, unit) in beta_value.items():
        b = beta.get(mid)
        if isinstance(b, dict) and b.get("status") == "ok" and b.get("reader"):
            metrics.append(_metric(
                mid, "beta",
                label_provenance=READER_CARD[mid]["label_provenance"],
                value=b.get("score"),
                unit=b.get("unit"),
                reader=b["reader"],
                display=b.get("display"),
                validated=False,
                measures=b.get("measures"),
                limits=b.get("limits"),
                basis=READER_BASIS,
            ))
        elif isinstance(b, dict) and b.get("status") == "ok":
            metrics.append(_metric(
                mid, "beta",
                value=b.get(key),
                unit=unit,
                display=b.get("display"),
                validated=False,
                measures=b.get("measures"),
                limits=b.get("limits"),
                basis="rule-based measurement of this photo; no labels, no severity grade",
            ))

    env = {
        "schema_version": SCHEMA_VERSION,
        "face_detected": raw.get("face_detected"),
        "image_quality": raw.get("image_quality"),
        "metrics": metrics,
        "models": {k: card for k, card in {**MODEL_CARD, **RULE_CARD, **{
                       m["id"]: READER_CARD[m["id"]] for m in metrics if m.get("basis") == READER_BASIS}}.items()
                   if any(m["id"] == k for m in metrics)},
        # beta checks that could not run on this photo, and why (e.g. "face too small")
        "abstained": {k: v.get("reason") for k, v in
                      {**beta, **({"skin_tone": raw["skin_tone"]} if isinstance(raw.get("skin_tone"), dict) else {})}.items()
                      if isinstance(v, dict) and v.get("status") == "abstained"},
        "missing_models": raw.get("_missing") or [],
        # Face-map layers (mask PNG + where it sits on the photo) for the metrics that have a
        # mask. Passed through untouched; never persisted to history (store._summary).
        "overlays": raw.get("overlays"),
        "disclaimer": "Research demo. Not a medical device and not medical advice. "
                      "Cosmetic appearance signals only - no diagnosis is offered or implied.",
    }
    # Routine/ingredient suggestions are derived from the envelope above (never from the raw
    # model output), so they can only use what the envelope already shows the person.
    try:
        from serve.recommend import recommend
        env["recommendations"] = recommend(env, skin_answers)
    except Exception as e:                    # suggestions are optional; never fail a scan
        env["recommendations"] = {"status": "unavailable", "error": type(e).__name__}
    return env


def catalogue() -> Dict[str, Any]:
    """GET /v2/metrics — what this API measures, and on what evidence.

    Published deliberately: a client (or an interviewer) can see every metric's label provenance
    and limits without running an analysis, including the one metric whose labels are synthetic.
    """
    from serve import config
    withheld = [] if config.SKIN_TYPE_ENABLED else ["skin_type"]
    reader = READER_CARD if config.SKIN_READER else {}      # what stands in for the older ways, if switched on
    return {
        "schema_version": SCHEMA_VERSION,
        "metrics": [
            {
                "id": mid,
                "name": card["name"],
                "type": ("classification" if mid == "skin_type"
                         else "scalar" if mid == "age"
                         else "region" if mid == "t_zone"
                         else "severity"),
                **reader.get(mid, card),
            }
            for mid, card in MODEL_CARD.items() if mid not in withheld
        ],
        # trained and loaded, but left out of every scan because they failed a test on unseen people
        "withheld": [{"id": mid, **MODEL_CARD[mid]} for mid in withheld],
        "rule_based": [
            {"id": mid, "type": "scalar" if mid == "skin_tone" else "beta", **reader.get(mid, card)}
            for mid, card in RULE_CARD.items()
        ],
        "not_measured": ["puffiness / eye bags", "hydration / moisture", "radiance", "sagging",
                         "Fitzpatrick phototype"],
        "not_measured_reason": "No public dataset with real human labels was found for these "
                               "(see ROADMAP.md section 2), and no photo measurement stands in for "
                               "them. Puffiness is the next one to build once consented, graded "
                               "photos exist (docs/DATA-COLLECTION.md). The rule-based items above "
                               "are measurements, not trained models; the beta ones are unvalidated.",
    }
