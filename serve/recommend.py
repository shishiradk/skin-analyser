"""
Rule-based skincare routine and ingredient suggestions from a v2 result.

WHAT THIS IS
Competitors (Haut.AI, Perfect Corp, Revieve) turn a scan into product picks from a brand's
catalogue. That is a sales funnel: the ranking is whatever the brand pays for, and none of them
publish why a product was chosen. This module does the part that is actually derived from the
scan, and does it in the open:

  * INGREDIENT-FIRST. Every suggestion is a generic ingredient class (INCI-style names such as
    "salicylic acid"), never a brand. A product catalogue can be plugged in afterwards
    (PRODUCT_CATALOG_PATH, see match_products) and is matched BY ingredient, so the reason a
    product appears is always the ingredient the scan called for.
  * EVERY SUGGESTION SAYS WHY. Each item names the metric and value that triggered it, and the
    evidence level of the ingredient for that concern in general cosmetic-dermatology practice.
  * GATED ON TRUST. No suggestions from a photo the quality gate rejected, none from a metric
    flagged low_confidence (those are listed as "not used" instead), and severe acne gets a
    "see a dermatologist" answer rather than stronger over-the-counter actives.
  * CONFLICTS ARE RESOLVED, NOT LISTED. Two actives that irritate together (a retinoid and an
    exfoliating acid) are put on alternate nights in the routine itself.

WHAT THIS IS NOT
Not medical advice, not a diagnosis, not tested against outcomes. The rules are general
over-the-counter guidance; the thresholds on the scores are choices, stated here, not fitted.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

RULES_VERSION = "1.0"

# Thresholds on the v2 0-100 scores. Chosen, not fitted - stated so they can be argued with.
ACNE_SCORE_ACTIVE = 20.0        # below this the expected grade is "clear" (see schema._band)
ACNE_SCORE_SEVERE = 60.0        # expected grade past "severe"; OTC escalation stops here
WRINKLE_SCORE_ACTIVE = 50.0     # above the FFHQ-Wrinkle median coverage

# Ingredient library. `evidence` is the general standing of the ingredient for the concern in
# over-the-counter use: "strong" = backed by randomised trials and guideline use, "moderate" =
# some controlled evidence, "supportive" = barrier/comfort care with low risk.
INGREDIENTS: Dict[str, Dict[str, Any]] = {
    "gentle_cleanser": {"name": "Gentle, fragrance-free cleanser", "evidence": "supportive",
                        "role": "cleanse without stripping the skin barrier"},
    "spf": {"name": "Broad-spectrum sunscreen SPF 30+", "evidence": "strong",
            "role": "prevents UV damage, the main driver of visible skin ageing; also stops "
                    "post-acne marks darkening"},
    "moisturizer_gel": {"name": "Light, oil-free gel moisturiser", "evidence": "supportive",
                        "role": "hydrates without a heavy film"},
    "moisturizer_rich": {"name": "Moisturiser with ceramides", "evidence": "supportive",
                         "role": "repairs and seals the skin barrier"},
    "moisturizer_basic": {"name": "Simple moisturiser", "evidence": "supportive",
                          "role": "keeps the barrier comfortable"},
    "niacinamide": {"name": "Niacinamide (2-5%)", "evidence": "moderate",
                    "role": "helps regulate visible oil and calms redness"},
    "hyaluronic_acid": {"name": "Hyaluronic acid or glycerin", "evidence": "supportive",
                        "role": "draws water into the upper skin layer"},
    "salicylic_acid": {"name": "Salicylic acid (BHA, 0.5-2%)", "evidence": "moderate",
                       "role": "oil-soluble exfoliant that clears inside pores",
                       "exfoliant": True},
    "benzoyl_peroxide": {"name": "Benzoyl peroxide (2.5-5%)", "evidence": "strong",
                         "role": "kills acne bacteria; use as a spot or short-contact wash",
                         "note": "can bleach fabric"},
    "adapalene": {"name": "Adapalene (0.1%) or another retinoid", "evidence": "strong",
                  "role": "normalises pore turnover (acne) and supports collagen (lines)",
                  "retinoid": True,
                  "caution": "Avoid retinoids if pregnant, trying to conceive or breastfeeding; "
                             "ask a doctor. Start 2-3 nights a week."},
    "retinol": {"name": "Retinol (0.25-1%)", "evidence": "moderate",
                "role": "the over-the-counter retinoid most used for fine lines", "retinoid": True,
                "caution": "Avoid retinoids if pregnant, trying to conceive or breastfeeding; "
                           "ask a doctor. Start 2-3 nights a week."},
    "peptides": {"name": "Peptide serum", "evidence": "supportive",
                 "role": "a gentle option on nights without a retinoid"},
}

DISCLAIMER = ("General skincare information from a research demo, not medical advice. Patch-test "
              "anything new on a small area for a few days. See a doctor or dermatologist for "
              "painful, spreading or persistent skin problems.")


def _metric(result: Dict[str, Any], mid: str) -> Optional[Dict[str, Any]]:
    for m in result.get("metrics") or []:
        if isinstance(m, dict) and m.get("id") == mid:
            return m
    return None


def _item(key: str, because: str, metric: Optional[str]) -> Dict[str, Any]:
    ing = INGREDIENTS[key]
    out = {"id": key, "name": ing["name"], "role": ing["role"], "evidence": ing["evidence"],
           "because": because, "from_metric": metric}
    for k in ("caution", "note"):
        if k in ing:
            out[k] = ing[k]
    return out


def recommend(result: Dict[str, Any]) -> Dict[str, Any]:
    """v2 envelope -> {status, routine{am,pm}, ingredients, not_used, refer, ...}. Pure."""
    base = {"rules_version": RULES_VERSION, "disclaimer": DISCLAIMER,
            "basis": "rule-based, ingredient-first; thresholds stated in serve/recommend.py",
            "products": [], "product_source": None}
    q = result.get("image_quality") or {}
    if not result.get("face_detected") or q.get("usable") is False:
        return {**base, "status": "retake",
                "message": "This photo did not pass the quality check, so no routine is "
                           "suggested from it. Retake it with the live guide first.",
                "routine": {"am": [], "pm": []}, "ingredients": [], "not_used": [], "refer": None}

    picks: Dict[str, Dict[str, Any]] = {}
    not_used: List[Dict[str, str]] = []
    refer: Optional[str] = None

    def add(key: str, because: str, metric: Optional[str]) -> None:
        if key not in picks:
            picks[key] = _item(key, because, metric)

    add("gentle_cleanser", "everyone", None)
    add("spf", "everyone - daily sunscreen is the single most effective anti-ageing step", None)

    # -- skin type -> moisturiser and supporting ingredients
    st = _metric(result, "skin_type")
    if st and not st.get("low_confidence"):
        lab = st.get("label")
        why = f"skin type read as {lab} ({round(float(st.get('confidence') or 0) * 100)}% confidence)"
        if lab == "oily":
            add("moisturizer_gel", why, "skin_type")
            add("niacinamide", why, "skin_type")
        elif lab == "dry":
            add("moisturizer_rich", why, "skin_type")
            add("hyaluronic_acid", why, "skin_type")
        else:
            add("moisturizer_basic", why, "skin_type")
    else:
        add("moisturizer_basic", "skin type was not used (see not_used)", None)
        if st:
            not_used.append({"metric": "skin_type",
                             "reason": "the model was unsure (low confidence), so the routine "
                                       "does not depend on skin type"})

    # -- acne
    ac = _metric(result, "acne")
    if ac and not ac.get("low_confidence"):
        score = float(ac.get("score") or 0.0)
        cat = ac.get("category") or ac.get("display")
        why = f"breakout score {round(score)}/100 ({cat})"
        if score >= ACNE_SCORE_SEVERE:
            refer = ("The breakout score is in the severe range. Over-the-counter products are "
                     "unlikely to be enough and can scar if overused - a dermatologist can "
                     "prescribe treatment that works faster.")
            add("benzoyl_peroxide", why + "; only as a gentle wash until you see a doctor", "acne")
        elif score >= ACNE_SCORE_ACTIVE:
            add("salicylic_acid", why, "acne")
            add("benzoyl_peroxide", why, "acne")
            add("adapalene", why, "acne")
            if "moisturizer_rich" not in picks and "moisturizer_gel" not in picks:
                add("moisturizer_gel", "acne actives dry the skin; a light moisturiser offsets it",
                    "acne")
    elif ac:
        not_used.append({"metric": "acne", "reason": "the model was unsure (low confidence)"})

    # -- wrinkles
    wr = _metric(result, "wrinkle")
    if wr and not wr.get("low_confidence"):
        score = float(wr.get("score") or 0.0)
        if score >= WRINKLE_SCORE_ACTIVE:
            why = (f"line score {round(score)}/100 - above the median of the training set "
                   "(a dataset comparison, not a clinical grade)")
            if "adapalene" in picks:
                picks["adapalene"]["because"] += "; also covers " + why
            else:
                add("retinol", why, "wrinkle")
            add("peptides", why, "wrinkle")
    elif wr:
        not_used.append({"metric": "wrinkle",
                         "reason": "coverage sat on a severity-band edge, so the band could flip "
                                   "on a re-take"})

    routine = _routine(picks, severe=refer is not None)
    out = {**base, "status": "ok", "routine": routine,
           "ingredients": list(picks.values()), "not_used": not_used, "refer": refer}
    products = match_products(list(picks), _metric(result, "skin_type"))
    if products is not None:
        out["products"], out["product_source"] = products
    return out


def _routine(picks: Dict[str, Dict[str, Any]], severe: bool) -> Dict[str, List[Dict[str, str]]]:
    """Order the picks into AM / PM steps, putting irritating pairs on alternate nights."""
    def step(key: str, when: str = "") -> Dict[str, str]:
        return {"id": key, "name": INGREDIENTS[key]["name"], **({"when": when} if when else {})}

    am: List[Dict[str, str]] = [step("gentle_cleanser")]
    pm: List[Dict[str, str]] = [step("gentle_cleanser")]
    for k in ("niacinamide", "hyaluronic_acid"):
        if k in picks:
            am.append(step(k))
    if "benzoyl_peroxide" in picks:
        am.append(step("benzoyl_peroxide", "short-contact: on 2-5 minutes, then rinse"
                                           if not severe else "as a wash, until you see a doctor"))
    moist = next((k for k in ("moisturizer_gel", "moisturizer_rich", "moisturizer_basic")
                  if k in picks), "moisturizer_basic")
    am += [step(moist), step("spf", "last step every morning, even indoors near windows")]

    retinoid = next((k for k in ("adapalene", "retinol") if k in picks), None)
    exfoliant = "salicylic_acid" if "salicylic_acid" in picks else None
    if retinoid and exfoliant:
        # retinoid + acid on the same night is the commonest cause of irritation
        pm.append(step(retinoid, "nights 1, 3, 5 - start 2-3 nights a week"))
        pm.append(step(exfoliant, "nights 2, 4 - never the same night as the retinoid"))
    elif retinoid:
        pm.append(step(retinoid, "start 2-3 nights a week, build up slowly"))
    elif exfoliant:
        pm.append(step(exfoliant, "every other night to start"))
    if "peptides" in picks:
        pm.append(step("peptides", "on nights without a retinoid" if retinoid else ""))
    pm.append(step(moist))
    return {"am": am, "pm": pm}


def match_products(ingredient_ids: List[str], skin_type_metric: Optional[Dict[str, Any]]):
    """Optional catalogue matching. Returns None when no catalogue is configured.

    The catalogue is a JSON list of {"name", "ingredients": [ids from INGREDIENTS],
    "skin_types": [...], "url"?}. A product is listed only for an ingredient the scan asked
    for, and only if it does not exclude the user's skin type. Nothing is ranked by anything
    other than how many of the requested ingredients it carries."""
    path = os.environ.get("PRODUCT_CATALOG_PATH", "")
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("products") if isinstance(data, dict) else data
        label = (data.get("label") if isinstance(data, dict) else None) or os.path.basename(path)
    except Exception:
        return None
    st = (skin_type_metric or {}).get("label") if skin_type_metric and not (
        skin_type_metric.get("low_confidence")) else None
    want = set(ingredient_ids)
    hits = []
    for p in items or []:
        if not isinstance(p, dict) or not p.get("name"):
            continue
        ings = set(p.get("ingredients") or [])
        shared = sorted(ings & want)
        types = p.get("skin_types") or []
        if not shared or (st and types and st not in types):
            continue
        hits.append({"name": str(p["name"]), "matches": shared,
                     **({"url": str(p["url"])} if p.get("url") else {}),
                     **({"placeholder": True} if p.get("placeholder") else {})})
    hits.sort(key=lambda h: (-len(h["matches"]), h["name"]))
    return hits[:12], label


# ----------------------------------------------------------------------------
# Ingredient-list checker (Skin Bliss style), against the user's own scan
# ----------------------------------------------------------------------------
# Matched on lower-cased INCI text. Each rule is a widely repeated, low-controversy caution; the
# wording says "commonly" because comedogenicity tables in particular are weak evidence.
_CLASSES: Dict[str, List[str]] = {
    "retinoid": ["retinol", "retinal", "retinaldehyde", "adapalene", "tretinoin",
                 "retinyl palmitate", "hydroxypinacolone retinoate"],
    "aha": ["glycolic acid", "lactic acid", "mandelic acid"],
    "bha": ["salicylic acid", "betaine salicylate"],
    "benzoyl_peroxide": ["benzoyl peroxide"],
    "vitamin_c": ["ascorbic acid", "l-ascorbic acid"],
    "fragrance": ["parfum", "fragrance", "linalool", "limonene", "citronellol", "geraniol",
                  "eugenol"],
    "drying_alcohol": ["alcohol denat", "denatured alcohol", "sd alcohol", "isopropyl alcohol"],
    "heavy_oil": ["cocos nucifera", "coconut oil", "isopropyl myristate", "isopropyl palmitate",
                  "cocoa butter", "theobroma cacao"],
    "niacinamide": ["niacinamide"],
    "ceramide": ["ceramide"],
    "humectant": ["hyaluronic acid", "sodium hyaluronate", "glycerin"],
}


def _classes_in(text: str) -> Dict[str, List[str]]:
    t = " " + " ".join(text.lower().replace("/", ",").split()) + " "
    found: Dict[str, List[str]] = {}
    for cls, names in _CLASSES.items():
        hit = [n for n in names if n in t]
        if hit:
            found[cls] = hit
    return found


def check_ingredients(text: str, result: Optional[Dict[str, Any]] = None,
                      routine_text: Optional[str] = None) -> Dict[str, Any]:
    """Check a product's ingredient list against the user's latest scan and current routine."""
    text = (text or "")[:5000]
    found = _classes_in(text)
    routine = _classes_in(routine_text or "") if routine_text else {}
    flags: List[Dict[str, str]] = []
    good: List[Dict[str, str]] = []

    def flag(level: str, msg: str) -> None:
        flags.append({"level": level, "message": msg})

    # within the product
    if "retinoid" in found and ("aha" in found or "bha" in found):
        flag("caution", "Contains a retinoid AND an exfoliating acid - this pairing commonly "
                        "irritates; use it only if your skin already tolerates both.")
    if "retinoid" in found:
        flag("info", "Contains a retinoid - avoid if pregnant, trying to conceive or "
                     "breastfeeding, and use sunscreen daily.")
    # against the routine the user already uses
    if routine:
        if "retinoid" in found and ("aha" in routine or "bha" in routine):
            flag("caution", "Your routine already has an exfoliating acid - put this retinoid on "
                            "different nights.")
        if ("aha" in found or "bha" in found) and "retinoid" in routine:
            flag("caution", "Your routine already has a retinoid - use this acid on different "
                            "nights.")
        if "benzoyl_peroxide" in found and "retinoid" in routine:
            flag("caution", "Benzoyl peroxide can break down some retinoids (tretinoin) - use it "
                            "in the morning, the retinoid at night.")
        dup = sorted(set(found) & set(routine) & {"retinoid", "aha", "bha", "benzoyl_peroxide"})
        if dup:
            flag("caution", "Doubles up an active you already use (" + ", ".join(dup) + ") - "
                            "more of the same active mostly adds irritation.")

    # against the scan
    st = _metric(result or {}, "skin_type") if result else None
    ac = _metric(result or {}, "acne") if result else None
    st_label = st.get("label") if st and not st.get("low_confidence") else None
    acne_active = bool(ac and not ac.get("low_confidence")
                       and float(ac.get("score") or 0) >= ACNE_SCORE_ACTIVE)
    if st_label == "dry":
        if "drying_alcohol" in found:
            flag("caution", "Drying alcohol high on the list - can worsen dry skin.")
        if "fragrance" in found:
            flag("info", "Contains fragrance - dry skin is commonly more easily irritated by it.")
        if "ceramide" in found or "humectant" in found:
            good.append({"message": "Has barrier or hydrating ingredients that suit dry skin."})
    if st_label == "oily" or acne_active:
        if "heavy_oil" in found:
            flag("info", "Contains a heavy oil or ester commonly listed as pore-clogging - "
                         "watch for new breakouts.")
        if "niacinamide" in found or "bha" in found:
            good.append({"message": "Has niacinamide or salicylic acid, which suit oily or "
                                    "breakout-prone skin."})
    if acne_active and "benzoyl_peroxide" in found:
        good.append({"message": "Benzoyl peroxide is a well-evidenced acne active."})
    return {
        "found": found,
        "flags": flags,
        "good": good,
        "scan_used": bool(st_label or acne_active),
        "basis": "keyword match on the INCI list against common cautions; not a safety "
                 "assessment and not a full allergen check",
        "disclaimer": DISCLAIMER,
    }
