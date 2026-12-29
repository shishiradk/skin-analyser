"""
Skin type from three questions the person answers, instead of from the photo.

WHY
The photo model was right 36.5% of the time on photos it had never seen, so it is switched off
(config.SKIN_TYPE_ENABLED). How skin feels after washing and how shiny it gets by midday are
things the person knows and one photo does not show.

THE RULE follows how dermatology sites describe the types (links in docs/03-skin-type.md):
    oily         the whole face gets shiny
    combination  the forehead and nose get shiny, the cheeks do not
    dry          tight or flaky about 30 minutes after washing, and not shiny
    normal       neither
It has no thresholds and nothing in it was fitted.

HOW FAR TO TRUST IT
It is a rough guide. In studies, people who call their skin oily do have more oil than people who
call it dry, but neighbouring types overlap and many people underestimate their oil. So the
answers only choose the moisturiser and gentle supporting ingredients, never an acne treatment.
Answers are never written to disk by the server.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

ANSWERS = ("yes", "no", "not_sure")
QUESTIONS = [
    {"id": "tight_after_washing",
     "text": "About 30 minutes after washing, with nothing on your face, does your skin feel tight or flaky?"},
    {"id": "forehead_nose_shiny",
     "text": "By midday, do your forehead and nose look shiny or feel greasy?"},
    {"id": "cheeks_shiny",
     "text": "Do your cheeks get shiny or greasy too?"},
]
TIGHT = "you said your skin feels tight or flaky after washing"
NOTE = ("A rough guide from your own answers, not a measurement. Skin changes with the season, so "
        "answer again when the weather changes.")


def read(value: Any) -> Dict[str, str]:
    """A client's answers (a dict, or the same as a JSON string) -> {question id: answer}.
    Questions this server does not know are ignored. Raises ValueError on anything malformed."""
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value[:1000])          # three short answers; anything longer is not that
        except (ValueError, RecursionError):      # RecursionError: deeply nested brackets
            raise ValueError("`skin_answers` is not valid JSON.") from None
    if not isinstance(value, dict):
        raise ValueError("`skin_answers` must be an object of question id to answer.")
    out = {}
    for q in QUESTIONS:
        answer = value.get(q["id"])
        if answer is None:
            continue
        if answer not in ANSWERS:
            raise ValueError(f"`{q['id']}` must be one of: {', '.join(ANSWERS)}.")
        out[q["id"]] = answer
    return out


def report(answers: Optional[Dict[str, str]]) -> Optional[Dict[str, Any]]:
    """What the routine uses. None when nothing was answered; `label` is None when the answers do
    not point to one type, because a guess is what this replaced."""
    if not answers:
        return None
    tight, front, cheeks = (answers.get(q["id"]) for q in QUESTIONS)
    label, because = None, "your answers do not point to one skin type"
    if cheeks == "yes" and front != "no":
        # the cheeks make the least oil on the face, so shiny cheeks mean an oily face
        label = "oily"
        because = "you said your whole face gets shiny" if front == "yes" else "you said your cheeks get shiny"
    elif cheeks == "no" and front == "yes":
        label, because = "combination", "you said your forehead and nose get shiny but your cheeks do not"
    elif front == "no" and cheeks != "yes" and tight in ("yes", "no"):
        # the nose makes the most oil on the face, so when it stays matte the cheeks need no answer
        label = "dry" if tight == "yes" else "normal"
        because = (TIGHT if tight == "yes" else "you said your skin does not feel tight or flaky after washing") + (
            " and does not get shiny" if cheeks == "no" else ", and that your forehead and nose do not get shiny")
    return {"label": label, "because": because, "tight": tight == "yes",
            "source": "self_report", "answers": dict(answers), "note": NOTE}
