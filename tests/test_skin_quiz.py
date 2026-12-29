"""
The three skin questions (serve/skin_quiz.py) and the routine built from the answers.

They replaced a photo model that was right 36.5% of the time, so the tests hold them to two things:
an unclear set of answers never becomes a skin type, and the answers never reach the metrics, the
saved history or an export.
"""
from __future__ import annotations

import itertools
import json
import time

import pytest

from serve import skin_quiz
from serve.recommend import check_ingredients, match_products, recommend, saved_result
from tests.conftest import png_bytes

FILE = {"file": ("a.png", png_bytes(), "image/png")}
IDS = [q["id"] for q in skin_quiz.QUESTIONS]


def said(tight, front, cheeks):
    return dict(zip(IDS, (tight, front, cheeks)))


OILY = said("no", "yes", "yes")
COMBINATION = said("no", "yes", "no")
DRY = said("yes", "no", "no")
NORMAL = said("no", "no", "no")
UNCLEAR = said("not_sure", "not_sure", "not_sure")


def scan(acne=0.0, lines=0.0, **extra):
    """A v2 envelope with only what the rules read."""
    return {"face_detected": True, "image_quality": {"usable": True},
            "metrics": [{"id": "acne", "score": acne, "category": "clear"},
                        {"id": "wrinkle", "score": lines}], **extra}


def ids(r):
    return [i["id"] for i in r["ingredients"]]


def step(r, part, key):
    return next(s for s in r["routine"][part] if s["id"] == key)


# ---------------------------------------------------------------- answers -> skin type
def test_every_combination_of_answers():
    """All 27, written out by hand rather than recomputed from the rule."""
    y, n, u = "yes", "no", "not_sure"
    expected = {}
    for tight in (y, n, u):
        expected.update({(tight, y, y): "oily", (tight, u, y): "oily", (tight, y, n): "combination"})
    for cheeks in (n, u):
        expected.update({(y, n, cheeks): "dry", (n, n, cheeks): "normal"})
    for combo in itertools.product((y, n, u), repeat=3):
        r = skin_quiz.report(said(*combo))
        assert r["label"] == expected.get(combo), combo
        assert r["tight"] is (combo[0] == y) and r["source"] == "self_report"
    assert len(expected) == 13                  # the other 14 are "we cannot tell"


@pytest.mark.parametrize("answers, because", [
    (OILY, "you said your whole face gets shiny"),
    (said("no", "not_sure", "yes"), "you said your cheeks get shiny"),
    (COMBINATION, "you said your forehead and nose get shiny but your cheeks do not"),
    (DRY, "you said your skin feels tight or flaky after washing and does not get shiny"),
    (NORMAL, "you said your skin does not feel tight or flaky after washing and does not get shiny"),
    (said("yes", "no", "not_sure"), "you said your skin feels tight or flaky after washing, and that your "
                                    "forehead and nose do not get shiny"),
    ({IDS[0]: "no", IDS[1]: "no"}, "you said your skin does not feel tight or flaky after washing, and that your "
                                   "forehead and nose do not get shiny"),
    (UNCLEAR, "your answers do not point to one skin type"),
])
def test_the_reason_quotes_only_what_was_said(answers, because):
    assert skin_quiz.report(answers)["because"] == because


def test_unanswered_questions_never_become_a_type():
    assert skin_quiz.report({}) is None and skin_quiz.report(None) is None
    assert skin_quiz.report({IDS[0]: "yes"})["label"] is None           # tight alone is not "dry"
    assert skin_quiz.report({IDS[1]: "yes"})["label"] is None           # oily or combination
    assert skin_quiz.report({IDS[1]: "no", IDS[2]: "yes"})["label"] is None     # contradicts itself


def test_answers_are_read_strictly():
    assert skin_quiz.read(None) == skin_quiz.read("") == skin_quiz.read({}) == {}
    assert skin_quiz.read(json.dumps(OILY)) == skin_quiz.read(OILY) == OILY
    assert skin_quiz.read({**DRY, "added_later": "yes", IDS[2]: None}) == {k: DRY[k] for k in IDS[:2]}
    for bad in ("{", "[" * 5000, "[]", "3", [], 3, {IDS[0]: "maybe"}, {IDS[0]: True}, {IDS[0]: ["yes"]},
                {IDS[0]: "YES"}, json.dumps({**OILY, "x": "y" * 2000})):
        with pytest.raises(ValueError):
            skin_quiz.read(bad)


# ---------------------------------------------------------------- skin type -> routine
@pytest.mark.parametrize("answers, moisturiser, extra", [
    (OILY, "moisturizer_gel", "niacinamide"),
    (DRY, "moisturizer_rich", "hyaluronic_acid"),
    (NORMAL, "moisturizer_basic", None),
    (COMBINATION, "moisturizer_basic", "niacinamide"),
    (said("yes", "yes", "no"), "moisturizer_rich", "niacinamide"),
    (UNCLEAR, "moisturizer_basic", None),
    (said("yes", "not_sure", "no"), "moisturizer_rich", None),          # no clear type, but tight
    (said("yes", "no", "yes"), "moisturizer_basic", None),              # contradicts itself
    (None, "moisturizer_basic", None),
])
def test_moisturiser_follows_the_answers(answers, moisturiser, extra):
    r = recommend(scan(), answers)
    assert [k for k in ids(r) if k.startswith("moisturizer")] == [moisturiser]
    assert [k for k in ids(r) if k in ("niacinamide", "hyaluronic_acid")] == ([extra] if extra else [])
    assert step(r, "am", moisturiser) and step(r, "pm", moisturiser)


def test_routine_says_where_the_choice_came_from():
    r = recommend(scan(), OILY)
    gel = next(i for i in r["ingredients"] if i["id"] == "moisturizer_gel")
    assert gel["because"] == "you said your whole face gets shiny" and gel["from_metric"] == "self_report"
    assert r["skin_type"]["label"] == "oily" and r["skin_type"]["answers"] == OILY
    unclear = recommend(scan(), UNCLEAR)
    assert unclear["skin_type"]["label"] is None
    assert unclear["not_used"] == [{"metric": "skin_type",
                                    "reason": "your answers do not point to one skin type"}]
    assert recommend(scan())["skin_type"] is None and recommend(scan())["not_used"] == []


def test_combination_skin_gets_two_zones():
    r = recommend(scan(), COMBINATION)
    for part in ("am", "pm"):
        assert "skip the forehead and nose" in step(r, part, "moisturizer_basic")["when"]
    assert step(r, "am", "niacinamide")["when"] == "on the forehead and nose"


DRYING = [scan(acne=40), scan(lines=70), scan(acne=80)]


@pytest.mark.parametrize("result", DRYING)
@pytest.mark.parametrize("tight, moisturiser", [("no", "moisturizer_gel"), ("yes", "moisturizer_rich")])
def test_combination_skin_is_moisturised_all_over_when_the_routine_dries_it(result, tight, moisturiser):
    r = recommend(result, said(tight, "yes", "no"))
    assert step(r, "pm", moisturiser)["when"].startswith("all over")
    assert "skip the forehead" not in str(r["routine"])


def test_drying_treatments_never_take_the_ceramides_away_from_tight_skin():
    kept = [a for a in (said("yes", *rest) for rest in itertools.product(skin_quiz.ANSWERS, repeat=2))
            if "moisturizer_rich" in ids(recommend(scan(), a))]
    assert len(kept) == 6                       # all but the three with shiny cheeks
    assert all("moisturizer_rich" in ids(recommend(result, a)) for a in kept for result in DRYING)


def test_acne_treatment_starts_where_the_scan_stops_saying_clear():
    from serve.schema import _band
    treatments = {"salicylic_acid", "benzoyl_peroxide", "adapalene"}
    for score in (0, 20, 24.9, 25, 40, 59.9):
        clear = _band(score, ["clear", "mild", "moderate", "marked"]) == "clear"
        assert treatments & set(ids(recommend(scan(acne=score)))) == (set() if clear else treatments), score


def test_severe_acne_is_sent_to_a_doctor_without_a_retinoid():
    r = recommend(scan(acne=80, lines=80), NORMAL)
    assert r["refer"] and not {"retinol", "adapalene", "salicylic_acid"} & set(ids(r))
    assert "moisturizer_gel" in ids(r)          # the wash dries the skin too


def test_acne_never_leaves_two_moisturisers():
    """The routine used one of them, but "why each step" listed both."""
    for answers in (None, NORMAL, UNCLEAR, OILY, DRY, COMBINATION, said("yes", "yes", "no")):
        r = recommend(scan(acne=40), answers)
        moist = [k for k in ids(r) if k.startswith("moisturizer")]
        assert moist == ["moisturizer_rich" if answers and answers[IDS[0]] == "yes" else "moisturizer_gel"], answers


@pytest.mark.parametrize("acne", [40, 80])
@pytest.mark.parametrize("answers", [OILY, DRY, COMBINATION])
def test_nothing_is_put_on_before_the_step_that_is_rinsed_off(acne, answers):
    am = [s["id"] for s in recommend(scan(acne=acne), answers)["routine"]["am"]]
    assert am[:2] == ["gentle_cleanser", "benzoyl_peroxide"] and am[-1] == "spf"


def test_answers_never_add_or_remove_a_treatment():
    treatments = {"salicylic_acid", "benzoyl_peroxide", "adapalene", "retinol", "peptides"}
    for result in (scan(), scan(acne=40), scan(acne=80), scan(lines=70), scan(acne=40, lines=70)):
        plain = recommend(result)
        for combo in itertools.product(skin_quiz.ANSWERS, repeat=3):
            r = recommend(result, said(*combo))
            assert treatments & set(ids(r)) == treatments & set(ids(plain))
            assert r["refer"] == plain["refer"]
            assert len(ids(r)) == len(set(ids(r)))


def test_tight_skin_is_told_why_the_cleanser_matters():
    because = lambda a: next(i for i in recommend(scan(), a)["ingredients"] if i["id"] == "gentle_cleanser")["because"]
    assert "tight" in because(DRY) and because(NORMAL) == because(None) == "everyone"


def test_a_rejected_photo_still_gives_no_routine():
    r = recommend(scan(image_quality={"usable": False}), OILY)
    assert r["status"] == "retake" and r["ingredients"] == [] and r["skin_type"]["label"] == "oily"


def test_own_answers_beat_the_photo_model():
    result = scan()
    result["metrics"].append({"id": "skin_type", "label": "dry", "confidence": 0.9, "low_confidence": False})
    assert "moisturizer_rich" in ids(recommend(result))                 # only with SKIN_TYPE_ENABLED=1
    assert "moisturizer_gel" in ids(recommend(result, OILY))
    assert "moisturizer_basic" in ids(recommend(result, UNCLEAR))


def test_products_for_combination_skin(tmp_path, monkeypatch):
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps([
        {"name": name, "ingredients": ["spf"], "skin_types": types} for name, types in
        (("everyone", []), ("oily", ["oily"]), ("normal", ["normal"]), ("both zones", ["combination"]))]))
    monkeypatch.setenv("PRODUCT_CATALOG_PATH", str(path))
    names = lambda skin: [p["name"] for p in match_products(["spf"], skin)[0]]
    assert names("combination") == ["both zones", "everyone", "normal"]
    assert names("normal") == ["everyone", "normal"] and names("oily") == ["everyone", "oily"]
    assert len(names(None)) == 4
    listed = lambda answers: [p["name"] for p in recommend(scan(), answers)["products"]]
    assert listed(OILY) == ["everyone", "oily"] and len(listed(None)) == 4


# ---------------------------------------------------------------- ingredient check
def test_ingredient_check_uses_the_answers():
    text = "Aqua, Alcohol Denat, Parfum, Cocos Nucifera Oil"
    messages = lambda a, result=None: " ".join(f["message"] for f in check_ingredients(text, result, None, a)["flags"])
    assert messages(None) == ""
    assert "alcohol" in messages(DRY) and "pore-clogging" not in messages(DRY)
    assert "pore-clogging" in messages(OILY) and "alcohol" not in messages(OILY)
    both = messages(said("yes", "yes", "no"))
    assert "alcohol" in both and "keep it off the forehead and nose" in both
    # answers sent with the scan count too, and newer ones replace them
    held = {**scan(), "recommendations": recommend(scan(), DRY)}
    assert "alcohol" in messages(None, held) and "alcohol" not in messages(OILY, held)
    assert messages({}, held) == ""                                         # removed since that scan


def test_ingredient_check_says_what_it_used():
    used = lambda *a: {k: v for k, v in check_ingredients("Aqua", *a).items() if k.endswith("_used")}
    assert used() == {"scan_used": False, "answers_used": False}
    assert used(scan()) == {"scan_used": True, "answers_used": False}       # clear skin is a result too
    assert used(None, None, OILY) == {"scan_used": False, "answers_used": True}
    unsure = {"metrics": [{"id": "acne", "score": 40, "low_confidence": True}]}
    assert used(unsure)["scan_used"] is False


# ---------------------------------------------------------------- a result the app kept
def test_saved_result_keeps_only_checked_fields():
    kept = saved_result({"face_detected": True, "image_quality": {"usable": True}, "junk": "x" * 100,
                         "metrics": [{"id": "acne", "score": 42.5, "category": "<b>bad</b>", "low_confidence": False},
                                     {"id": "wrinkle", "score": 12, "category": "mild"},
                                     {"id": "skin_type", "label": "oily", "confidence": 0.9}]})
    assert kept["metrics"] == [{"id": "acne", "score": 42.5, "low_confidence": False, "category": None},
                               {"id": "wrinkle", "score": 12.0, "low_confidence": False, "category": "mild"}]
    assert set(kept) == {"face_detected", "image_quality", "metrics"}


@pytest.mark.parametrize("score", [None, "40", True, [], {}, float("nan"), float("inf"), -1, 101, 10 ** 400])
def test_saved_result_drops_impossible_scores(score):
    assert saved_result({"face_detected": True, "metrics": [{"id": "acne", "score": score}]})["metrics"] == []


@pytest.mark.parametrize("value", [{"metrics": []}, {"metrics": [None, 3, "x", []]},
                                   {"face_detected": "yes", "image_quality": "good", "metrics": []}])
def test_saved_result_survives_anything(value):
    assert recommend(saved_result(value), OILY)["status"] == "retake"       # no face was confirmed


def test_saved_result_keeps_the_photo_check_and_the_doubts():
    value = {"face_detected": True, "image_quality": {"usable": True}, "metrics": [{"id": "acne", "score": 40}]}
    r = recommend(saved_result(value))
    assert "adapalene" in ids(r) and r["not_used"] == [{"metric": "wrinkle", "reason": "this result has no line score"}]
    unsure = {**value, "metrics": [{"id": "acne", "score": 40, "low_confidence": True}]}
    assert "adapalene" not in ids(recommend(saved_result(unsure)))
    assert recommend(saved_result({**value, "image_quality": {"usable": False}}))["status"] == "retake"


def test_a_result_without_scores_is_not_passed_off_as_a_clear_face():
    r = recommend(saved_result({"face_detected": True, "metrics": []}))
    assert {n["metric"] for n in r["not_used"]} == {"acne", "wrinkle"}
    for value in ({}, {"face_detected": True, "acne": {"grade": 3}}, {"metrics": None}, {"metrics": "x"}):
        with pytest.raises(ValueError):
            saved_result(value)


# ---------------------------------------------------------------- API
def finished(c, sid, **kw):
    for _ in range(200):
        r = c.get(f"/v2/scans/{sid}", **kw).json()
        if r["status"] in ("ready", "failed"):
            return r
        time.sleep(0.02)
    raise AssertionError("scan did not finish")


def submit(c, **data):
    r = c.post("/v2/scans", files=FILE, data=data)
    assert r.status_code == 202, r.text
    return r.json()["scan_id"]


def test_questions_endpoint_is_what_the_page_shows(make_client):
    c = make_client()
    q = c.get("/v2/skin-questions").json()
    assert [x["id"] for x in q["questions"]] == IDS and q["answers"] == list(skin_quiz.ANSWERS) and q["note"]
    page = c.get("/ui/features.js").text
    assert all(x["text"] in page for x in q["questions"])


def test_scan_with_answers(make_client):
    c = make_client()
    sid = submit(c, skin_answers=json.dumps(OILY))
    result = finished(c, sid)["result"]
    assert result["recommendations"]["skin_type"]["label"] == "oily"
    assert "moisturizer_gel" in ids(result["recommendations"])
    raw = c.get(f"/v2/scans/{sid}?format=raw").json()
    assert raw["recommendations"] == result["recommendations"]
    assert result["metrics"] == finished(c, submit(c))["result"]["metrics"]             # never a metric


def test_each_scan_keeps_its_own_answers(make_client):
    c = make_client(delay=0.15)
    sids = [submit(c, skin_answers=json.dumps(OILY)), submit(c, skin_answers=json.dumps(DRY)), submit(c)]
    said_by = [finished(c, s)["result"]["recommendations"]["skin_type"] for s in sids]
    assert [s and s["label"] for s in said_by] == ["oily", "dry", None]


def test_finished_scans_leave_memory_with_no_visitors(make_client, monkeypatch):
    """The privacy page promises it, and expiry used to wait for the next scan."""
    import asyncio
    real = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s, *a: real(min(s, 0.02), *a))     # one minute, sooner
    c = make_client()
    from serve import store
    finished(c, submit(c, skin_answers=json.dumps(OILY)))
    time.sleep(0.1)
    assert len(store._jobs) == 1                                            # not before its time
    monkeypatch.setattr(store, "JOB_TTL_SECONDS", 0)
    for _ in range(100):
        if not store._jobs:
            return
        time.sleep(0.02)
    raise AssertionError("the scan and its answers are still in memory")


def test_scan_without_answers_is_unchanged(make_client):
    c = make_client()
    assert finished(c, submit(c))["result"]["recommendations"]["skin_type"] is None


def test_bad_answers_are_refused_before_any_model_runs(make_client):
    c = make_client()
    r = c.post("/v2/scans", files=FILE, data={"skin_answers": '{"cheeks_shiny": "maybe"}'})
    assert r.status_code == 400 and "cheeks_shiny" in r.json()["detail"]
    assert c.post("/v2/routine", json={"skin_answers": "nonsense", "scan_id": "x"}).status_code == 400
    assert c.post("/v2/ingredients/check", json={"ingredients": "Aqua", "skin_answers": 7}).status_code == 400
    from tests.conftest import FakeAnalyzer
    assert FakeAnalyzer.calls == 0


def test_routine_is_rebuilt_from_a_held_scan(make_client):
    c = make_client()
    sid = submit(c)
    before = finished(c, sid)["result"]
    r = c.post("/v2/routine", json={"scan_id": sid, "skin_answers": DRY})
    assert r.status_code == 200 and "moisturizer_rich" in ids(r.json()["recommendations"])
    assert c.get(f"/v2/scans/{sid}").json()["result"] == before             # nothing was stored


def test_removed_answers_stop_counting(make_client):
    c = make_client()
    sid = submit(c, skin_answers=json.dumps(DRY))
    finished(c, sid)
    check = lambda **kw: c.post("/v2/ingredients/check", json={"ingredients": "Aqua, Alcohol Denat", "scan_id": sid, **kw}).json()
    assert check()["answers_used"] is check(skin_answers=None)["answers_used"] is True
    assert check(skin_answers={})["answers_used"] is False and check(skin_answers={})["flags"] == []
    # leaving them out means the same thing here: the answers that came with the scan
    routine = lambda **kw: c.post("/v2/routine", json={"scan_id": sid, **kw}).json()["recommendations"]["skin_type"]
    assert routine()["label"] == routine(skin_answers=None)["label"] == "dry"
    assert routine(skin_answers={}) is None and routine(skin_answers=OILY)["label"] == "oily"


def test_routine_is_rebuilt_from_the_result_the_app_kept(make_client):
    c = make_client()
    result = finished(c, submit(c))["result"]
    del result["overlays"]                                                  # the app does not keep these
    r = c.post("/v2/routine", json={"scan_id": "expired", "skin_answers": COMBINATION, "result": result})
    assert r.status_code == 200
    fresh = c.post("/v2/scans", files=FILE, data={"skin_answers": json.dumps(COMBINATION)}).json()["scan_id"]
    assert r.json()["recommendations"]["routine"] == finished(c, fresh)["result"]["recommendations"]["routine"]


def test_a_result_in_the_wrong_shape_is_refused(make_client):
    c = make_client()
    raw = c.get(f"/v2/scans/{finished(c, submit(c))['scan_id']}?format=raw").json()["result"]
    r = c.post("/v2/routine", json={"skin_answers": OILY, "result": {k: v for k, v in raw.items() if k != "overlays"}})
    assert r.status_code == 400 and "metrics" in r.json()["detail"]


def test_expired_scan_says_what_to_do(make_client):
    c = make_client()
    from serve import store
    store.fail_job(failed := store.create_job(), "x")
    assert c.post("/v2/routine", json={"scan_id": failed}).status_code == 404
    for body in ({"scan_id": "gone"}, {"scan_id": 7}, {}, {"scan_id": "gone", "result": "text"}):
        r = c.post("/v2/routine", json={**body, "skin_answers": OILY})
        assert r.status_code == 404 and "expired" in r.json()["detail"]


def test_routine_of_a_scan_still_running_is_not_called_expired(make_client):
    c = make_client(delay=0.5)
    sid = submit(c)
    r = c.post("/v2/routine", json={"scan_id": sid, "skin_answers": OILY})
    assert r.status_code == 409 and "still running" in r.json()["detail"]
    kept = {"face_detected": True, "metrics": []}                           # unless they sent one they had
    assert c.post("/v2/routine", json={"scan_id": sid, "result": kept}).status_code == 200
    finished(c, sid)


def test_another_accounts_scan_stays_private(make_client):
    from tests.test_dashboard import completed_job, register
    c = make_client()
    register(c, "scan_owner")
    from serve import accounts
    with accounts.connection() as db:
        jid = completed_job(db.execute("SELECT id FROM accounts").fetchone()[0])
    body = {"scan_id": jid, "skin_answers": OILY}
    assert c.post("/v2/routine", json=body).status_code == 200
    c.cookies.clear()
    assert c.post("/v2/routine", json=body).status_code == 404


def test_routine_needs_the_key_and_has_its_own_limit(make_client):
    c = make_client({"API_KEYS": "k1", "RATE_LIMIT_PER_MINUTE": "1", "PRECHECK_RATE_PER_MINUTE": "3"})
    key = {"X-API-Key": "k1"}
    body = {"skin_answers": OILY, "result": {"face_detected": True, "metrics": []}}
    assert c.post("/v2/routine", json=body).status_code == 401
    for _ in range(3):
        assert c.post("/v2/routine", json=body, headers=key).status_code == 200
    assert c.post("/v2/routine", json=body, headers=key).status_code == 429
    assert c.post("/v2/scans", files=FILE, headers=key).status_code == 202      # the scan is not used up
    assert c.get("/v2/skin-questions").status_code == 200


def test_routine_body_is_bounded(make_client):
    c = make_client()
    assert c.post("/v2/routine", json={"result": {"junk": "x" * 70_000}}).status_code == 413
    assert c.post("/v2/routine", data={"scan_id": "x"}).status_code == 415
    assert c.post("/v2/routine", content="[" * 60_000,
                  headers={"Content-Type": "application/json"}).status_code in (400, 422)
    assert c.post("/v2/routine", json=["not", "an", "object"]).status_code == 422


def test_answers_are_never_kept(make_client, tmp_path):
    """Not in the history, an account, an export or anywhere in the database files."""
    from tests.test_dashboard import headers, register
    c = make_client()
    user = register(c, "scan_owner")
    sid = submit(c, subject_id="someone", skin_answers=json.dumps(OILY))
    assert finished(c, sid)["result"]["recommendations"]["skin_type"]["label"] == "oily"
    finished(c, submit(c, subject_id="someone"))                            # the same photo, no answers
    kept = [{k: v for k, v in s.items() if k not in ("scan_id", "created_at")}
            for s in c.get("/v2/subjects/someone/export").json()["scans"]]
    assert len(kept) == 2 and kept[0] == kept[1]
    assert c.post(f"/account/scans/{sid}", headers=headers(user), json={}).status_code == 200
    for path, saved in (("/v2/subjects/someone/scans", "someone"), ("/v2/subjects/someone/export", "someone"),
                        ("/v2/subjects/someone/progress", "someone"), ("/account/scans", sid), ("/account/export", sid)):
        text = c.get(path).text
        assert saved in text and "shiny" not in text and "self_report" not in text, path
    stored = b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    assert b"someone" in stored and sid.encode() in stored                  # the scan itself was saved
    assert b"shiny" not in stored and b"self_report" not in stored


def test_subject_erased_while_its_scan_runs(make_client):
    c = make_client(delay=0.4)
    sid = submit(c, subject_id="someone", skin_answers=json.dumps(OILY))
    assert c.delete("/v2/subjects/someone").status_code == 200
    time.sleep(0.8)
    assert c.get(f"/v2/scans/{sid}").status_code == 404
    assert finished(c, submit(c))["status"] == "ready"                      # the queue is still alive
