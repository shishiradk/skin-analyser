"""The skin reader (serve/skin_reader.py): the file format, the switch, the fallbacks, and what a person is told.
A tiny made-up network stands in for the real weights, so nothing is downloaded and no accuracy is claimed here."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from eval import synthetic_face as S  # noqa: E402
from serve import analyzer, progress, recommend, schema, skin_reader, store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHAPE = {"dim": 48, "depth": 1, "heads": 4, "tokens": 8}
NAMES = ["acne", "redness", "dark_spots", "pores", "under_eye_darkness"]        # what the head answers
USED = [n for n in NAMES if n != "dark_spots"]                                   # what passed its test
FACE, LM = S.synthetic_face(scale=1.25)
BOX = (60, 60, 300, 380)


def _file(folder, raw=None):
    """A valid reader file. `raw` fixes what the head answers for each concern."""
    torch.manual_seed(0)
    enc = skin_reader.Encoder(**SHAPE)
    head = skin_reader.Head(len(NAMES), SHAPE["dim"], 16)
    if raw is not None:
        for name, last in zip(NAMES, (o[2] for o in head.o)):
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.constant_(last.bias, float(raw.get(name, 1.0)))
    same = {"from": torch.tensor([0.0, 5.0]), "to": torch.tensor([0.0, 5.0])}
    path = Path(folder) / skin_reader.FILE_NAME
    torch.save({"format": 1, "shape": SHAPE, "width": 16, "names": NAMES, "maps": {c: same for c in skin_reader.SCORE_STEPS},
                "encoder": {k: v.half() for k, v in enc.state_dict().items()}, "head": head.state_dict(),
                "meta": {"version": "test"}}, path)
    return path


def _analyzer(tmp_path, monkeypatch, on=True, landmarks=LM):
    for c in {analyzer.config, __import__("serve.config", fromlist=["x"])}:
        monkeypatch.setattr(c, "SKIN_READER", on)
    a = analyzer.SkinAnalyzer(checkpoint_dir=str(tmp_path))
    monkeypatch.setattr(a, "_detect_face", lambda img: (BOX, landmarks))
    return a


def test_off_unless_asked_for():
    env = {k: v for k, v in os.environ.items() if k != "SKIN_READER"}
    out = subprocess.run([sys.executable, "-c", "from serve import config; print(config.SKIN_READER)"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "False", out.stderr


def test_one_face_gives_four_grades(tmp_path):
    r = skin_reader.SkinReader(_file(tmp_path, {"acne": 0.2, "redness": 1.5, "pores": 4.0, "under_eye_darkness": 2.0}))
    got = r.read(FACE, LM)
    assert set(got) == set(USED) == set(skin_reader.WORDS) == set(skin_reader.READERS) == set(r.concerns)
    assert got["under_eye_darkness"]["display"] == "clearly darker than your cheeks"
    assert got["acne"]["display"] == "clear to mild" and got["acne"]["score"] < 25
    assert got["redness"]["display"] == "a little" and 25 <= got["redness"]["score"] < 50
    assert got["pores"]["display"] == "clearly visible" and got["pores"]["score"] >= 75
    assert r.read(FACE, None) == {}                                  # no eyes found: nothing to level the face by
    edge = skin_reader.SkinReader(_file(tmp_path, {"acne": 1.248})).read(FACE, LM)["acne"]
    assert (edge["score"], edge["display"]) == (25.0, "mild")          # the word belongs to the rounded score, as in the app


def test_the_photo_changes_the_answer(tmp_path):
    """The numbers really come from the picture: two different faces, two different sets of answers."""
    r = skin_reader.SkinReader(_file(tmp_path))
    other, lm = S.synthetic_face((40.0, 14.0, 20.0), scale=1.25)
    a, b = r.answers(skin_reader.crop(FACE, LM)), r.answers(skin_reader.crop(other, lm))
    assert a.shape == b.shape == (len(NAMES),) and np.isfinite(a).all() and not np.allclose(a, b, atol=1e-6)


def test_the_head_can_find_one_small_spot():
    """The point of this head over a plain average: one patch among 784 can decide the answer."""
    head = skin_reader.Head(1, 48, 16).eval()
    with torch.no_grad():
        head.q.fill_(1.0)
        head.k.weight.zero_(); head.k.bias.zero_(); head.k.weight[:, 0] = 5.0     # "look where number 0 is high"
        head.v.weight.zero_(); head.v.bias.zero_(); head.v.weight[:, 1] = 1.0     # "and report number 1"
        plain = torch.zeros(1, 784, 48); plain[..., 2] = 1.0
        spot = plain.clone(); spot[0, 300, 0] = 6.0; spot[0, 300, 1] = 6.0
        p = head.nf(spot)
        look = (head.q @ head.k(p).transpose(1, 2) / 4.0).softmax(-1)[0, 0]
    assert int(look.argmax()) == 300 and float(look.max()) > 0.5


def test_scores_only_go_up_with_the_grade():
    for name, (grades, scores) in skin_reader.SCORE_STEPS.items():
        assert list(grades) == sorted(set(grades)) and list(scores) == sorted(set(scores))
        assert (grades[0], grades[-1], scores[0], scores[-1]) == (0.0, 5.0, 0.0, 100.0)
        assert all(2 * g % 1 for g in grades[1:-1])                  # the graders used half steps; no limit sits on one
        assert len(skin_reader.WORDS[name]) == 4
        assert skin_reader.word(name, 100.0) == skin_reader.WORDS[name][3]
    # "clearly visible, about 7-15 or clusters" (3) is where the routine sends a person to a doctor; "a few" (2) is not
    acne = lambda grade: np.interp(grade, *skin_reader.SCORE_STEPS["acne"])
    assert acne(2.5) < recommend.ACNE_SCORE_SEVERE <= acne(3.0)
    assert acne(1.0) < recommend.ACNE_SCORE_ACTIVE <= acne(2.0)


def test_the_routine_names_the_same_number_as_the_card():
    acne = {"id": "acne", "type": "severity", "status": "ok", "score": 72.5, "category": "moderate"}
    said = str(recommend.recommend({"face_detected": True, "metrics": [acne]}))
    assert "breakout score 73/100" in said and "72/100" not in said       # the page rounds a half up too


def test_a_concern_that_is_not_in_the_file_keeps_its_old_way(tmp_path, monkeypatch):
    """Only what passed its test gets a scale in the file; the head may answer more than that."""
    path = _file(tmp_path)
    file = torch.load(path, weights_only=True)
    del file["maps"]["under_eye_darkness"]
    torch.save(file, path)
    beta = _analyzer(tmp_path, monkeypatch).analyze(FACE, overlays=False)["beta"]
    assert {k for k, v in beta.items() if v.get("reader")} == {"redness", "pores"}
    assert "darker_by_L" in beta["under_eye_darkness"]


def test_a_scale_the_server_has_no_words_for_is_refused(tmp_path):
    path = _file(tmp_path)
    file = torch.load(path, weights_only=True)
    file["maps"]["dark_spots"] = file["maps"]["acne"]
    torch.save(file, path)
    with pytest.raises(ValueError, match="dark_spots"):
        skin_reader.SkinReader(path)


def test_a_scan_uses_it_for_every_concern_in_the_file(tmp_path, monkeypatch):
    _file(tmp_path, {"acne": 1.6, "redness": 3.0, "pores": 0.1, "dark_spots": 2.0, "under_eye_darkness": 0.2})
    a = _analyzer(tmp_path, monkeypatch)
    assert a.loaded == ["skin_reader"] and "skin_reader" not in a.missing
    raw = a.analyze(FACE, overlays=False)
    assert raw["acne"]["reader"] == "acne-v2" and "probabilities" not in raw["acne"]
    assert raw["acne"]["confidence"] is None                         # none is made up
    env = schema.normalise(raw)
    m = {x["id"]: x for x in env["metrics"]}
    assert m["acne"]["reader"] == "acne-v2" and m["acne"]["category"] in ("clear", "mild")
    assert m["acne"]["score"] == raw["acne"]["score"]
    assert m["redness"]["display"] == "strong" and m["redness"]["type"] == "beta" and m["redness"]["validated"] is False
    assert m["pores"]["display"] == "hard to see"
    assert "reader" not in raw["beta"]["dark_spots"] and not m.get("dark_spots", {}).get("reader")      # still the rule
    assert m["under_eye_darkness"]["display"] == "not noticeably darker than your cheeks"
    assert all(m[k]["reader"] == skin_reader.READERS[k] and m[k]["unit"] == "score, 0-100" for k in USED[1:])
    assert "AI graders" in m["acne"]["label_provenance"] and "AI graders" in m["redness"]["label_provenance"]
    assert env["models"]["acne"] == schema.READER_CARD["acne"]
    assert "skin_reader" in raw["_timing_ms"]


def test_the_metric_list_describes_what_is_really_used(monkeypatch):
    from serve import config
    for on, words in ((True, "AI graders"), (False, "ACNE04")):
        monkeypatch.setattr(config, "SKIN_READER", on)
        c = schema.catalogue()
        assert words in next(m for m in c["metrics"] if m["id"] == "acne")["label_provenance"]
        assert ("AI graders" in str([m for m in c["rule_based"] if m["id"] in ("redness", "pores")])) is on


def test_without_eyes_the_old_ways_are_used(tmp_path, monkeypatch):
    _file(tmp_path)
    a = _analyzer(tmp_path, monkeypatch, landmarks=None)
    raw = a.analyze(FACE, overlays=False)
    assert "acne" not in raw                                          # no acne model in this folder either
    assert all("reader" not in v for v in raw["beta"].values())


@pytest.mark.parametrize("content", [None, b"not a file torch can read"])
def test_missing_or_broken_file_does_not_stop_the_server(tmp_path, monkeypatch, content):
    if content is not None:
        (tmp_path / skin_reader.FILE_NAME).write_bytes(content)
    with pytest.warns(UserWarning, match="skin_reader"):
        a = _analyzer(tmp_path, monkeypatch)
    assert a.skin_reader is None and "skin_reader" in a.missing
    assert a.analyze(FACE, overlays=False)["status"] == "success"


def test_a_failed_reading_does_not_lose_the_scan(tmp_path, monkeypatch):
    _file(tmp_path)
    a = _analyzer(tmp_path, monkeypatch)
    monkeypatch.setattr(a.skin_reader, "read", lambda *x: 1 / 0)
    with pytest.warns(UserWarning, match="failed on this photo"):
        assert a.analyze(FACE, overlays=False)["status"] == "success"


def test_switched_off_nothing_changes(tmp_path, monkeypatch):
    _file(tmp_path)
    a = _analyzer(tmp_path, monkeypatch, on=False)
    assert a.skin_reader is None and "skin_reader" not in a.loaded + a.missing
    raw = a.analyze(FACE, overlays=False)
    assert "reader" not in str(raw.get("beta"))


def test_switching_it_on_counts_as_another_release(tmp_path, monkeypatch):
    """The dashboard warns when two scans come from different releases; the switch alone must do that."""
    pytest.importorskip("timm")
    from serve import config, model_release
    _file(tmp_path)
    names = []
    for on in (False, True):
        monkeypatch.setattr(config, "SKIN_READER", on)
        names.append(model_release.fingerprint(tmp_path))
    assert names[0] != names[1] and all(n.startswith("bundle-") for n in names)


# ---------------------------------------------------------------- trends across a change of model
def _scan(t, score, reader=None):
    acne = {"score": score, **({"reader": reader} if reader else {})}
    return {"scan_id": str(t), "created_at": t, "face_detected": True, "quality_usable": True,
            "metrics": {"acne": acne, "wrinkle": {"score": 40.0}, "age": {"value": 30}}}


def test_scores_made_in_two_ways_are_not_compared():
    p = progress.summarise([_scan(4, 52.0, "acne-v2"), _scan(3, 50.0, "acne-v2"), _scan(2, 12.0, "acne-v1"), _scan(1, 14.0)])
    a = p["metrics"]["acne"]
    assert a["points"] == 2 and a["first"] == 50.0 and a["older_scans_not_compared"] == 2
    assert a["change_since_first"]["verdict"] == "within_noise"       # not "worse" because the model changed
    assert [t["values"]["acne"] for t in p["timeline"]] == [None, None, 50.0, 52.0]
    assert p["metrics"]["wrinkle"]["points"] == 4 and "older_scans_not_compared" not in p["metrics"]["wrinkle"]


def test_a_change_limit_measured_with_another_reader_does_not_count(tmp_path, monkeypatch):
    f = tmp_path / "rep.json"
    monkeypatch.setenv("REPEATABILITY_PATH", str(f))
    acne = lambda reader: progress.summarise(                                          # noqa: E731
        [_scan(2, 35.0, reader), _scan(1, 40.0, reader)])["metrics"]["acne"]
    f.write_text('{"n_subjects": 6, "metrics": {"acne": {"noise_band": 2.0}}}')        # made before readers had names
    assert acne("acne-v1")["noise_band"] == acne(None)["noise_band"] == 2.0
    assert acne("acne-v2")["noise_band"] == progress.READER_BANDS["acne-v2"]
    assert acne("acne-v2")["change_since_first"]["verdict"] == "within_noise"
    f.write_text('{"n_subjects": 6, "readers": {"acne": "acne-v2"}, "metrics": {"acne": {"noise_band": 2.0}}}')
    assert acne("acne-v2")["noise_band"] == 2.0 and acne("acne-v1")["noise_band"] == progress.NOISE_BANDS["acne"]


def test_scans_from_before_readers_had_names_still_form_one_trend():
    a = progress.summarise([_scan(3, 20.0, "acne-v1"), _scan(2, 25.0), _scan(1, 45.0)])["metrics"]["acne"]
    assert a["points"] == 3 and a["change_since_first"]["verdict"] == "better"


def test_history_keeps_the_reader_name():
    raw = {"acne": {"grade": 0, "label": "mild", "probabilities": {"mild": 0.9, "moderate": 0.1}}}
    env = schema.normalise(raw)
    assert next(m for m in env["metrics"] if m["id"] == "acne")["reader"] == "acne-v1"
    assert store._summary(env)["metrics"]["acne"]["reader"] == "acne-v1"
    eyes = skin_reader.as_beta("under_eye_darkness", {"display": "x", "score": 40.0, "grade": 1.3})
    kept = store._summary(schema.normalise({"beta": {"under_eye_darkness": eyes}}))["metrics"]["under_eye_darkness"]
    assert kept["value"] == 40.0 and kept["reader"] == skin_reader.READERS["under_eye_darkness"]


def test_graded_dark_circles_form_a_trend_and_colour_measurements_do_not():
    def eyes(t, value, reader=None):
        scan = _scan(t, 20.0)
        scan["metrics"]["under_eye_darkness"] = {"value": value, "beta": True, **({"reader": reader} if reader else {})}
        return scan
    now = skin_reader.READERS["under_eye_darkness"]
    e = progress.summarise([eyes(3, 30.0, now), eyes(2, 45.0, now), eyes(1, 3.1)])["metrics"]["under_eye_darkness"]
    assert e["points"] == 2 and e["change_since_first"] == {"delta": -15.0, "verdict": "better"}
    assert "older_scans_not_compared" not in e                       # the colour measurement was never a score
    assert progress.summarise([eyes(2, 3.1), eyes(1, 9.0)])["metrics"]["under_eye_darkness"]["points"] == 0
    # a reader nobody measured the change limit of: the score is shown, a change is not
    e = progress.summarise([eyes(2, 70.0, "under-eye-v9"), eyes(1, 40.0, "under-eye-v9")])["metrics"]["under_eye_darkness"]
    assert (e["points"], e["latest"], e["noise_band"]) == (2, 70.0, None) and "change_since_first" not in e


def test_the_phone_app_uses_the_same_change_limits():
    dart = (ROOT / "mobile/lib/state/history.dart").read_text(encoding="utf-8")
    const = lambda name: {k: float(v) for k, v in re.findall(                          # noqa: E731
        r"'([\w-]+)': ([\d.]+)", re.search(name + r" = \{(.*?)\};", dart, re.S).group(1))}
    assert const("readerNoiseBands") == progress.READER_BANDS
    assert const("defaultNoiseBands") == {**progress.NOISE_BANDS, "t_zone": 5.0}
    assert set(progress.READER_BANDS) <= set(skin_reader.READERS.values())
