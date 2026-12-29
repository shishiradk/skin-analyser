"""
Skin type is off by default (serve/config.py SKIN_TYPE_ENABLED): the deployed model was right
36.5% of the time on 584 photos it had never seen. These tests keep it from coming back through
another door: the scan, the metric list, the routine wording or the public pages.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import serve.analyzer as analyzer
from serve import config, schema
from serve.recommend import recommend
from tests.test_overlay import BOX, SYNTH, StubRegions, StubWrinkle

SERVE = Path(__file__).resolve().parents[1] / "serve"


def _switch(monkeypatch, on: bool) -> None:
    for c in (config, analyzer.config):
        monkeypatch.setattr(c, "SKIN_TYPE_ENABLED", on)


def _scan(tmp_path, monkeypatch):
    a = analyzer.SkinAnalyzer(checkpoint_dir=str(tmp_path))
    a.models = {"skin_type": object(), "wrinkle": StubWrinkle().eval(), "oily_seg": StubRegions().eval()}
    a.sizes = {"skin_type": 224, "wrinkle": 256, "oily_seg": 128}
    a.loaded, a.missing = list(a.models), []
    monkeypatch.setattr(a, "_detect_face", lambda img: (BOX, None))
    monkeypatch.setattr(a, "_classify", lambda *args: {
        "class_index": 0, "label": "oily", "confidence": 0.99, "low_confidence": False,
        "probabilities": {"oily": 0.99, "dry": 0.005, "normal": 0.005}})
    return a.analyze(SYNTH)


def test_off_unless_the_environment_says_otherwise(monkeypatch):
    import importlib.util
    for value, expected in ((None, False), ("0", False), ("", False), ("1", True), ("true", True)):
        if value is None:
            monkeypatch.delenv("SKIN_TYPE_ENABLED", raising=False)
        else:
            monkeypatch.setenv("SKIN_TYPE_ENABLED", value)
        spec = importlib.util.spec_from_file_location("config_copy", SERVE / "config.py")
        copy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copy)
        assert copy.SKIN_TYPE_ENABLED is expected, value


@pytest.mark.parametrize("on", [False, True])
def test_scan_carries_skin_type_only_when_switched_on(tmp_path, monkeypatch, on):
    _switch(monkeypatch, on)
    raw = _scan(tmp_path, monkeypatch)
    assert ("skin_type" in raw) is on
    assert ("skin_type" in raw["overlays"]["no_map"]) is on
    assert ("for_skin_type_see" in raw["oily_regions"]) is on
    assert ("skin_type" in [m["id"] for m in schema.normalise(raw)["metrics"]]) is on


def test_metric_list_says_why_it_is_withheld(monkeypatch):
    _switch(monkeypatch, False)
    c = schema.catalogue()
    assert "skin_type" not in [m["id"] for m in c["metrics"]]
    assert [w["id"] for w in c["withheld"]] == ["skin_type"]
    assert "36.5%" in c["withheld"][0]["validation"]
    _switch(monkeypatch, True)
    c = schema.catalogue()
    assert "skin_type" in [m["id"] for m in c["metrics"]] and c["withheld"] == []


def test_routine_still_has_a_moisturiser_without_skin_type(tmp_path, monkeypatch):
    _switch(monkeypatch, False)
    text = str(recommend(schema.normalise(_scan(tmp_path, monkeypatch))))
    assert "moisturizer_basic" in text and "see not_used" not in text


def test_pages_do_not_promise_a_skin_type():
    pages = (SERVE / "pages.py").read_text(encoding="utf-8")
    ui = (SERVE / "ui.html").read_text(encoding="utf-8")
    assert "<span>Skin type</span>" not in pages
    assert "includes skin type" not in pages and "covers skin type" not in pages
    assert "five specialist" not in (pages + ui).lower()
    assert "90.95" not in pages + ui
