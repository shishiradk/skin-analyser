"""The consent-based collection / grading kit (collect/app.py) and rater agreement."""
from __future__ import annotations

import csv
import importlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from eval import rater_agreement as RA
from eval import synthetic_face as S


@pytest.fixture
def kit(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLECT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("COLLECT_ADMIN_TOKEN", "secret-token")
    import collect.app as m
    m = importlib.reload(m)
    return m, TestClient(m.app), tmp_path / "data"


def _consent(c, **kw):
    body = {"adult": True, "agree_collection": True, "agree_training": True, "age_band": "25-34",
            "region": "Sub-Saharan Africa", "self_tone_monk": "8", "sun_reaction": "never burns"}
    body.update(kw)
    return c.post("/api/consent", json=body)


def test_pages_render(kit):
    _, c, _ = kit
    assert "18 or older" in c.get("/").text
    assert c.get("/?lang=zz").status_code == 200          # unknown language falls back to English
    assert "deletion code" in c.get("/capture").text
    assert "Dark circles" in c.get("/label").text


def test_consent_requires_all_three_boxes(kit):
    _, c, _ = kit
    assert _consent(c, adult=False).status_code == 400
    assert _consent(c, agree_training=False).status_code == 400
    r = _consent(c)
    assert r.status_code == 200 and r.json()["participant_id"] and r.json()["deletion_code"]


def test_consent_record_holds_no_code_and_no_identity(kit):
    _, c, data = kit
    r = _consent(c, city="Kathmandu").json()
    rec = json.loads((data / "participants.jsonl").read_text().splitlines()[0])
    assert r["deletion_code"] not in json.dumps(rec)
    assert "name" not in rec and "email" not in rec


def test_photo_without_face_is_refused_with_a_hint(kit):
    _, c, data = kit
    pid = _consent(c).json()["participant_id"]
    buf = io.BytesIO()
    from PIL import Image
    Image.fromarray(np.full((400, 400, 3), 140, np.uint8)).save(buf, format="JPEG")
    r = c.post("/api/photo", data={"participant_id": pid}, files={"file": ("a.jpg", buf.getvalue(), "image/jpeg")})
    assert r.json()["accepted"] is False and r.json()["hint"]
    assert not list((data / "images").glob("*.jpg"))


def test_unknown_participant(kit):
    _, c, _ = kit
    r = c.post("/api/photo", data={"participant_id": "nope"}, files={"file": ("a.jpg", b"x", "image/jpeg")})
    assert r.status_code == 404


def _plant_photo(m, data, pid, n=1):
    sr = (m._participant(pid) or {}).get("self_reported", {})
    img, lm = S.synthetic_face(scale=2.0)
    fname = f"{pid}_{n}.jpg"
    (data / "images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(data / "images" / fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    m._append("photos", {"participant_id": pid, "file": fname, "taken_at": 0, "landmarks": lm.tolist(),
                         "self_reported": sr})
    return fname


def test_admin_endpoints_need_the_token(kit):
    _, c, _ = kit
    assert c.get("/api/export?token=wrong").status_code == 403
    assert c.get("/api/next?token=&rater=R1").status_code == 403


def test_grade_export_and_delete(kit):
    m, c, data = kit
    r = _consent(c).json()
    pid, code = r["participant_id"], r["deletion_code"]
    f1 = _plant_photo(m, data, pid, 1)
    nxt = c.get("/api/next?token=secret-token&rater=R1").json()
    assert nxt["file"] == f1
    for kind in ("strip", "face"):
        s = c.get(f"/api/{kind}/{f1}?token=secret-token")
        assert s.status_code == 200 and s.headers["content-type"] == "image/jpeg"
    g = {"dark_circles": 2, "puffiness": 1, "dark_spots": 0, "redness": 3, "pores": 1, "acne": 4}
    assert c.post("/api/label", json={"token": "secret-token", "rater": "R1", "file": f1, **g}).json()["saved"]
    assert c.post("/api/label", json={"token": "secret-token", "rater": "R2", "file": f1,
                                      **{**g, "dark_circles": 9}}).status_code == 400
    assert c.post("/api/label", json={"token": "secret-token", "rater": "R2", "file": f1,
                                      "dark_circles": 1}).status_code == 400   # all six needed
    assert c.get("/api/next?token=secret-token&rater=R1").json()["done"] is True
    csv_text = c.get("/api/export?token=secret-token").text
    head, row = csv_text.splitlines()[:2]
    assert head.startswith("file,participant_id,rater,dark_circles,puffiness,dark_spots,redness,pores,acne,")
    assert row == f"{f1},{pid},R1,2,1,0,3,1,4,,8,VI,Sub-Saharan Africa"
    st = c.get("/api/stats?token=secret-token").json()
    assert st["monk_groups"]["8-10"]["people"] == 1 and st["by_region"] == {"Sub-Saharan Africa": 1}
    d = c.post("/api/delete", json={"deletion_code": code}).json()
    assert d["deleted"] and d["photos_removed"] == 1
    assert not (data / "images" / f1).exists()
    assert f1 not in c.get("/api/export?token=secret-token").text
    assert c.post("/api/delete", json={"deletion_code": code}).status_code == 404


def test_every_grade_has_a_place_on_the_page_and_in_the_checks():
    from collect import app as A
    page = (Path(A.__file__).parent / "pages" / "label.html").read_text(encoding="utf-8")
    assert set(A.GRADES) == set(A.EYE_ATTRS + A.FACE_ATTRS) == set(RA.ATTRS)
    for k, words in A.GRADES.items():
        assert f'id="g_{k}"' in page, k                       # without it the page stops working
        assert [w[0] for w in words] == list("01234"), k


def test_alpha_perfect_and_random():
    perfect = {str(i): [i % 5, i % 5, i % 5] for i in range(40)}
    assert RA.krippendorff_interval(perfect) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    noise = {str(i): list(rng.integers(0, 5, 2)) for i in range(400)}
    assert abs(RA.krippendorff_interval(noise)) < 0.15


def test_weighted_kappa_known_value():
    a = [0, 1, 2, 3, 4] * 4
    assert RA.weighted_kappa(a, a) == pytest.approx(1.0)


def test_rater_agreement_cli(tmp_path):
    p = tmp_path / "labels.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "participant_id", "rater", "dark_circles", "puffiness", "cannot_grade"])
        for i in range(30):
            w.writerow([f"f{i}.jpg", "p", "R1", i % 5, i % 3, ""])
            w.writerow([f"f{i}.jpg", "p", "R2", i % 5, (i + 1) % 3, ""])
    out = tmp_path / "rep.json"
    mean = tmp_path / "mean.csv"
    RA.main([str(p), "--out", str(out), "--mean", str(mean)])
    rep = json.loads(out.read_text())
    assert rep["attributes"]["dark_circles"]["verdict"] == "OK to train"
    assert rep["attributes"]["puffiness"]["verdict"].startswith("DO NOT TRAIN")
    assert len(mean.read_text().splitlines()) == 31


def test_rater_agreement_flags_a_weak_skin_tone_group(tmp_path):
    p = tmp_path / "labels.csv"
    rng = np.random.default_rng(1)
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "participant_id", "rater", "dark_circles", "puffiness", "dark_spots",
                    "redness", "pores", "cannot_grade", "monk", "fitzpatrick_self", "region"])
        for i in range(160):
            monk = 2 if i < 80 else 9
            g = i % 5
            other = g if monk == 2 else int(rng.integers(0, 5))      # raters agree only on light skin
            w.writerow([f"f{i}.jpg", "p", "R1", g, g, g, g, g, "", monk, "", ""])
            w.writerow([f"f{i}.jpg", "p", "R2", g, g, g, other, g, "", monk, "", ""])
    out = tmp_path / "rep.json"
    RA.main([str(p), "--out", str(out)])
    red = json.loads(out.read_text())["attributes"]["redness"]
    assert red["by_monk_group"]["1-3"]["alpha_interval"] == pytest.approx(1.0)
    assert "8-10" in red["monk_groups_below_bar"]
    assert red["verdict"].startswith("FIX GRADING") or red["verdict"].startswith("DO NOT TRAIN")


def test_per_tone_report_catches_a_group_gap():
    from eval import per_tone_report as PT
    rng = np.random.default_rng(0)
    rows = []
    for g, err in (("1-3", 0.3), ("4-5", 0.3), ("6-7", 0.35), ("8-10", 1.2)):
        for i in range(60):
            t = float(rng.integers(0, 5))
            rows.append({"true": t, "pred": t + rng.choice([-1, 1]) * err, "group": g, "pid": f"{g}-{i}"})
    rep = PT.report(rows)
    assert rep["verdict"] == "FAIL" and any("8-10" in r for r in rep["reasons"])
    fair = [dict(r, pred=r["true"] + 0.3) for r in rows]
    assert PT.report(fair)["verdict"] == "PASS"
