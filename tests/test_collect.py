"""The consent-based collection / grading kit (collect/app.py) and rater agreement."""
from __future__ import annotations

import csv
import importlib
import io
import json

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
    body = {"adult": True, "agree_collection": True, "agree_training": True, "age_band": "25-34"}
    body.update(kw)
    return c.post("/api/consent", json=body)


def test_pages_render(kit):
    _, c, _ = kit
    assert "18 years old" in c.get("/").text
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
    img, lm = S.synthetic_face(scale=2.0)
    fname = f"{pid}_{n}.jpg"
    (data / "images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(data / "images" / fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    m._append("photos", {"participant_id": pid, "file": fname, "taken_at": 0, "landmarks": lm.tolist()})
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
    s = c.get(f"/api/strip/{f1}?token=secret-token")
    assert s.status_code == 200 and s.headers["content-type"] == "image/jpeg"
    assert c.post("/api/label", json={"token": "secret-token", "rater": "R1", "file": f1,
                                      "dark_circles": 2, "puffiness": 1}).json()["saved"]
    assert c.post("/api/label", json={"token": "secret-token", "rater": "R2", "file": f1,
                                      "dark_circles": 9, "puffiness": 1}).status_code == 400
    assert c.get("/api/next?token=secret-token&rater=R1").json()["done"] is True
    csv_text = c.get("/api/export?token=secret-token").text
    assert f"{f1},{pid},R1,2,1," in csv_text
    d = c.post("/api/delete", json={"deletion_code": code}).json()
    assert d["deleted"] and d["photos_removed"] == 1
    assert not (data / "images" / f1).exists()
    assert f1 not in c.get("/api/export?token=secret-token").text
    assert c.post("/api/delete", json={"deletion_code": code}).status_code == 404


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
