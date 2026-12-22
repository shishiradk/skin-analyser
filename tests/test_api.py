"""
API contract and production-hardening tests. No model weights required (see conftest.py).

Each test names the guarantee it protects. If one of these fails, the app in the store has
been broken - so they run on every push and gate every deploy.
"""
from __future__ import annotations

import time

from tests.conftest import png_bytes

FILE = {"file": ("a.png", png_bytes(), "image/png")}


def _wait_ready(c, scan_id, headers=None, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = c.get(f"/v2/scans/{scan_id}", headers=headers or {}).json()
        if p["status"] != "pending":
            return p
        time.sleep(0.05)
    raise AssertionError("scan never finished")


# --------------------------------------------------------------------------- basics
def test_health_reports_models_queue_storage_config(make_client):
    c = make_client()
    r = c.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and len(d["loaded"]) == 5
    assert set(d["queue"]) >= {"pending", "running", "avg_seconds"}
    assert isinstance(d["storage"]["storage_is_ephemeral"], bool)
    assert d["storage"]["retention_days"] == 365
    assert d["config"]["auth_required"] is False


def test_ephemeral_storage_is_detected_from_the_path(make_client):
    make_client()
    from serve.store import _is_ephemeral_path as eph
    assert eph("/tmp/skin_analyser_scans.db") is True             # the free Space
    assert eph(r"C:\Users\x\AppData\Local\Temp\scans.db") is True  # Windows temp
    assert eph("/data/scans.db") is False                          # a mounted volume
    assert eph("/var/lib/skin/scans.db") is False


def test_every_response_carries_request_id_and_version(make_client):
    c = make_client()
    r = c.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"                # echoed
    assert r.headers["X-API-Version"]
    r2 = c.get("/health")
    assert len(r2.headers["X-Request-ID"]) >= 8                 # generated


def test_bad_upload_is_400_and_oversize_is_413(make_client):
    c = make_client()
    assert c.post("/analyze", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
    assert c.post("/analyze", files={"file": ("x.png", b"", "image/png")}).status_code == 400
    big = {"file": ("x.png", b"\x89PNG" + b"0" * (13 * 1024 * 1024), "image/png")}
    assert c.post("/analyze", files=big).status_code == 413


# --------------------------------------------------------------------------- v1 + v2 flows
def test_v1_returns_raw_shape_through_the_queue(make_client):
    c = make_client()
    r = c.post("/analyze", files=FILE)
    assert r.status_code == 200
    d = r.json()
    assert d["age"]["predicted_age"] == 31.4 and d["wrinkle"]["label"] == "mild"
    assert "image_quality" in d and "_loaded" in d


def test_v2_submit_poll_ready_envelope(make_client):
    c = make_client()
    s = c.post("/v2/scans", files=FILE)
    assert s.status_code == 202
    body = s.json()
    assert body["status"] == "pending" and "scan_id" in body
    assert body["queue"]["ahead"] == 0 and body["queue"]["eta_seconds"] > 0
    p = _wait_ready(c, body["scan_id"])
    assert p["status"] == "ready"
    res = p["result"]
    assert res["schema_version"] == "2.0"
    ids = {m["id"]: m for m in res["metrics"]}
    assert set(ids) == {"acne", "skin_type", "wrinkle", "age", "t_zone",
                        "skin_tone", "under_eye_darkness"}   # rule-based: tone + one ok beta check
    assert ids["age"]["type"] == "scalar" and ids["age"]["value"] == 31
    assert ids["acne"]["type"] == "severity" and ids["acne"]["grade_label"] == "moderate"
    assert "disclaimer" in res


def test_v2_format_raw_returns_v1_shape_for_the_test_page(make_client):
    c = make_client()
    sid = c.post("/v2/scans", files=FILE).json()["scan_id"]
    _wait_ready(c, sid)
    raw = c.get(f"/v2/scans/{sid}?format=raw").json()["result"]
    assert "predicted_age" in raw["age"]                        # raw, not the envelope
    v2 = c.get(f"/v2/scans/{sid}").json()["result"]
    assert "metrics" in v2                                       # default unchanged


def test_unknown_scan_is_404(make_client):
    c = make_client()
    assert c.get("/v2/scans/doesnotexist").status_code == 404


def test_subject_id_length_validated(make_client):
    c = make_client()
    r = c.post("/v2/scans", files=FILE, data={"subject_id": "x" * 129})
    assert r.status_code == 400


# --------------------------------------------------------------------------- queue behaviour
def test_queue_reports_position_and_serialises(make_client):
    c = make_client(delay=0.3)
    ids = [c.post("/v2/scans", files=FILE).json() for _ in range(4)]
    aheads = [b["queue"]["ahead"] for b in ids]
    assert aheads == [0, 1, 2, 3], aheads                        # strict FIFO positions
    last = c.get(f"/v2/scans/{ids[3]['scan_id']}").json()
    assert last["status"] == "pending" and last["queue"]["ahead"] >= 1
    for b in ids:
        assert _wait_ready(c, b["scan_id"])["status"] == "ready"
    assert c.get("/v2/queue").json()["pending"] == 0


def test_queue_full_is_429_with_retry_after(make_client):
    c = make_client(env={"MAX_QUEUE": "2"}, delay=0.5)
    codes = [c.post("/v2/scans", files=FILE).status_code for _ in range(5)]
    assert codes[0] == 202 and 429 in codes, codes
    r = c.post("/v2/scans", files=FILE)
    if r.status_code == 429:
        assert "Retry-After" in r.headers
        assert r.json()["detail"]["pending"] >= 2


# --------------------------------------------------------------------------- auth + limits
def test_auth_required_when_keys_set_but_health_stays_open(make_client):
    c = make_client(env={"API_KEYS": "k1,k2"})
    assert c.get("/health").status_code == 200
    assert c.get("/health").json()["config"]["auth_required"] is True
    assert c.post("/v2/scans", files=FILE).status_code == 401
    assert c.post("/v2/scans", files=FILE, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/v2/subjects/s/scans").status_code == 401
    assert c.delete("/v2/subjects/s").status_code == 401
    ok = c.post("/v2/scans", files=FILE, headers={"X-API-Key": "k2"})   # either key works
    assert ok.status_code == 202


def test_rate_limit_is_429_with_retry_after(make_client):
    c = make_client(env={"RATE_LIMIT_PER_MINUTE": "3"})
    codes = [c.post("/v2/scans", files=FILE).status_code for _ in range(5)]
    assert codes[:3] == [202, 202, 202] and codes[3] == 429, codes
    r = c.post("/v2/scans", files=FILE)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_rate_limit_is_per_client(make_client):
    c = make_client(env={"API_KEYS": "a,b", "RATE_LIMIT_PER_MINUTE": "1"})
    assert c.post("/v2/scans", files=FILE, headers={"X-API-Key": "a"}).status_code == 202
    assert c.post("/v2/scans", files=FILE, headers={"X-API-Key": "a"}).status_code == 429
    assert c.post("/v2/scans", files=FILE, headers={"X-API-Key": "b"}).status_code == 202


# --------------------------------------------------------------------------- user data
def test_subject_history_export_and_delete(make_client):
    c = make_client()
    for _ in range(2):
        sid = c.post("/v2/scans", files=FILE, data={"subject_id": "user-42"}).json()["scan_id"]
        _wait_ready(c, sid)
    h = c.get("/v2/subjects/user-42/scans").json()
    assert len(h["scans"]) == 2 and h["scans"][0]["metrics"]["age"]["value"] == 31
    assert "face_detected" in h["scans"][0]
    e = c.get("/v2/subjects/user-42/export").json()
    assert e["count"] == 2 and e["retention_days"] == 365
    for row in e["scans"]:                                       # scores only, never pixels
        assert "image" not in str(row).lower() or "image_quality" in str(row)
        assert "probabilities" not in str(row)
    d = c.delete("/v2/subjects/user-42")
    assert d.status_code == 200 and d.json()["deleted"] == 2
    assert c.get("/v2/subjects/user-42/scans").json()["scans"] == []
    assert c.get("/v2/subjects/user-42/export").json()["count"] == 0


def test_delete_drops_in_flight_scan_for_that_subject(make_client):
    c = make_client(delay=0.4)
    sid = c.post("/v2/scans", files=FILE, data={"subject_id": "gone"}).json()["scan_id"]
    c.delete("/v2/subjects/gone")
    assert c.get(f"/v2/scans/{sid}").status_code == 404          # cannot be resurrected


def test_history_pruned_by_retention(make_client, tmp_path):
    c = make_client(env={"HISTORY_RETENTION_DAYS": "1"})
    import sqlite3, time as _t
    sid = c.post("/v2/scans", files=FILE, data={"subject_id": "old"}).json()["scan_id"]
    _wait_ready(c, sid)
    with sqlite3.connect(str(tmp_path / "scans.db")) as db:      # age the row by 2 days
        db.execute("UPDATE scans SET created_at=?", (_t.time() - 2 * 86400,))
    import serve.store as store
    assert store.prune_history() == 1
    assert c.get("/v2/subjects/old/scans").json()["scans"] == []


# --------------------------------------------------------------------------- surface toggles
def test_docs_and_ui_can_be_disabled(make_client):
    c = make_client(env={"DOCS_ENABLED": "0", "UI_ENABLED": "0"})
    assert c.get("/docs").status_code == 404
    assert c.get("/openapi.json").status_code == 404
    assert c.get("/").status_code == 404
    assert c.get("/health").status_code == 200


def test_docs_and_ui_on_by_default(make_client):
    c = make_client()
    assert c.get("/docs").status_code == 200
    assert c.get("/").status_code == 200 and "text/html" in c.get("/").headers["content-type"]


def test_metrics_catalogue_lists_not_measured(make_client):
    c = make_client()
    d = c.get("/v2/metrics").json()
    assert "not_measured" in d and len(d["not_measured"]) >= 5


# --------------------------------------------------------------------------- face-map overlay
def test_overlay_reaches_v1_and_v2_but_never_history(make_client):
    c = make_client()
    v1 = c.post("/analyze", files=FILE).json()
    assert v1["overlays"]["layers"][0]["png"].startswith("data:image/png;base64,")
    sid = c.post("/v2/scans", files=FILE, data={"subject_id": "map-1"}).json()["scan_id"]
    v2 = _wait_ready(c, sid)["result"]
    assert v2["overlays"]["layers"][0]["id"] == "wrinkle"        # the envelope carries it
    stored = str(c.get("/v2/subjects/map-1/export").json())
    assert "overlays" not in stored and "base64" not in stored   # masks are never persisted


def test_exif_rotation_is_applied_before_analysis(make_client):
    """A phone portrait arrives as landscape pixels + an EXIF 'rotate 90' tag. The browser
    shows it upright; the server must analyse it upright too, or the face map lands sideways."""
    import io

    import numpy as np
    from PIL import Image

    im = Image.fromarray(np.full((40, 120, 3), 90, np.uint8))     # stored 120 wide x 40 tall
    exif = Image.Exif()
    exif[0x0112] = 6                                             # Orientation: rotate 90 CW
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    c = make_client()
    d = c.post("/analyze", files={"file": ("p.jpg", buf.getvalue(), "image/jpeg")}).json()
    assert d["_size"] == [120, 40]                               # h, w: upright portrait
    assert d["overlays"]["image_size"] == [40, 120]
