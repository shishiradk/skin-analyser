"""Public-launch security regressions; no inference weights required."""
import io
from PIL import Image
from tests.conftest import png_bytes

FILE = {"file": ("a.png", png_bytes(), "image/png")}


def test_spoofed_identity_headers_do_not_bypass_limit(make_client):
    c = make_client({"RATE_LIMIT_PER_MINUTE": "1"})
    assert c.post("/v2/scans", files=FILE, headers={"X-API-Key": "invented-a", "X-Forwarded-For": "1.1.1.1"}).status_code == 202
    assert c.post("/v2/scans", files=FILE, headers={"X-API-Key": "invented-b", "X-Forwarded-For": "2.2.2.2"}).status_code == 429


def test_subject_data_disabled_for_public_launch(make_client):
    c = make_client({"SUBJECT_HISTORY_ENABLED": "0"})
    assert c.post("/v2/scans", files=FILE, data={"subject_id": "someone"}).status_code == 403
    for suffix in ("scans", "export", "progress"):
        assert c.get("/v2/subjects/someone/" + suffix).status_code == 403
    assert c.delete("/v2/subjects/someone").status_code == 403
    assert c.post("/v2/scans", files=FILE).status_code == 202


def test_security_headers_and_script_hash(make_client):
    import base64, hashlib, re
    c = make_client()
    r = c.get("/scan")
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    policy = r.headers["content-security-policy"]
    for script in re.findall(r"<script>(.*?)</script>", r.text, re.S):
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        assert "sha256-" + digest in policy
    assert "unsafe-inline" not in policy.split("script-src ")[1].split(";")[0]


def test_camera_assets_are_same_origin_and_wasm_allowed(make_client):
    c = make_client()
    assert c.get("/assets/camera-guide.js").status_code == 200
    assert c.get("/assets/camera-worker.js").status_code == 200
    assert c.get("/assets/vendor/face-detector.tflite").status_code == 200
    response = c.get("/assets/vendor/wasm/vision_wasm_internal.wasm")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/wasm"
    assert "worker-src 'self'" in c.get("/").headers["content-security-policy"]
    assert "'wasm-unsafe-eval'" in c.get("/").headers["content-security-policy"]


def test_request_id_is_sanitized(make_client):
    r = make_client().get("/health", headers={"X-Request-ID": "x" * 200})
    assert len(r.headers["x-request-id"]) <= 64


def test_reject_disguised_gif(make_client):
    buf = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buf, format="GIF")
    r = make_client().post("/analyze", files={"file": ("fake.png", buf.getvalue(), "image/png")})
    assert r.status_code == 400


def test_readiness_waits_for_history_persistence(make_client, monkeypatch):
    make_client()
    from serve import store
    jid = store.create_job("subject")
    observed = []
    monkeypatch.setattr(store, "_persist", lambda *args: observed.append(store._jobs[jid]["status"]))
    store.finish_job(jid, {"metrics": []})
    assert observed == ["pending"]
    assert store.get_job(jid)["status"] == "ready"


def test_preview_and_ingredient_bodies_are_bounded(make_client):
    c = make_client()
    big = {"file": ("a.jpg", b"x" * (2 * 1024 * 1024 + 1), "image/jpeg")}
    assert c.post("/v2/precheck", files=big).status_code == 413
    assert c.post("/v2/ingredients/check", json={"ingredients": "x" * 70_000}).status_code == 413
    assert c.post("/v2/ingredients/check", data={"ingredients": "Aqua"}).status_code == 415
    assert c.post("/v2/precheck", files=FILE).status_code == 200
    assert c.post("/v2/ingredients/check", json={"ingredients": "Aqua, Niacinamide"}).status_code == 200


def test_ingredient_check_ignores_another_accounts_scan(make_client):
    from tests.test_dashboard import completed_job, register
    c = make_client()
    owner = register(c, "scan_owner")
    from serve import accounts, store
    with accounts.connection() as db:
        owner_id = db.execute("SELECT id FROM accounts").fetchone()[0]
    jid = completed_job(owner_id)
    body = {"ingredients": "Aqua, Retinol", "scan_id": jid}
    assert owner and store.get_job(jid)["account_id"] == owner_id
    assert c.post("/v2/ingredients/check", json=body).json()["scan_used"] is True
    c.cookies.clear()
    assert c.post("/v2/ingredients/check", json=body).json()["scan_used"] is False
