"""Production safety contracts beyond happy-path inference."""
import asyncio
import threading
import numpy as np
import pytest
from tests.conftest import FakeAnalyzer

PROD = {"APP_ENV": "production", "PUBLIC_SCANS": "1", "SUBJECT_HISTORY_ENABLED": "0",
        "DOCS_ENABLED": "0", "ALLOWED_HOSTS": "testserver,localhost"}


def test_production_readiness_and_host_checks(make_client):
    c = make_client(PROD)
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/", headers={"Host": "evil.example"}).status_code == 400
    assert c.get("/docs").status_code == 404


def test_partial_models_are_not_ready_in_production(make_client, monkeypatch):
    monkeypatch.setattr(FakeAnalyzer, "loaded", ["skin_type"])
    client = make_client(PROD)
    assert client.get("/health").status_code == 503
    assert client.get("/v2/queue").status_code == 503
    assert client.get("/").status_code == 200


def test_background_loading_keeps_site_available_and_scans_closed(make_client, monkeypatch):
    import time
    entered, release = threading.Event(), threading.Event()
    original = FakeAnalyzer.__init__

    def slow_init(self, *args, **kwargs):
        entered.set()
        release.wait(5)
        original(self, *args, **kwargs)

    monkeypatch.setattr(FakeAnalyzer, "__init__", slow_init)
    client = make_client({**PROD, "BACKGROUND_MODEL_LOADING": "1"})
    try:
        assert entered.wait(2)
        assert client.get("/").status_code == 200
        assert client.get("/live").json() == {"status": "ok"}
        assert client.get("/health").status_code == 503
        response = client.post("/v2/scans", files={"file": ("face.jpg", b"image", "image/jpeg")})
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "15"
        release.set()
        for _ in range(100):
            if client.get("/health").status_code == 200:
                break
            time.sleep(.01)
        assert client.get("/health").status_code == 200
    finally:
        release.set()


def test_failed_background_loading_keeps_site_available(make_client, monkeypatch):
    def broken_init(*args, **kwargs):
        raise RuntimeError("private initialization detail")
    monkeypatch.setattr(FakeAnalyzer, "__init__", broken_init)
    client = make_client({**PROD, "BACKGROUND_MODEL_LOADING": "1"})
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "not_ready"}
    assert client.get("/v2/queue").status_code == 503


def test_production_requires_explicit_access_mode(make_client):
    with pytest.raises(RuntimeError, match="API_KEYS"):
        make_client({**PROD, "PUBLIC_SCANS": "0"})


def test_production_rejects_subject_history(make_client):
    with pytest.raises(RuntimeError, match="history"):
        make_client({**PROD, "SUBJECT_HISTORY_ENABLED": "1"})


def test_production_rejects_placeholder_keys(make_client):
    with pytest.raises(RuntimeError, match="strong random"):
        make_client({**PROD, "API_KEYS": "change-me-to-a-long-random-string"})


def test_upload_gate_bounds_chunked_body_before_parser():
    from serve.security import UploadGateMiddleware
    called = []
    sent = []
    async def app(*args):
        called.append(True)
    async def run():
        messages = iter([{"type": "http.request", "body": b"123", "more_body": True},
                         {"type": "http.request", "body": b"456", "more_body": False}])
        async def receive():
            return next(messages)
        async def send(message):
            sent.append(message)
        gate = UploadGateMiddleware(app, max_bytes=5)
        scope = {"type": "http", "method": "POST", "path": "/v2/scans",
                 "headers": [(b"content-type", b"multipart/form-data; boundary=x")]}
        await gate(scope, receive, send)
        assert gate.active == 0
    asyncio.run(run())
    assert not called
    assert sent[0]["status"] == 413


def test_queue_memory_budget_and_callback_recovery():
    from serve.inference_queue import InferenceQueue
    entered = threading.Event()
    release = threading.Event()
    failures = []
    def analyze(image):
        entered.set()
        release.wait(3)
        return {}
    def fail_callback(*args):
        raise RuntimeError("simulated persistence failure")
    image = np.zeros((10, 10, 3), np.uint8)
    q = InferenceQueue(analyze, fail_callback, lambda *args: failures.append(args), max_bytes=image.nbytes)
    try:
        q.submit("one", image)
        assert entered.wait(2)
        with pytest.raises(InferenceQueue.Full):
            q.submit("two", image)
        release.set()
        assert q.wait("one", 3)
        assert failures and q._workers[0].is_alive()
    finally:
        release.set()
        q.close()
    assert q.stats()["image_bytes"] == 0
    with pytest.raises(InferenceQueue.Full):
        q.submit("closed", image)


def test_expired_anonymous_result_cannot_be_polled(make_client):
    import time
    make_client()
    from serve import store
    jid = store.create_job()
    store.finish_job(jid, {})
    store._jobs[jid]["finished_at"] = time.time() - store.JOB_TTL_SECONDS - 1
    assert store.get_job(jid) is None


def test_failed_erasure_returns_generic_error_with_security_headers(make_client, monkeypatch):
    c = make_client()
    from serve import store
    def broken_database():
        raise RuntimeError("sensitive internal database path")
    monkeypatch.setattr(store, "_conn", broken_database)
    response = c.delete("/v2/subjects/test")
    assert response.status_code == 500
    assert "sensitive" not in response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"]
