"""Deployment boundaries: no account caching, stale origins, or unsafe local defaults."""
import importlib.util
import sqlite3
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "vercel_test", Path(__file__).resolve().parents[1] / "deploy" / "vercel_test.py")
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def test_proxy_routes_include_root_and_preserve_paths():
    config = deploy.proxy_config("https://example.trycloudflare.com/")
    assert config["rewrites"] == [
        {"source": "/", "destination": "https://example.trycloudflare.com/"},
        {"source": "/:path+", "destination": "https://example.trycloudflare.com/:path+"},
    ]
    headers = {h["key"]: h["value"] for h in config["headers"][0]["headers"]}
    assert "no-store" in headers["Cache-Control"]
    assert headers["X-Robots-Tag"] == "noindex, nofollow"


@pytest.mark.parametrize("origin", [
    "http://example.com", "https://user:secret@example.com", "https://example.com/path",
    "https://example.com?token=secret", "https://example.com#fragment", "https://example.com:443",
])
def test_rejects_unsafe_tunnel_origins(origin):
    with pytest.raises(ValueError):
        deploy.proxy_config(origin)


def test_backend_overrides_inherited_development_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_ENABLED", "1")
    monkeypatch.setenv("API_KEYS", "private-old-key")
    monkeypatch.setenv("CORS_ORIGINS", "*")
    monkeypatch.setenv("SCAN_DB_PATH", "temporary-old-db")
    env = deploy.backend_env("skin-analyser-test.vercel.app", tmp_path)
    assert env["APP_ENV"] == "production"
    assert env["DOCS_ENABLED"] == "0"
    assert env["SESSION_COOKIE_SECURE"] == "1"
    assert env["API_KEYS"] == "" and env["CORS_ORIGINS"] == ""
    assert env["SUBJECT_HISTORY_ENABLED"] == "0"
    assert env["SCAN_DB_PATH"] == str(tmp_path / "scans.db")
    assert "*" not in env["ALLOWED_HOSTS"]


def test_preserves_legacy_accounts_once_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    legacy = tmp_path / ".test-tmp" / "vercel-test"
    legacy.mkdir(parents=True)
    with sqlite3.connect(legacy / "scans.db") as db:
        db.execute("CREATE TABLE accounts (name TEXT)")
        db.execute("INSERT INTO accounts VALUES ('existing-user')")
    destination = tmp_path / "durable"
    deploy.initialize_data_dir(destination)
    with sqlite3.connect(destination / "scans.db") as db:
        assert db.execute("SELECT name FROM accounts").fetchone() == ("existing-user",)
        db.execute("UPDATE accounts SET name='updated-user'")
    deploy.initialize_data_dir(destination)
    with sqlite3.connect(destination / "scans.db") as db:
        assert db.execute("SELECT name FROM accounts").fetchone() == ("updated-user",)
