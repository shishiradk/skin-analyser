"""Run the no-cost Vercel test site against this computer. Ctrl+C stops it."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def proxy_config(origin: str) -> dict:
    parsed = urllib.parse.urlsplit(origin)
    if (parsed.scheme != "https" or not parsed.hostname
            or parsed.username or parsed.password or parsed.port
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("Tunnel origin must be an HTTPS hostname without credentials or a path")
    origin = origin.rstrip("/")
    return {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "framework": None, "buildCommand": "", "outputDirectory": ".",
        "rewrites": [
            {"source": "/", "destination": origin + "/"},
            {"source": "/:path+", "destination": origin + "/:path+"},
        ],
        "headers": [{"source": "/:path*", "headers": [
            {"key": "Cache-Control", "value": "private, no-store, max-age=0"},
            {"key": "X-Robots-Tag", "value": "noindex, nofollow"},
        ]}],
    }


def backend_env(host: str, data_dir: Path) -> dict:
    env = os.environ.copy()
    env.update({
        "APP_ENV": "production", "PUBLIC_SCANS": "1", "API_KEYS": "",
        "DOCS_ENABLED": "0", "UI_ENABLED": "1", "BACKGROUND_MODEL_LOADING": "1",
        "SUBJECT_HISTORY_ENABLED": "0", "SESSION_COOKIE_SECURE": "1",
        "ALLOWED_HOSTS": f"{host},localhost,127.0.0.1", "CORS_ORIGINS": "",
        "SCAN_DB_PATH": str(data_dir / "scans.db"),
        "MAX_QUEUE": "2", "MAX_QUEUE_MIB": "128", "RATE_LIMIT_PER_MINUTE": "5",
        "INFERENCE_WORKERS": "1",
    })
    return env


def request(url: str, *, body: dict | None = None, origin: str | None = None):
    headers = {"Cache-Control": "no-cache"}
    if origin:
        headers["Origin"] = origin
    data = None if body is None else json.dumps(body).encode()
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def wait_for(check, seconds: int, processes=()):
    deadline = time.monotonic() + seconds
    last_error = "not ready"
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError("A service stopped; inspect the backend/tunnel logs")
        try:
            result = check()
            if result:
                return result
        except (OSError, ValueError) as error:
            last_error = str(error)
        time.sleep(1)
    raise RuntimeError(f"Timed out waiting for readiness: {last_error}")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def initialize_data_dir(data_dir: Path):
    """Preserve accounts from the earlier manual deployment without overwriting new data."""
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / "scans.db"
    legacy = ROOT / ".test-tmp" / "vercel-test" / "scans.db"
    if not destination.exists() and legacy.is_file() and legacy.resolve() != destination.resolve():
        with sqlite3.connect(legacy.as_uri() + "?mode=ro", uri=True) as source:
            with sqlite3.connect(destination) as target:
                source.backup(target)
        print("Preserved accounts from the earlier test deployment.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="skin-analyser-test")
    parser.add_argument("--scope", default="shishiradks-projects")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--cloudflared", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".local-data" / "vercel-test")
    parser.add_argument("--check", action="store_true", help="Check prerequisites without deploying")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.project):
        parser.error("Project must be a lowercase Vercel project name")
    if not 1024 <= args.port <= 65535:
        parser.error("Port must be between 1024 and 65535")
    vercel = shutil.which("vercel.cmd" if os.name == "nt" else "vercel")
    cloudflared = args.cloudflared or shutil.which("cloudflared")
    if not cloudflared:
        cloudflared = ROOT / ".test-tmp" / "tools" / "cloudflared.exe"
    if not vercel or not Path(cloudflared).is_file():
        parser.error("Install Vercel CLI and cloudflared, or pass --cloudflared PATH")
    missing = [name for name in ("uvicorn", "fastapi", "torch", "timm", "cv2",
                                "segmentation_models_pytorch", "firebase_admin")
               if importlib.util.find_spec(name) is None]
    if missing:
        parser.error("Missing runtime packages: " + ", ".join(missing))
    if not any((ROOT / "checkpoints").rglob("*.pt")):
        parser.error("Restore the model files into checkpoints/ first")
    subprocess.run([vercel, "whoami"], cwd=ROOT, check=True, timeout=60)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    if args.check:
        print("Prerequisites OK. No services started and no deployment made.", flush=True)
        return

    data_dir = args.data_dir.resolve()
    initialize_data_dir(data_dir)
    host = args.project + ".vercel.app"
    public_url = "https://" + host
    logs = data_dir / "logs"
    logs.mkdir(exist_ok=True)
    processes = []
    try:
        with (logs / "backend.log").open("w", encoding="utf-8") as backend_log, \
                (logs / "tunnel.log").open("w", encoding="utf-8") as tunnel_log:
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "serve.api:app", "--host", "127.0.0.1",
                 "--port", str(args.port), "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1"],
                cwd=ROOT, env=backend_env(host, data_dir), stdout=backend_log,
                stderr=subprocess.STDOUT, **flags))
            print("Starting backend; logs: " + str(logs), flush=True)
            wait_for(lambda: request(f"http://127.0.0.1:{args.port}/live")[0] == 200,
                     120, processes)
            processes.append(subprocess.Popen(
                [str(cloudflared), "tunnel", "--url", f"http://127.0.0.1:{args.port}",
                 "--http-host-header", host, "--protocol", "http2", "--no-autoupdate"],
                cwd=ROOT, stdout=tunnel_log, stderr=subprocess.STDOUT, **flags))

            def tunnel_origin():
                text = (logs / "tunnel.log").read_text(encoding="utf-8", errors="replace")
                match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", text)
                return match.group() if match else None

            origin = wait_for(tunnel_origin, 90, processes)
            print("Waiting for all scan models to load...", flush=True)
            wait_for(lambda: request(f"http://127.0.0.1:{args.port}/health")[0] == 200,
                     600, processes)
            wait_for(lambda: request(origin + "/health")[0] == 200, 60, processes)
            # Isolate from the repo: no git-author metadata, weights, photos, DB or secrets.
            # Windows CLI helpers can briefly retain handles after deployment exits.
            # A staging cleanup failure must not take the live backend offline.
            with tempfile.TemporaryDirectory(prefix="skin-analyser-vercel-",
                                             ignore_cleanup_errors=True) as staging:
                (Path(staging) / "vercel.json").write_text(
                    json.dumps(proxy_config(origin), indent=2) + "\n", encoding="utf-8")
                for command in (
                    ["link", "--yes", "--project", args.project, "--scope", args.scope],
                    ["deploy", "--prod", "--yes", "--scope", args.scope],
                ):
                    subprocess.run([vercel, *command], cwd=staging, check=True, timeout=240)
            for path in ("/", "/scan", "/dashboard", "/assets/images/brand-mark.svg", "/health"):
                wait_for(lambda path=path: request(public_url + path)[0] == 200, 60, processes)
            status, _ = request(public_url + "/account/login", origin=public_url,
                                body={"username": "deployment-check-nonexistent",
                                      "password": "connection-test-only-987654321"})
            if status != 401:
                raise RuntimeError(f"Account origin check failed: HTTP {status}")
            if request(public_url + "/docs")[0] != 404:
                raise RuntimeError("Development docs unexpectedly exposed")
            (data_dir / "deployment.json").write_text(json.dumps({
                "url": public_url, "tunnel_origin": origin, "port": args.port,
                "database": str(data_dir / "scans.db"),
                "checked": ["public routes", "model readiness", "account origin", "docs disabled"],
            }, indent=2) + "\n", encoding="utf-8")
            print(f"LIVE: {public_url}\nKeep this launcher running. Ctrl+C stops the test backend.",
                  flush=True)
            while True:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("Backend or tunnel stopped. Restart this launcher to reconnect.")
                time.sleep(2)
    finally:
        for process in reversed(processes):
            stop(process)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Test deployment stopped; account data remains on this computer.")
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Deployment failed: {error}", file=sys.stderr)
        sys.exit(1)
