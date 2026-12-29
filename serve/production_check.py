"""Exercise a running release using a local image; never saves photos or scores."""
import argparse
import concurrent.futures
import io
import json
import time
from pathlib import Path
import httpx
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--image", required=True)
    parser.add_argument("--report", default="reports/production-check.json")
    parser.add_argument("--burst", type=int, default=4)
    args = parser.parse_args()
    buf = io.BytesIO()
    with Image.open(args.image) as image:
        image.convert("RGB").save(buf, format="JPEG", quality=90)
    payload = buf.getvalue()
    with httpx.Client(base_url=args.base_url, timeout=120) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        home = client.get("/")
        assert home.status_code == 200
        assert "sha256-" in home.headers["content-security-policy"]
        assert client.get("/docs").status_code == 404
        assert client.get("/v2/subjects/anonymous/export").status_code == 403
        started = time.perf_counter()
        def submit(_):
            return client.post("/v2/scans", files={"file": ("selfie.jpg", payload, "image/jpeg")})
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.burst) as pool:
            responses = list(pool.map(submit, range(args.burst)))
        codes = [r.status_code for r in responses]
        assert all(code in (202, 429, 503) for code in codes), codes
        jobs = [r.json()["scan_id"] for r in responses if r.status_code == 202]
        assert jobs, codes
        completed = []
        deadline = time.monotonic() + 180
        while jobs and time.monotonic() < deadline:
            for jid in list(jobs):
                response = client.get("/v2/scans/" + jid)
                assert response.status_code == 200
                job = response.json()
                if job["status"] == "ready":
                    result = job["result"]
                    # rule-based metrics come and go with the photo; the trained ones must be there
                    assert {"acne", "wrinkle", "age", "t_zone"} <= {m["id"] for m in result["metrics"]}
                    assert result.get("face_detected") is True, "No face detected in the smoke-test image"
                    completed.append({"seconds_from_burst": round(time.perf_counter() - started, 2),
                                      "face_detected": result.get("face_detected"),
                                      "metric_count": len(result["metrics"])})
                    jobs.remove(jid)
                elif job["status"] == "failed":
                    raise AssertionError("Real inference failed")
            if jobs:
                time.sleep(0.5)
        assert not jobs, "Inference did not finish within deadline"
        assert client.get("/health").status_code == 200
        report = {"health": "ok", "burst": args.burst, "submission_codes": codes,
                  "completed": completed, "queue": client.get("/v2/queue").json(),
                  "runtime": "local real checkpoints; not a clinical accuracy evaluation"}
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
