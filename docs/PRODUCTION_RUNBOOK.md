# Production website release

The public hostname and operator contact are intentionally awaiting the owner. Do not publish a policy with invented details.

## Start a public anonymous website

1. Copy `deploy/.env.example` to `deploy/.env` (ignored by Git).
2. Set `DOMAIN` to the chosen hostname and point DNS to the host. Set `PUBLIC_SCANS=1`, `API_KEYS=` and `SUBJECT_HISTORY_ENABLED=0`. Never put a privileged key into browser code.
3. Set `CORS_ORIGINS=https://<the actual hostname>` if a separate frontend is used. The bundled same-origin page needs no cross-origin permission.
4. Publish the operator identity/contact, hosting provider/regions, and approved policy text. The service is cosmetic/research information and cannot diagnose or prescribe treatment.
5. On a Linux host with Docker Compose, at least 6 GiB of usable RAM plus host overhead, and the checkpoint directory populated, build the application and pull the pinned proxy.

```
docker compose -f deploy/docker-compose.yml --env-file deploy/.env build --pull api
docker compose -f deploy/docker-compose.yml --env-file deploy/.env pull caddy
```

6. After the release checks pass for those images, start the services using the verified images already on the host.

```
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --no-build --pull never
```

Only Caddy exposes ports; the API is on an internal network. Do not expose port 8000. Caddy replaces incoming forwarding addresses; Uvicorn's trusted-proxy wildcard is restricted to this isolated network. The app runs as a non-root user with a read-only root filesystem, no Linux capabilities, and a bounded temporary filesystem.

## What production mode enforces

- Explicit anonymous access or configured private API keys; known Host headers.
- Development docs disabled and subject history disabled.
- Readiness requires all five required models and a face detector; public health responses do not disclose internal paths/configuration.
- 13 MiB total request cap before multipart parsing; two concurrent upload handlers and a 30-second body deadline. Images are limited to 12 MiB and 50 million pixels, and decoded JPEG/PNG only.
- A 128 MiB queue image-memory budget as well as a two-pending-job launch limit and five submissions per minute per client. Temporary upload memory/disk is bounded separately. These limits mitigate application overload, not volumetric network attacks; use hosting-provider edge protection.
- Model code pinned to a Git commit; model loads use the restricted weights loader. Dependency versions and transitive package hashes are locked for Linux/Python 3.11.
- No permanent photo library. Multipart handling may create temporary upload files; only anonymous scores remain in process for up to 30 minutes after completion. No public score-history persistence. Application access logs redact scan and subject paths; proxy raw access logging is disabled.

## Verify a release

```
python -m pytest tests/ -q -p no:cacheprovider
python -m serve.production_check --base-url https://<hostname> --image <local-test-image> --report reports/production-check.json
```

The second command transmits the chosen photo to the named host. Use only a test photo you may share. It validates readiness, homepage headers, disabled docs/history, a concurrent real-inference burst, metric counts and recovery. It saves aggregate operational data, never images, score values or scan links.

Before promotion, perform desktop/mobile browser checks for upload consent, camera permissions, quality warnings, results, retry, and reset. A camera does not start without an explicit browser permission. Representative model evaluation across demographics is a separate evidence requirement; functional smoke tests do not establish clinical or fairness performance.

## Operations and rollback

Monitor `/health` over HTTPS (200 ready, 503 unavailable), `/live` for process liveness, and container restart/memory counts. Production loads models in the background: marketing pages remain available, while scan submission and queue requests return 503 with Retry-After until all required models are ready. A failed model load stays unavailable and requires an operator restart after correction. Allow up to 240 seconds for model startup; cold startup depends on host CPU and storage. Caddy checks process liveness so that model warmup does not hide the website.

Run `python -m serve.monitor --base-url https://<hostname>` from an external monitoring host every minute. It checks the homepage, process and inference readiness separately, writes aggregate JSON without response bodies, and exits nonzero on failure. Alert through the hosting monitor after three consecutive failures; notification destination remains to be configured when hosting is supplied. HTTPS certificate validation is enabled. No photo or credentials are needed. This probe does not replace host resource/restart monitoring.

Scale CPU capacity by independent replicas with sticky routing for the temporary in-process scan IDs; do not add Uvicorn workers to this single-queue design. A multi-replica rollout requires shared job state or sticky sessions before use.

Tag each verified image with the release commit and record its digest. Keep the previous verified image. To roll back, set `api.image` to that immutable digest, remove the build stanza, then run the same Compose up command. This restarts the process and loses pending/temporary anonymous results; communicate a maintenance window and drain traffic first. Optional dashboard accounts now persist selected score summaries in `/data/scans.db`. Retain that volume, review schema compatibility and take a consistent SQLite backup using the backup API before a deployment that changes storage; do not copy a live database file without coordinating writes. Backups need access control, encryption, tested restoration and an explicit deletion/expiry policy before public account launch. Do not restore deleted customer records without applying the deletion policy. See [dashboard operations](DASHBOARDS.md).

Run the manual **Verify CPU launch image** workflow for the release commit before deployment. It builds the production Dockerfile, waits for readiness, and submits a bundled portrait to the isolated container. The check requires face detection and all five metrics. The workflow also checks the application and Caddy images for high or critical Trivy findings and uploads the reports. Run the same checks on the image digest you plan to deploy. Debian security packages can change between builds, even on the same commit.

Local Windows reference under build contention: four submissions returned two 202s and two controlled 503s. Both accepted scans detected a face and returned five metrics. Completion times from burst start were 118.60 and 170.68 seconds. The UI allows five minutes and labels timing as an estimate. Measure the selected host before promising public latency.
