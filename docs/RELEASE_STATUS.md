# Production release status

**3 December 2026:** Local preview and real inference verified. The release workflow now checks face detection and all five metrics inside the CPU image. Public deployment remains blocked by the current container audit and pending hosting, operator, and device acceptance details. See [launch blockers](LAUNCH_BLOCKERS.md).

## 6 November 2026 snapshot

**Firebase follow-up:** Google/Apple UI and server verification/session/link/deletion flows are implemented behind disabled-by-default Firebase configuration. The local preview runs the Firebase-capable runtime and preserves account storage. 159 Python tests passed; Python/npm dependency audits have no known findings. Browser SDK initialization and password fallback passed. Live provider sign-in is not verified or enabled without project credentials. See [Firebase setup](FIREBASE_AUTH.md).

**Dashboard follow-up:** customer accounts, explicit result saving, history/comparisons, privacy controls and a role-restricted aggregate admin view are implemented in the working source and local preview. Account storage uses a persistent Docker volume. See [dashboard notes](DASHBOARDS.md). The image digest below predates these source additions; rebuild before public release. Existing security, operator-policy and device-acceptance blockers still apply.

**Current decision: local candidate verified; public promotion blocked.** The latest application and proxy have zero critical findings, but 49 application OS high findings and one proxy high finding remain. Hosting/operator details and real-device acceptance are also outstanding. See [current blockers and exact image evidence](LAUNCH_BLOCKERS.md). The latest site is running at http://127.0.0.1:8765/.

## Current launch-readiness pass

Scope: production launch first. Dashboards and opt-in training collection remain deferred.

- 127 Python tests and 10 JavaScript tests passed. Slow background startup, initialization failure, incomplete models and monitoring behavior are covered. Static security checks passed with no medium/high findings.
- Production public pages now respond during model loading. `/live` checks the process; `/health` gates inference readiness. Submission and queue requests remain closed with 503/Retry-After until every required model and the face detector are ready.
- WebP, JavaScript modules and WASM have explicit MIME registrations. The real browser worker initialized under production-equivalent CSP, detected the generated portrait, and blocked empty/dark frames. Evidence: `reports/browser-camera-check.json`. This is not physical webcam/device calibration.
- Added `python -m serve.monitor --base-url <origin>` for separate website/process/inference probes, and a manual CPU image workflow with a high/critical Trivy release gate. Monitoring notification destination awaits hosting details.
- A full container/OS audit now runs without Docker Scout login. The older image had 74 high and one critical finding. The updated Dockerfile upgrades base packages, removes unnecessary graphics/curl/git dependencies, and removes pip from the runtime. Final scan results below determine promotion; earlier Python-only audit results are not a substitute.

The sections below retain historical verification of the earlier image; they do not certify the new image.

**Client-site follow-up:** the new Home, Scan, How it works, FAQ and Privacy pages use the owner-approved ivory/charcoal direction. Dashboards remain the next phase. Current verification: 118 Python tests and 10 JavaScript camera tests passed. See [client-site notes](CLIENT_SITE.md). The earlier image digest below must be rebuilt before these follow-up changes are deployed.

**Camera follow-up:** guided pre-capture overlays and local face/quality checks are now in source and the local preview. Current checks: 111 Python tests and 10 JavaScript camera tests passed. The production image digest recorded below predates this follow-up; rebuild from current source before deploying. See [camera capture notes](CAMERA_CAPTURE.md).

## Completed engineering

The website now has responsive presentation, photo guidance, consent, a privacy FAQ and contextual model results. Uploads are bounded before multipart parsing, by decoded format/size, by concurrency, and by deadline. The inference queue has both count and byte budgets, recovers from completion callback failures and supports bounded shutdown.

Production startup requires an explicit access mode, strong private keys when used, known hosts, disabled development docs and disabled public subject history. Readiness requires all five models and a face detector. Anonymous result expiry is enforced on polling; history persistence/deletion ordering was corrected. Browser headers, script hashes, request IDs, rate identities and redacted access logs reduce the public attack surface.

The production image uses a pinned Python base, a hash-locked Linux/Python 3.11 CPU dependency set, pinned DINOv2 source, restricted checkpoint loading, a non-root user and bounded temporary storage. Compose uses a read-only root filesystem, dropped capabilities, no-new-privileges, an isolated API network, automatic HTTPS and conservative launch admission settings. Existing image publication now depends on the test workflow.

## Evidence

- Final full suite: **110 passed**, one expected unknown-crop-regime warning.
- Python/JavaScript syntax and `git diff --check` passed.
- All five real required models, the optional age ensemble and YuNet face detection loaded.
- Four-request real API burst: two accepted requests, two controlled busy responses; both accepted jobs detected a face and returned five metrics. Queue returned to zero pending/running/image bytes. Aggregate report: `reports/production-check.json`.
- Local completion times from burst start were 118.60 and 170.68 seconds under build contention. Fixed speed claims were removed. The UI now allows five minutes and marks queue timings as estimates. Measure the selected production host before promising latency.
- Python dependency advisory scans found no known vulnerabilities after upgrading Pillow. CPU PyTorch version suffixes were normalized for a separate upstream-version scan. Reports: `reports/dependency-audit.json` and `reports/pytorch-audit.json`. These scans do not establish absence of zero-days or OS vulnerabilities.
- Caddy validated the HTTPS proxy configuration.
- Docker Compose configuration validation passed. Static Python security scan: no high- or medium-severity findings; remaining low-severity findings are assertions in the operational test script.
- Production image built: `skin-analyser:production`, digest `sha256:e875c2c5ce1672d6bcbb74cfe0a32d69efd0a31a8796023b012bcd585a6d76b4`.
- That exact image passed an offline real-inference check as non-root `app`, with a read-only root filesystem, no network, all Linux capabilities dropped and a 6 GiB memory limit. Readiness and homepage security headers passed; a face was detected and all five metrics returned in 83.63 seconds. Memory observed after completion was approximately 1.68 GiB. Evidence: `reports/container-verification.json`.
- The source/config/test package is `reports/skin-analyser-production-source.zip`, with a SHA-256 source manifest. Model weights, credentials and photos are excluded; retain the checkpoint directory or use the pinned public model fetcher.

## Activation requirements

The owner deferred the hostname and business/contact details. Supply the hosting target/domain, DNS/hosting access and operator identity/contact to finalize deployment and privacy publication. No deployment has been made. The existing Hugging Face credentials were not available locally.

Homepage and app-page visual/navigation checks subsequently passed in the in-app browser. The real camera worker integration also passed with generated fixtures. Physical camera permissions, desktop/mobile device calibration and a complete real-device capture/reset flow remain manual checks.

Docker Scout required a login; the current pass uses pinned Trivy instead. Review the new full container scan before promotion. Historical Python dependency scans alone did not cover OS packages.

Run host-specific throughput, memory and recovery checks before admitting traffic. Functional inference is not clinical validation or a demographic fairness evaluation. No claim of medical certification or legal compliance is made.

Deployment, monitoring and rollback: [Production runbook](PRODUCTION_RUNBOOK.md). Competitor sources: [initial review](LAUNCH_REVIEW.md).

Brand follow-up: stronger white navbar and charcoal footer, simplified copy, removed the requested slogans, and replaced the flat illustration with a generated dimensional portrait. Asset provenance and the final prompt are in IMAGE_ASSETS.md. Model-improvement collection remains a proposal in MODEL_DATA_STRATEGY.md, not an enabled feature.
