# Free Vercel test deployment

This setup preserves the real scanner and accounts: Vercel forwards the website to
the backend on your computer through a temporary Cloudflare HTTPS tunnel. No paid
hosting or card is needed. The computer must stay on and connected; this is a test
deployment, not an always-on production service.

## Start or reconnect

From the project folder, using the Python environment with the app dependencies:

```powershell
vercel login
python deploy/vercel_test.py --check
python deploy/vercel_test.py
```

Prerequisites: the model weights in `checkpoints/`, Vercel CLI (`npm install -g vercel`),
and the official `cloudflared` executable on PATH or at
`.test-tmp/tools/cloudflared.exe`. Alternatively pass `--cloudflared FULL_PATH`.
Sign in to the existing Vercel account; the launcher defaults to project
`skin-analyser-test` and scope `shishiradks-projects`.

The launcher starts one backend on loopback port 8001 with production settings,
waits for model readiness, creates a new tunnel, and deploys its fresh rewrite
configuration from an isolated temporary folder. Only the proxy configuration is
uploaded. It verifies the public pages, model readiness, account origin handling,
and disabled development docs before printing `LIVE`.

Keep the launcher terminal open. Press Ctrl+C to stop both services. Restart it
after reboot, loss of the tunnel, or moving the project. Each restart creates a
different tunnel address and updates Vercel automatically. Do not reuse the old
configuration in `artifacts/vercel-test-proxy/` or manually deploy the repository
root to Vercel.

## Accounts and troubleshooting

Account data stays in `.local-data/vercel-test/scans.db`, outside temporary staging.
Protect and back up this directory; it is ignored by Git and is never deployed.
Use `--data-dir FULL_PATH` to keep data outside the checkout when moving the project.
On first start, the launcher preserves the earlier manual setup's database from
`.test-tmp/vercel-test/scans.db` using SQLite's backup API, if present. It never
overwrites an existing destination database or changes the original database.

Logs are in `.local-data/vercel-test/logs/`; the last verified deployment details
are in `.local-data/vercel-test/deployment.json`. Startup fails if port 8001 is in
use; stop the earlier launcher or choose another `--port`. Failed setup cleans up
the child services and returns a nonzero status. A failed deployment can leave
Vercel pointing at an inactive tunnel; rerun the launcher to reconnect.

The public canonical address is `https://skin-analyser-test.vercel.app`. Account
forms rely on that exact origin; random Vercel preview URLs are not supported.
There is no photo upload in the automated deployment check. To verify real scan
processing, use a photo you have permission to share:

```powershell
python -m serve.production_check --base-url https://skin-analyser-test.vercel.app --image PATH_TO_TEST_IMAGE --burst 1
```

## Permanent production

This launcher does not resolve the older production image audit, operator/privacy
contact details, backups, or real-device acceptance items in `LAUNCH_BLOCKERS.md`.
Use the Docker/HTTPS production runbook when persistent hosting is available.
