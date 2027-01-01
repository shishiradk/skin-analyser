# Customer and service dashboards

Google and Apple sign-in are now integrated through optional Firebase Authentication. They remain disabled until project/provider credentials are configured. Username/password login remains available. See [Firebase activation, linking and deletion](FIREBASE_AUTH.md).

## One-button sign-in (for now, until Firebase)

With `QUICK_SIGN_IN=1` the dashboard shows one **Sign in** button and asks for nothing. It is on in development and off in production unless the variable is set. Each browser gets an account of its own, opened by a random HttpOnly cookie that lasts a year; the server stores only its hash. Signing in again in the same browser opens the same account. Clearing the cookies loses it, and anyone who uses that browser can open it. Such an account can never be an administrator: `promote` refuses it, so `/admin` still needs a username and password. Deleting it asks for the word DELETE. When Firebase is ready, people can link Google or Apple from Privacy & account while signed in, and then set `QUICK_SIGN_IN=0`.

## Customer flow

Open `/dashboard` and create a username/password account. A password must have 12–128 characters; usernames use 3–32 letters, numbers, underscores or hyphens. Email and email recovery are not implemented, so keep the password safe. Account registration requires acceptance of the preview Terms and Privacy Policy. No account is necessary for an anonymous scan.

After completing a scan, choose **Save to dashboard**. An anonymous result can be claimed into the account after signing in, within its existing 30-minute expiry. A claimed scan becomes account-owned, and another account cannot fetch or save it using the scan identifier. Signed-in scans are owner-bound from submission. Nothing is saved to persistent history until requested; no photo is persisted.

The dashboard includes overview cards, latest results, dated history with 30/90-day filters, two-scan comparison, and an acne-score chart when at least two scans share a known model release. Model release defaults to a fingerprint of checkpoint bytes, analyzer/schema/lighting code and core inference library versions. Unversioned or differing releases are disclosed and not joined into a trend. Age summaries retain available uncertainty and relevant metric caveats. Comparisons are not evidence of clinical improvement.

Privacy controls export account information and score summaries as JSON, delete individual saved records, change passwords and delete the account. Password changes revoke previous sessions. Account deletion requires the current password and removes account rows, saved records, sessions and account-bound temporary jobs. An inference already executing can finish internally, but cannot recreate the deleted job or saved record. Saved score summaries remain until the user deletes them or the account; a 500-record account cap bounds this initial SQLite implementation.

## Security and administration

Passwords use unique random salts and scrypt (N=131072, r=8, p=1). Password hashing is limited to two concurrent operations. Account attempts are rate limited per resolved client identity; account request bodies are capped at 16 KiB before parsing. Sessions are random tokens, stored hashed, expire after seven days, and are capped at five per account. Cookies are HttpOnly and SameSite=Strict. Public production requires Secure cookies and HTTPS. The explicit local HTTP exception is allowed only when all configured hosts are loopback names.

Mutations require the exact same Origin and, after authentication, a per-session CSRF token. Reads and writes derive ownership from the session; caller-supplied account IDs are not accepted. SQL is parameterized. Responses are no-store. UI data is inserted through textContent/DOM APIs, not interpolated HTML. Public legacy subject-history APIs remain disabled.

`/admin` uses the dashboard shell; `/account/admin` returns aggregate counts, scans per day, queue status and loaded models only to an account with a server-assigned admin role. It never returns customer usernames, photos or saved results. The scans per day come from `serve/usage.py`: one number for each day, source (phone app, website or other) and outcome, kept for 400 days, with no name, address, photo or score. Registration cannot select an admin role. Once the intended operator has registered, grant access from the server:

```
docker exec skin-analyser-local-preview python -m serve.accounts promote YOUR_USERNAME
```

Revoke it with `demote`. This command needs access to the same database as the running service. No permanent admin or demo customer account has been seeded into the local site.

## Local storage and deployment

The local preview uses the named Docker volume `skin-dashboard-local-data` at `/data`. Accounts and chosen results survive container restarts; removing this volume destroys them. It mounts the current `serve/` source read-only onto the previously verified runtime image. This is a local working preview; rebuild and audit the release image before deploying the new source publicly.

Production Compose already mounts a persistent `/data` volume. Keep `SESSION_COOKIE_SECURE=1`, disabled public subject APIs and explicit hostnames. The existing domain/operator-policy and OS/proxy advisory blockers remain. Account databases now contain persistent personal results: add encrypted, access-controlled backups with a stated expiry, test recovery and deletion handling, and finalize operator policy before public launch. A backup can retain a deleted record until its documented expiry; no backup service has been silently enabled here.

Training collection stays disabled. Registering, scanning or saving does not authorize model training. A future contribution programme needs a separate explicit opt-in and the labeling workflow described in `MODEL_DATA_STRATEGY.md`.

## Verification

Final run: **139 Python tests and 10 JavaScript camera tests passed**. Static scan reported no medium/high source findings. The real-model save/restart/export/deletion check passed; aggregate evidence is in `reports/dashboard-live-check.json`. Browser checks found and corrected a narrow-screen grid overflow; the checked mobile document and scroll widths both measured 375 px.

Security tests cover password/session storage, cross-origin and CSRF denial, required terms, ownership, scan claiming, admin denial, export, deletion, password/session revocation, request size and login rate limits. Browser QA uses a separate fixture database, checks sign-in, history selection/comparison, privacy controls, restricted administration, and mobile overflow. A separate temporary account on the real local backend verifies real inference, saving, persistence across restart, export, admin denial and deletion; its credentials and records are removed after the check. No real user's photo is used.
