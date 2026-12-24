# Google and Apple sign-in with Firebase Authentication

The integration is implemented, but no Firebase project configuration or Admin credential has been supplied. Google and Apple buttons therefore remain disabled, with an explanation. Existing username/password accounts continue working. No Firebase project, billing plan or live provider account was created during implementation.

## Configure your Firebase project

1. Register a **Web app** in your Firebase project. Copy its public `apiKey`, `authDomain`, `projectId` and `appId` into the corresponding `FIREBASE_*` environment variables in `deploy/.env`. These web configuration values are intended for the browser; the Admin service-account credential is not.
2. In Authentication → Sign-in method, enable **Google** and set its required project/support details. Add the actual website hostname to Authentication → Settings → Authorized domains. For local testing, explicitly add `localhost` and/or `127.0.0.1` if needed.
3. Enable **Apple** in Firebase. Configure your Apple App ID/Services ID, Team ID, key ID and signing key in Firebase's provider settings. Register the exact HTTPS return URL shown there, normally `https://<project-id>.firebaseapp.com/__/auth/handler`, with Apple. A custom auth domain must be configured consistently in both services. Apple credentials stay in the Firebase provider configuration, not in website assets. Firebase's HTTPS handler can be used while the application itself is being tested locally on an authorized hostname.
4. Configure a server-only service account with Firebase Authentication administration permissions, or workload identity/application-default credentials. Avoid broad project Owner/Editor permissions. Set `FIREBASE_ADMIN_CREDENTIALS_FILE` to its mounted JSON file, or explicitly set `FIREBASE_USE_ADC=1` on a host providing workload credentials. The credential project must match `FIREBASE_PROJECT_ID`. Do not paste service-account JSON or private keys into chat, browser code, source control or logs.
5. Set `FIREBASE_AUTH_ENABLED=1` and `FIREBASE_GOOGLE_ENABLED=1`. Set `FIREBASE_APPLE_ENABLED=1` only after Apple is configured. Restart the service. The public readiness endpoint `/account/firebase/config` exposes only web config and availability, never server credentials.

Reference: [Google sign-in](https://firebase.google.com/docs/auth/web/google-signin), [Apple sign-in and revocation](https://firebase.google.com/docs/auth/web/apple), [server session cookies](https://firebase.google.com/docs/auth/admin/manage-cookies).

## Production network and secrets

The default API network is intentionally internal and cannot reach Firebase. The opt-in overlay adds a dedicated outbound network and mounts the Admin credential without publishing the API port:

```
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.firebase.yml --env-file deploy/.env up -d --build
```

Set `FIREBASE_ADMIN_CREDENTIALS_HOST_FILE` to the protected absolute path on the server. On Linux, ensure the container's UID 10001 can read the file; Compose file-backed secrets can inherit host ownership/permissions. Keep access restricted to the service and operator. Prefer workload identity where supported. Keep production Secure cookies and HTTPS. The local preview permits non-Secure cookies only on explicitly loopback hosts. Do not enable the Firebase Auth emulator for this integration: emulator mode is rejected.

Only validated auth-domain framing, Google auth script and required Firebase API connections are added to CSP when configured. Authentication uses the self-hosted, pinned Firebase Auth bundle; Analytics and Firestore browser modules are not bundled. Firebase Admin's Python package has transitive Cloud SDK dependencies, but the application does not initialize or use them for customer photos/results.

## Account and session behavior

- Firebase verifies the provider identity. The backend uses Admin SDK verification with revocation checks, a configured project, a supported provider and a sign-in no older than five minutes. Validated tokens are exchanged for seven-day HttpOnly, SameSite=Strict server session cookies. Only their hashes are stored in the local session table; Firebase session cookies are verified with revocation checks on authenticated requests. Logout and password changes remove the relevant server session records.
- Application roles and result ownership stay in the backend. Provider `admin`/role claims cannot grant service-admin access. Firebase UIDs are mapped to account IDs; email addresses do not automatically merge dashboard accounts. The application does not store provider emails, names, avatars, access tokens or refresh tokens.
- Identity mappings and pending deletions are bound to the configured Firebase project. Changing project settings cannot silently claim existing identities or delete users from another project. Restore the original project or perform an explicit reviewed identity migration; do not edit mappings to bypass this check.
- New provider accounts require the same Terms/Privacy acceptance and receive a generated username. Provider-only users sign in through Google/Apple and do not have a local password. Existing password users can explicitly link a provider from Privacy & account after a recent sign-in. A provider linked to another dashboard cannot be claimed.
- The browser uses Firebase **in-memory persistence**, then signs out the browser SDK after the server session is established. Tokens are not intentionally persisted in localStorage. Adding a second provider verifies the existing Firebase identity before linking; popup restrictions can require retrying or allowing sign-in popups.
- Saving a scan remains explicit. Photos and score summaries are not uploaded to Firebase. Registration, linking and saving do not authorize model training.

## Account deletion

Linked accounts require fresh provider confirmation and typing DELETE. When Apple is linked, the browser requests Apple authentication and calls Firebase's `revokeAccessToken` before the deletion request. The backend verifies that the fresh identity matches the current dashboard, removes local records/sessions and queues Firebase identity deletion in the same local database transaction. It then attempts deletion immediately.

If Firebase is unavailable, the API returns 202 with `identity_deletion_pending=true`. The UI states that local records are removed and identity deletion is queued. A minimal provider UID tombstone prevents re-creation during the pending deletion; a worker retries every minute, and admins can see the aggregate backlog. The tombstone is removed after deletion or a confirmed missing Firebase user. The deletion worker needs functioning credentials and outbound connectivity to finish. No provider outage is reported as fully completed deletion.

## Build and evidence

Browser Firebase SDK 13.2.0, Admin SDK 7.7.0 and PyJWT 2.15.1 are pinned. The frontend build lock overrides `@grpc/grpc-js` to 1.14.7 to fix an advisory in the full npm dependency tree, even though Firestore/gRPC are not included in the Auth-only browser bundle. The bundle manifest records source/version/hash and its Apache license is included.

To rebuild, copy `deploy/firebase-web-package.json` and `deploy/firebase-web-package-lock.json` to `.test-tmp/firebase-web/package.json` and `package-lock.json`, run `npm ci --prefix .test-tmp/firebase-web`, then `node deploy/build-firebase.mjs`. No project credentials are included in the build. Runtime dependencies are hash-locked in `requirements.lock`.

Verification: 159 Python tests, including 20 Firebase-specific tests; static checks without medium/high findings; known Python and npm advisory audits passed. Browser QA initialized the real self-hosted SDK with memory-only persistence, and verified the unconfigured Google/Apple buttons and fallback form. The real local runtime passed password-account registration/login/logout/deletion after the dependency update. Positive provider routes use mocked Firebase responses in tests; a real SDK test rejects a signed wrong-project token without external network access. **A live Google/Apple sign-in, linking and Apple revocation round trip remain unverified until project credentials are supplied.**

Existing public-production OS/proxy advisory, operator-policy, backup and real-device acceptance blockers still apply. The current local preview uses the Firebase-capable runtime image with the latest working source mounted read-only and preserves `skin-dashboard-local-data`. Its runtime image is `sha256:d73aebff7d982a90137eec87b9984f84b97c6701bf285c39b950cec269e05865`; rebuild from the finished source before public release.
