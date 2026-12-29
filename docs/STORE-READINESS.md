# App Store / Google Play — backend readiness

What store review touches on the **backend**, what the backend now does about it, and the
exact facts the app developer needs for the privacy policy and the store data forms.

Guideline references are pointers, not legal advice — the stores revise them; check the
current text before submitting.

---

## 1. What the server actually does with data

This is the ground truth for every declaration below. It is what the code does, not what
we would like to claim.

| | |
|---|---|
| **The photo** | Captured on the phone, sent over HTTPS, decoded in memory, analysed, **discarded**. The server never writes it to disk, logs it or trains on it. The app keeps one photo a day **on the phone only** for before and after (inside the app, not in the gallery, not in Android backup); Settings turns that off and deletes them. |
| **Identity** | None. No face recognition, no matching one photo to another, no matching a face to a person. The server cannot tell two scans are the same human unless the app sends the same `subject_id`. |
| **Scores** | Returned to the app. If the app sends a `subject_id`, the derived scores (grade, label, age estimate, percentages — **not** the image, **not** probability vectors) are stored under that id. |
| **Skin answers** | Three optional questions about how the skin feels (tight, shiny). The app keeps the answers **on the phone** and sends them with a scan, a routine update or a product check. The server never writes them to disk; answers sent with a scan stay in memory with its result for up to 30 minutes. "Delete my data" removes them from the phone. |
| **Retention** | `HISTORY_RETENTION_DAYS` — default **365 days**, then pruned. Reported in `/health` and in every export. |
| **Deletion** | `DELETE /v2/subjects/{id}` erases every row and any in-flight scan. Immediate, irreversible. |
| **Export** | `GET /v2/subjects/{id}/export` returns the complete record. There is nothing else to return. |
| **Logs** | One line per request: request id, method, path, status, latency, and a client tag (last 6 characters of the API key, else the IP). No image bytes, no scores. |
| **Third parties** | The hosting provider only. No analytics SDK, no advertising, no data sold or shared. |
| **Children** | Not directed at children. |
| **Medical** | Every result carries: *"Not a medical device and not medical advice. Cosmetic appearance signals only — no diagnosis is offered or implied."* The API never names a disease. |

---

## 2. Backend requirements, and their status

| Requirement | Why the stores care | Status |
|---|---|---|
| **HTTPS** | Apple ATS and Android's cleartext policy block plain `http://` | ✅ the Space is `https://…hf.space`; a VPS gets it from Caddy (deploy/) |
| **Delete user data** | Apple 5.1.1 (account deletion), Google User Data policy | ✅ `DELETE /v2/subjects/{id}` — tested |
| **Stated retention** | Both data forms ask | ✅ `HISTORY_RETENTION_DAYS`, pruned at startup |
| **Data access / export** | GDPR-style requests; good faith | ✅ `GET /v2/subjects/{id}/export` |
| **Images not retained** | Face data is sensitive; "ephemeral processing" is a lighter disclosure on Google's form | ✅ by design, never stored |
| **Auth** | Stops the open internet from using the server the reviewer is also using | ✅ `X-API-Key`, keys rotatable |
| **Rate limit / capacity** | A reviewer must not be starved by someone else's load | ✅ per-client 429s + queue cap |
| **Stays awake during review** | A sleeping free Space takes 30–60 s on first tap → **"app doesn't work" rejection** | ⚠️ `keep-alive.yml` written; needs the repo on GitHub **and** UptimeRobot — see §4 |
| **Stable API for shipped apps** | A store app can't be force-updated; a backend change must not break v2 | ✅ v1 and v2 both served; `X-API-Version` on every response — see §5 |
| **Backend deployed with the above** | The Space currently runs **old code** | ⚠️ redeploy — see §4 |

---

## 3. What to put on the store forms

### Google Play — Data safety

| Data type | Collected | Shared | Ephemeral processing | Required/optional | Purpose |
|---|---|---|---|---|---|
| **Photos** | Yes | No | **Yes** (only in memory, never stored) | Required for the feature | App functionality |
| **Health info** *(the derived skin scores, only if the app stores history)* | Yes | No | No | Optional | App functionality |
| **Device or other IDs** *(the app-generated `subject_id`, only if used)* | Yes | No | No | Optional | App functionality |
| **Health info** *(answers to the optional skin questions)* | Yes | No | No *(in memory for up to 30 minutes, never on disk)* | Optional | App functionality |

- Data encrypted in transit: **Yes**
- Users can request deletion: **Yes** — in-app button → `DELETE /v2/subjects/{id}`; also offer an email
- Committed to Play Families policy: **No** (not for children)

If the app never sends `subject_id`, drop the second and third rows: nothing is kept after 30 minutes.

### Apple — App Privacy (App Store Connect)

"Collected" means *transmitted off the device*, so the photo counts even though it is not
stored.

| Data type | Collected | Linked to the user | Used for tracking | Purpose |
|---|---|---|---|---|
| **Photos or Videos** | Yes | No | No | App Functionality |
| **Health** *(derived scores, only if history is stored under an identifier)* | Yes | Yes, via the app's own id | No | App Functionality |
| **User ID** *(`subject_id`, only if used)* | Yes | Yes | No | App Functionality |
| **Health** *(answers to the optional skin questions)* | Yes | Yes, when the scan carries the app's own id | No | App Functionality |

Also expect Apple's **face-data** questions under Guideline 5.1.2 (data from the camera):
the honest answers are *no recognition, no identification, not stored, not used for
marketing or ML*. All true.

### Both — the privacy policy page

Required by both stores, must be a public URL (GitHub Pages is free). It must state, in plain
words, every row of §1. A one-page policy is fine; a missing or vague one is the most common
rejection reason after crashes.

### Both — medical / health claims

Do **not** write "diagnose", "detect acne", "treatment", "dermatologist-grade" anywhere in
the listing, screenshots, or the app. Use the API's own words: *breakouts*, *fine lines*,
*perceived age*, *skin appearance*, *cosmetic*. Show the disclaimer on the results screen —
the API sends it in every response as `result.disclaimer` so it can never be out of date.

Apple 1.4.1 (physical harm) and Google's Health policy are what an over-claiming listing
trips. The backend is already worded correctly; the listing has to match it.

---

## 4. Backend deploy checklist — do this before the build is submitted

1. **Generate keys.** Two, so one can be rotated later:
   ```
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
2. **Set the Space secret.** Space → Settings → *Variables and secrets* → **Secret** `API_KEYS`
   = `key1,key2`. (Secret, not Variable — variables are visible.)
3. **Deploy the current code** (needs a write token — do it in your own terminal):
   ```
   python -c "from huggingface_hub import login; login()"
   python serve/deploy_hf.py
   ```
4. **Verify:** `GET https://shishir11-skin-analyser-api.hf.space/health` → `config.auth_required: true`,
   five models in `loaded`, `storage.retention_days: 365`.
5. **Put `key1` in the app** as the `X-API-Key` header on every request.
6. **Keep it awake — both of these:**
   - **UptimeRobot** (free): HTTP(s) monitor on `/health`, 5-minute interval, keyword `"status":"ok"`.
     Alerts you by email the moment it stops. Nothing to add to the repo.
   - **`.github/workflows/keep-alive.yml`** — every 20 min from GitHub. Requires the repo on
     GitHub (`git remote add origin … && git push`), which also turns on `test.yml`, the
     deploy gate.
7. **Review notes** (App Store Connect / Play Console): *"No account or login required. Point
   the camera at a face in even light. First analysis takes ~8 seconds; the app shows a queue
   position if the server is busy."*

Note on the free Space: its history storage is under `/tmp` and is wiped on every rebuild
and wake — the API reports `storage_is_ephemeral: true`. That is acceptable for a store
build **only if the app does not promise history**. If history is a feature, the VPS step
(durable volume) has to come first.

---

## 5. What the app must do — for the app developer

1. **Base URL is a setting**, HTTPS only, never hard-coded.
2. Send `X-API-Key` on every request.
3. Implement the v2 flow from `docs/API.md` and **show `queue.ahead` / `eta_seconds`**.
4. Show `result.disclaimer` on the results screen.
5. If history is used: generate a `subject_id` (UUID) on first run, store it on the device, and
   provide a **"Delete my data"** button that calls `DELETE /v2/subjects/{id}` and then
   forgets the id.
6. Camera permission text that says why: *"to analyse your skin from a selfie; photos are not
   stored."*
7. Privacy policy URL; store listing worded per §3.
8. Fill the data forms from §3 — they must match what the server does, and the server is
   documented above.

---

## 6. API stability promise

A shipped app cannot be force-updated, so:

- `POST /v2/scans`, `GET /v2/scans/{id}`, and the `result` envelope with `schema_version: "2.0"`
  **will not change shape**. New fields may be added; existing ones will not be removed or
  renamed. New metric types may appear — switch on `type`, not on `id`.
- Breaking changes go to `/v3/…` and `schema_version: "3.0"`; v2 keeps serving.
- Every response carries `X-API-Version`. If a client ever needs to know what it is talking
  to, that header is the answer.
- `POST /analyze` (v1) is kept for the bundled test page and old clients; new work targets v2.
