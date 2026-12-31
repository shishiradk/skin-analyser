# Skin Analyser API — client contract

For the app developer. Everything here is captured from real responses, not written from
memory. The server is `serve/api.py`; if this document and the server disagree, the server
wins and this document has a bug — tell the backend owner.

**Base URL** — whatever the backend owner gives you on the day. Examples:

| Where | URL | Notes |
|---|---|---|
| Laptop on the room's hotspot | `http://192.168.43.1:8000` | **Use this for the demo.** No internet, no cold start |
| Public Space | `https://shishir11-skin-analyser-api.hf.space` | Sleeps when idle → first request takes ~30–60 s |

Make the base URL a setting in the app. Do not hard-code it. **HTTPS only** — both stores
block plain `http://`.

---

## Authentication

Every request except `GET /health` carries the header:

```
X-API-Key: <the key the backend owner gives you>
```

Missing or wrong → `401`. The key is a setting in the app, next to the base URL — it may be
rotated. (On a server where no keys are configured, such as a local demo, the header is
ignored and everything is open.)

Every response carries `X-Request-ID`. If something goes wrong, show it on the error screen
or log it — it is how a report gets matched to a server log line.

## Limits you will hit if you loop

| Status | Meaning | What to do |
|---|---|---|
| `429` with `Retry-After: N` | This client submitted too fast (20/min) **or** the server's queue is full | Wait `N` seconds, then retry once. Do not hammer. |
| `401` | Bad/missing API key | Fix the key setting; do not retry |
| `503` | Server has no models loaded (misconfigured) | Show "service unavailable"; retry later |

---

## The one flow to implement

```
POST /v2/scans   (multipart, field "file")        → 202  { scan_id, queue: {ahead, eta_seconds} }
loop every 1–2 s:
  GET /v2/scans/{scan_id}                          → { status: "pending", queue: {ahead, eta_seconds} }
                                                    → { status: "ready",   result: {...} }
                                                    → { status: "failed",  error: "..." }
```

That is the whole thing. **Use v2, not `/analyze`.** On demo day many phones hit one CPU at
once and the server serialises them; `queue.ahead` is how many scans run before yours. Show
it. "3 ahead of you, ~15 s" keeps people waiting; a spinner makes them re-tap, and every
re-tap goes to the back of the line.

Do not retry a pending scan by submitting again. Keep polling the `scan_id` you have.

---

## Endpoints

### `POST /v2/scans` → `202 Accepted`

Multipart form. Field `file` = the image (JPEG or PNG; the phone's camera JPEG is fine).
Optional form field `subject_id` (any string you choose, e.g. a UUID you generate per user)
— pass it if you want history for that person. **No image is ever stored, only scores.**
Optional form field `skin_answers` (JSON text) = the person's answers to the three
[skin questions](#get-v2skin-questions); the routine is then built with them.

```json
{
  "scan_id": "7b57dd6efe014484a1831faceac2e942",
  "status": "pending",
  "poll": "/v2/scans/7b57dd6efe014484a1831faceac2e942",
  "queue": { "ahead": 0, "eta_seconds": 5.1 },
  "note": "Poll every 1-2 s. `queue.ahead` is how many scans run before yours."
}
```

Limits: 12 MB, 50 megapixels. Send a photo, not a raw capture.

Errors: `400` not an image, or `skin_answers` is malformed · `413` too big · `503` no models loaded (server misconfigured).

### `GET /v2/scans/{scan_id}`

While waiting:

```json
{ "scan_id": "…", "subject_id": null, "status": "pending",
  "created_at": 1789092192.3, "finished_at": null,
  "queue": { "ahead": 2, "running": false, "eta_seconds": 15.3 } }
```

`running: true` means it is being analysed right now (`ahead` is 0).

When done — `status: "ready"` and a `result` object, documented below.

`404` = unknown or expired (results live 30 minutes). `status: "failed"` carries an `error`
string; show a generic "couldn't analyse this photo, try again" and let them retake.

### `GET /v2/queue`

```json
{ "pending": 3, "running": 1, "workers": 1, "avg_seconds": 5.1, "measured": 20 }
```

Optional: call it before the user taps, and show "server is busy, ~20 s wait" up front.

### `GET /v2/subjects/{subject_id}/scans`

Newest first. Scores only. `storage.storage_is_ephemeral: true` on the free Space means
history vanishes on restart — if history is a feature, keep a copy on the phone.

### `DELETE /v2/subjects/{subject_id}`

Erases everything stored for that subject — every row, plus any scan still in the queue.
Immediate and irreversible. Wire this to a **"Delete my data"** button (the stores require
one if you keep history), then forget the `subject_id` on the device.

```json
{ "subject_id": "…", "deleted": 7, "status": "erased" }
```

### `GET /v2/subjects/{subject_id}/export`

The complete record for a subject, oldest first, with `count` and `retention_days`. There are
no images and no other tables, so this is the whole answer to "what do you have on me". Use
it for a "Download my data" action if you want one.

### `GET /v2/subjects/{subject_id}/progress`

Trends for one subject, built from the stored scores (never images). Only scans whose photo
passed the quality gate count; the rest stay on the `timeline` with `usable: false`.

```json
{ "usable_scans": 4, "excluded_scans": 1,
  "metrics": { "acne": { "first": 45.0, "previous": 25.0, "latest": 20.0, "noise_band": 8.0,
                         "change_since_first":    {"delta": -25.0, "verdict": "better"},
                         "change_since_previous": {"delta": -5.0,  "verdict": "within_noise"},
                         "diary": {"stress": {"with_tag_mean": 40.0, "with_tag_n": 1,
                                              "without_tag_mean": 21.0, "without_tag_n": 2}} },
               "wrinkle": {...}, "age": {...} },
  "timeline": [ {"scan_id": "...", "created_at": 1734600000.0, "usable": true,
                 "tags": ["stress"], "values": {"acne": 40.0, "wrinkle": 38.1, "age": 31}} ],
  "noise_source": "placeholder (repeatability not yet measured - run eval/repeatability.py)" }
```

`under_eye_darkness` is always there too, but only scans where the server graded dark circles (0-100, with a
`reader`) count as `points`. The colour measurements of the early checks are never put in a trend. A score
without a `noise_band` has a `latest` value and no change.

Show `verdict`, not the raw delta: a change smaller than `noise_band` is `within_noise`, i.e.
not distinguishable from re-taking the photo. Age is reported as `higher` / `lower`, never
better / worse. The `diary` block is counts, not causes.

**Diary tags.** `POST /v2/scans` takes an optional `tags` field (comma-separated) from a fixed
list: `poor_sleep, stress, new_product, period, travel, diet_change, sun_exposure, exercise`.
Unknown tags are dropped; there is no free-text field on purpose. Tags are stored only when a
`subject_id` is sent.

### `POST /v2/precheck` (live capture guidance)

For the camera preview. Multipart `file` = a **downscaled** preview frame (≤ 1280 px; ~480 px
is plenty) and `source_long_side` = the camera's real long side, so face-size advice refers to
the photo the shutter will take. Runs face detection and the geometric and lighting checks only
(no skin model, no queue) and stores nothing. It has its own rate limit
(`PRECHECK_RATE_PER_MINUTE`, default 150/min), so polling it does not eat the scan budget.

```json
{ "ready": false, "hint": "Move a little closer", "hints": ["Move a little closer", "Keep your head level"],
  "ids": ["closer", "level"],
  "measures": {"center": [0.48, 0.44], "fill": 0.06, "face_px_estimate": 210, "brightness": 132,
               "pose": {"roll_deg": 14.2, "yaw_deg": -3.0}, "color_cast": {"tinted": false}} }
```

Show `hint` (one instruction at a time) and enable or highlight the shutter when `ready` is
true. Call it about 1-2 times a second, one request in flight at a time.

### `GET /v2/skin-questions`

Three optional questions that replace a skin type read from the photo. No key needed. Show the
`text` from here instead of copying it into the app, so a wording fix needs no app update.

```json
{ "questions": [
    { "id": "tight_after_washing", "text": "About 30 minutes after washing, with nothing on your face, does your skin feel tight or flaky?" },
    { "id": "forehead_nose_shiny", "text": "By midday, do your forehead and nose look shiny or feel greasy?" },
    { "id": "cheeks_shiny",        "text": "Do your cheeks get shiny or greasy too?" } ],
  "answers": ["yes", "no", "not_sure"],
  "note": "A rough guide from your own answers, not a measurement. ..." }
```

Send the answers back as `skin_answers`: an object of question id to answer, such as
`{"tight_after_washing": "no", "forehead_nose_shiny": "yes", "cheeks_shiny": "no"}`. Leave out
what the person skipped. An unknown answer is a `400`; an unknown question id is ignored.

The server never writes the answers to disk: they are not in subject history, exports or
accounts. If the app keeps them on the phone, "Delete my data" should remove them too.

### `POST /v2/routine`

Rebuilds the routine when the person answers or changes the questions, without a new scan. No
model runs, nothing is stored, and it does not use up the scan limit (it shares the 150/min
budget of `/v2/precheck`).

```json
{ "skin_answers": { "tight_after_washing": "yes", "forehead_nose_shiny": "no", "cheeks_shiny": "no" },
  "scan_id": "7b57dd6efe014484a1831faceac2e942",
  "result": { "...": "the v2 result the app saved, without `overlays`" } }
```

→ `200 { "recommendations": { … } }`, the same object as in the scan result. Replace the one you
have with it.

- The server holds a scan for 30 minutes. While it does, `scan_id` is enough.
- After that, send the `result` you saved. Only `face_detected`, `image_quality.usable` and the
  `acne` and `wrinkle` metrics are read from it. Send both and the held scan is used when it is
  still there. A score that is missing from it is listed in `not_used`.
- Leave `skin_answers` out and the answers sent with that scan are used. Send `{}` when the person
  has removed theirs. A saved `result` brings no answers of its own.
- Errors: `400` malformed answers, or a `result` that is not a v2 result · `404` the scan has expired
  or failed and no `result` was sent · `409` the scan is still running, ask again when it is ready ·
  `413` body over 64 KB (leave `overlays` out) · `415` not JSON · `429`.

### `POST /v2/ingredients/check`

JSON body `{"ingredients": "<INCI list>", "routine": "<optional: what they already use>",
"scan_id": "<optional>", "skin_answers": {<optional>}}`. Returns `flags` (`caution` / `info`),
`good`, the ingredient classes it recognised, and what it was checked against: `scan_used` and
`answers_used`. With a `scan_id` still held (30 min), cautions are tailored to that scan's breakout
score; with `skin_answers`, to dry, oily or combination skin. Leave `skin_answers` out and the answers
sent with that scan are used; send `{}` when the person has removed theirs. A keyword match against common cautions, not a safety or allergen assessment.

### `GET /v2/metrics`

What each metric is, what it was trained on, and — deliberately — what the API does **not**
measure. Good source for an "About" screen.

### `GET /health`

`status: "ok"` and `loaded` lists the 5 models. Use it to check the base URL before the demo.

---

## The `result` object

```json
{
  "schema_version": "2.0",
  "face_detected": true,
  "image_quality": { … },
  "metrics": [ … ],
  "models": { … },
  "missing_models": [],
  "disclaimer": "Research demo. Not a medical device and not medical advice. Cosmetic appearance signals only - no diagnosis is offered or implied."
}
```

**Always show the disclaimer.** Somewhere visible on the results screen.

### `image_quality`

```json
{
  "score": 0.83,
  "usable": true,
  "checks": [
    { "id": "face_detected", "label": "Face found", "pass": true, "score": 1.0, "value": "yes", "hint": "…" },
    { "id": "face_size",     "label": "Face size",  "pass": true, "score": 0.9, "value": "412 px", "hint": "…" },
    { "id": "sharpness",     … }, { "id": "exposure", … }, { "id": "frontality", … }, { "id": "framing", … }
  ]
}
```

Always exactly these six, always in this order. Each `hint` is a one-line instruction written
for the user ("Move closer", "Face the camera straight on") — show the hints of the checks that
failed as retake guidance. `usable: false` means the scores are unreliable: still show them if
you like, but say so, and offer a retake.

### `metrics` — a list, matched by `id`

`acne`, `wrinkle`, `age` and `t_zone`, plus rule-based ones such as `skin_tone`. An entry can be
missing (a model did not run, or a check could not be made), so never read them by position.

Every entry has `id`, `name` (display label), `type`, `label_provenance`, `basis`. The rest
depends on `type`. **Switch on `type`, not on `id`** — that way a new metric renders without
an app update.

**`type: "severity"`** — `acne` ("Breakouts") and `wrinkle` ("Fine lines & wrinkles")

```json
{ "id": "acne", "name": "Breakouts", "type": "severity",
  "score": 12.0,               // 0–100, for a bar
  "category": "clear",         // a code to switch on  (clear / mild / moderate / marked)
  "display": "clear to mild",  // ← THE WORDS TO SHOW; on acne the lowest band is "clear to mild"
  "reader": "acne-v1",         // how this score was made; compare scores only when this is the same
  "grade": 0, "grade_max": 3,  // raw ordinal grade on the training scale, 0 = lowest
  "grade_label": "mild",       // the training-scale word - do NOT show this one to users
  "scale_note": "…",           // why: see below
  "confidence": 0.85, "low_confidence": false,
  "probabilities": { "mild": 0.85, "moderate": 0.01, "severe": 0.07, "very_severe": 0.07 },
  "label_provenance": "REAL human labels (ACNE04, 1,457 images)",
  "basis": "…" }
```

**Show `display`, never `grade_label`.** The acne training scale has **no "clear" grade**
— every training face had some acne — so a person with perfectly clear skin gets
`grade_label: "mild"` (it is the lowest word the model has). `category` is computed from the
whole probability distribution and *does* have a `clear` band. Showing "mild acne" to a clear-
skinned user is the single most likely complaint you will get; this is how you avoid it.

The words for that band are "clear to mild", not "clear", because the model often misses mild acne
on ordinary photos ([01-acne-severity](01-acne-severity.md), section 5). Do not tell a person their skin
is clear from this score.

**Compare acne scores only when `reader` is the same.** A new model scores the same skin differently.
When `reader` changes, start a new trend instead of showing "better" or "worse". The progress
endpoint already does this and says how many older scans it left out (`older_scans_not_compared`).

`wrinkle` additionally carries `coverage_percent`; its `category` and `grade_label` agree
because that scale does start at `none`. When `low_confidence` is true, soften the display
(e.g. "possibly mild").

**`type: "classification"`** — `skin_type`, **off by default**

Since 2026-12-30 the API leaves `skin_type` out of every response, because the model was right only
36.5% of the time on photos it had never seen. Clients must treat it as optional. `GET /v2/metrics`
lists it under `withheld` with the reason. `SKIN_TYPE_ENABLED=1` on the server turns it back on, and
then it looks like this:

```json
{ "id": "skin_type", "name": "Skin type", "type": "classification",
  "label": "normal", "confidence": 0.67, "low_confidence": false,
  "probabilities": { "oily": 0.2, "dry": 0.13, "normal": 0.67 } }
```

**`type: "scalar"`** — `age` ("Perceived age")

```json
{ "id": "age", "name": "Perceived age", "type": "scalar",
  "value": 46, "unit": "years",
  "uncertainty": 6,
  "uncertainty_basis": "validation MAE for the 40-49 age band …",
  "global_mae_years": 4.07,
  "crop_regime": "serve",
  "ensemble": {                 // present when both age checkpoints are loaded (they are, in production)
    "method": "mean of the two expected ages",
    "members": { "age": {"predicted_age": 45.6, "crop_regime": "serve"},
                 "age_alt": {"predicted_age": 46.9, "crop_regime": "sq1.0"} },
    "gain_vs_single_years": 0.075, "gain_ci95": [0.034, 0.116] } }
```

`value` is the served estimate; when `ensemble` is present it is the mean of two models trained on
different crops of the same face, and the members' own estimates are there for transparency. Show
`value`; you do not need to show the members.

Display as **"46 ± 6"** or "around 46", never a bare number — the model is honest about its
error and the UI should be too. `uncertainty` changes with the predicted age (≈3 at 25, ≈6 at
45, ≈9 at 90). Two fields to know:

- `crop_regime` — the crop geometry this checkpoint was trained and is served under
  (`serve`, `sq1.0`, …). It is carried **by the checkpoint itself**, not the server; a v3b
  trained on a different crop changes only this value.
- `uncertainty` is read from the **loaded checkpoint's own per-decade table** (`mae_by_decade`
  in the `.pt`), falling back to the v2 module table only when the checkpoint predates it.
  `global_mae_years` is the overall MAE of whichever checkpoint actually loaded.

**`type: "region"`** — `t_zone`

```json
{ "id": "t_zone", "name": "T-zone", "type": "region",
  "t_zone_percent_of_face": 31.4,
  "class_areas": { "background": 0.62, "t_zone": 0.12, "general_oily": 0.26 },
  "measures": "anatomical T-zone region (oil-prone by dermatological convention); NOT a measurement of oil, sebum or shine" }
```

This is **geometry, not oiliness** — read the `measures` string. No field in this API says
whether skin is oily. If you have nothing to draw with it, it is fine to not display it.

### `recommendations`

A routine and ingredient suggestions derived from the envelope (rules in
`serve/recommend.py`, version in `rules_version`):

```json
{ "status": "ok",
  "routine": { "am": [{"id": "gentle_cleanser", "name": "Gentle, fragrance-free cleanser"},
                      {"id": "spf", "name": "Broad-spectrum sunscreen SPF 30+", "when": "last step every morning"}],
               "pm": [{"id": "adapalene", "name": "Adapalene (0.1%) or another retinoid", "when": "nights 1, 3, 5"},
                      {"id": "salicylic_acid", "name": "Salicylic acid (BHA, 0.5-2%)", "when": "nights 2, 4 - never the same night as the retinoid"}] },
  "ingredients": [{"id": "salicylic_acid", "evidence": "moderate", "role": "...",
                   "because": "breakout score 42/100 (moderate)", "from_metric": "acne"}],
  "not_used": [{"metric": "wrinkle", "reason": "coverage sat on a severity-band edge ..."}],
  "refer": null, "products": [], "product_source": null, "disclaimer": "...",
  "skin_type": { "label": "combination", "because": "you said your forehead and nose get shiny but your cheeks do not",
                 "tight": false, "source": "self_report", "answers": { "...": "..." }, "note": "..." } }
```

- `skin_type` comes from the person's own answers, never from the photo. It is `null` when nothing
  was answered. Its `label` is `oily`, `combination`, `dry`, `normal`, or `null` when the answers
  do not point to one type: then say "not clear from your answers" and do not guess. An ingredient
  chosen because of the answers has `from_metric: "self_report"`. (Not the same thing as the
  `skin_type` *metric* above, which is the switched-off photo model.)
- `when` on a step can say where it goes, such as "on your cheeks and any dry spots; skip the
  forehead and nose". Always show it.

- `status: "retake"` when the photo failed the quality gate: nothing is suggested from it.
- A metric with `low_confidence` is never used; it is listed in `not_used` instead.
- `refer` is set for a severe breakout score: show it prominently.
- No brands. `products` stays empty unless the server has a catalogue
  (`PRODUCT_CATALOG_PATH`, format in `deploy/product_catalog.example.json`), matched by
  ingredient only.

The bundled test page gets the same object as `recommendations` beside `result` when it polls
with `format=raw`.

### Confidence fields

- `acne` (and `skin_type`, when on) carries `margin` (top-1 minus top-2 probability) and `calibration`
  (`calibrated`, `temperature`, `basis`). Until a temperature has been fitted with
  `eval/calibrate.py`, `calibrated` is false and the probabilities are the raw softmax.
- `wrinkle.low_confidence` now means the coverage sits within ~20% of a severity-band edge,
  so the band could flip on a re-take (`band_margin` gives the numbers). It used to be always
  false.
- `image_quality.pose` says how head pose was judged (landmarks: roll measured, yaw
  estimated), and `image_quality.color_cast` / `advisories` flag tinted light. Neither changes
  `usable`; the six `checks` are unchanged.

### `models`

Per-model card: `name`, `architecture`, `validation`, `label_provenance`, `limits` (and
`fairness` on `age`). For an About/Info screen. `missing_models` lists any that failed to
load — normally empty.

### `overlays` — the face map

Where the two segmentation models found their regions, ready to draw on the user's photo.
Breakouts are a whole-face grade with no location, so they have no layer.

```json
"overlays": {
  "image_size": [1080, 1440],
  "layers": [
    { "id": "wrinkle",   "label": "Lines",        "source": "wrinkle",
      "bbox": [212, 160, 868, 1210], "size": [438, 700],
      "png": "data:image/png;base64,...", "percent": 0.41, "percent_of": "crop", "default_on": true },
    { "id": "t_zone",    "label": "T-zone",       "source": "oily_seg", "...": "...", "default_on": true },
    { "id": "face_rest", "label": "Rest of face", "source": "oily_seg", "...": "...", "default_on": false }
  ],
  "skipped": {},
  "no_map": ["acne"]
}
```

How to draw it (the bundled test page does exactly this):

1. Show the photo you uploaded. `image_size` is its `[width, height]` **after** EXIF rotation,
   which the server now applies, so it matches what a browser or phone shows.
2. For each layer, decode `png`: white pixels whose **alpha channel is the mask**. Tint it
   (canvas: draw it, then `globalCompositeOperation = "source-in"` and fill your colour).
3. Draw it scaled into `bbox` = `[x1, y1, x2, y2]` in `image_size` pixels, at partial
   opacity. `size` is the PNG's own size (at most 768 px on its long side).

`percent` is the layer's own number: line coverage of the face crop, or the region's share of
facial skin. The T-zone layer is anatomy, not oil (see `t_zone` above). A layer whose model
was served a rotating crop cannot be placed on the photo; it is left out and named in
`skipped`. Overlays are part of the scan result only: they are never written to subject
history or exports. They add about 10-40 KB to a result.

---

## Skin tone and beta checks

Rule-based, no model. The raw result has `skin_tone` (`ita_degrees`, `category`,
`range_degrees`, `reliability`) and `beta` with `under_eye_darkness`, `dark_spots`, `redness`,
`pores`; each is either `status: "ok"` with its value, or `status: "abstained"` with a `reason`.
The v2 envelope adds a `skin_tone` metric (type `scalar`) and one metric of type `beta` per check
that ran, all with `validated: false`, plus `abstained`. Show beta values with a beta label and
never as a grade. Details and how reliable each one is: `docs/NEW-CONCERNS.md`.

**If the server runs with `SKIN_READER=1`** (off by default), one model reads breakouts, redness, pores
and dark circles instead of the acne model and three of the rules. `dark_spots` stays with its rule. The
shape of the answer stays the same, with these differences:

| | Off (today) | On |
|---|---|---|
| `acne.reader` | `"acne-v1"` | `"acne-v2"` |
| `acne.confidence` | a number | `null`: this model gives no confidence, so do not show one |
| `under_eye_darkness`, `redness`, `pores` | `value` is a difference in lightness, a share of skin or a count; no `reader`; often `abstained` | `value` is 0-100, `unit` is `"score, 0-100"`, `reader` is `"under-eye-v2"`, `"redness-v2"` or `"pores-v2"` |

Show `display` in both cases. A photo in which the eyes are not found is still read in the old way, so
check `reader` on every scan, not once per server.

## Photo guidance to build into the capture screen

The quality checks fail for predictable reasons. Prevent them before upload:

- **Face fills the frame.** Below ~400 px across, fine detail can't be measured and the
  sharpness check will fail *even on a perfectly focused photo* — the hint will say "move
  closer", believe it.
- **Face the camera straight on.** With YuNet landmarks, head tilt is measured from the eye
  line and head turn is estimated from the nose position. `POST /v2/precheck` gives this live.
- **Even light, no window behind them.** Exposure clipping erases the texture the wrinkle
  model reads.
- **Hold still, tap to focus.** Only matters once the face is big enough.
- Send the camera's JPEG at a sane size (about 2600 px long side keeps more detail in a selfie's face than 2000). Don't send 12 MP.

---

## Timings to design around

| | |
|---|---|
| One scan, laptop CPU | ~5 s |
| One scan, free Space | ~6–8 s, plus 30–60 s if it was asleep |
| N phones at once | first gets ~5 s, each next one +5 s — **show `queue.ahead`** |
| Result lifetime | 30 minutes, then `404` |

## Stability promise

`POST /v2/scans`, `GET /v2/scans/{id}` and the `result` envelope (`schema_version: "2.0"`)
will not change shape. Fields may be added; none will be removed or renamed. New metric
types may appear - **switch on `type`, not on `id`**, and ignore types you do not know.
Breaking changes will go to `/v3/` with `schema_version: "3.0"`; v2 keeps serving.

## Things the API will never do

- Store or return the photo. Analysed in memory, discarded.
- Name a disease. It reports cosmetic appearance signals only.
- Measure puffiness, moisture, oil/sebum, radiance or sagging — see `GET /v2/metrics` →
  `not_measured` for why. Don't invent UI for these.
