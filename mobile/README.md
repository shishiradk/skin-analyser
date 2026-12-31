# Skin Analyser app (Flutter)

Android first, iOS from the same code. Screens follow the design templates in
`docs/design/` (Welcome, About you, Camera guide, Analysing, Results, Concern detail,
Routine, Progress, Ingredient check, Home), plus Settings. Theme: `lib/theme/skin_theme.dart`,
copied from `docs/design/skin_theme.dart`. Fonts (Inter, Space Grotesk, SIL OFL) are bundled
in `assets/fonts/` with their licences, so the app works offline.

The app talks to the v2 API in `serve/` as documented in `docs/API.md`. No model runs on
the phone.

## Run it on an Android phone

Easiest: open the latest **Flutter app** run in the repository's Actions tab, download the
`skin-analyser-debug-apk` artifact, unzip it and install `app-debug.apk` on the phone
(Android asks you to allow installs from that source).

From a computer with Flutter 3.50+ and Android Studio's SDK:

```
cd mobile
flutter pub get
flutter run            # phone connected by USB with developer mode and USB debugging on
flutter build apk      # release APK in build/app/outputs/flutter-apk/
```

In the app, open **Settings** (gear on Home) and set the server address and API key. The
default address is the public Space, `https://shishir11-skin-analyser-api.hf.space`, which
sleeps when idle (first scan 30-60 s). For a demo on a laptop, run the API and enter the
laptop's address. Android blocks plain `http://` in release builds; debug builds from
`flutter run` are the easy way to test against a laptop.

## What talks to which endpoint

| Screen | Endpoint |
|---|---|
| Camera guide (live hints, about 1.5 per second, one in flight) | `POST /v2/precheck` |
| Analysing (upload once, poll the same id, show `queue.ahead`) | `POST /v2/scans`, `GET /v2/scans/{id}` |
| Results, Detail, Beta, Face map, Routine | the `result` of the scan, including `recommendations` and `overlays` |
| Ingredient check | `POST /v2/ingredients/check` (with the scan id while the server holds it) |
| Settings: test connection, delete my data | `GET /health`, `DELETE /v2/subjects/{id}` |

Progress and the weekly streak use history kept on the phone (scores only, never photos),
because the free Space forgets history on restart. Scores are also saved on the server by
default, under a random id made on the phone, if the server has `SUBJECT_HISTORY_ENABLED=1`.
"Also save my scores on the server" in Settings turns that off and erases the copy there.

One photo a day is kept for before and after (`lib/state/progress_photos.dart`), on the phone
only: in the app's no-backup folder, never in the gallery or on the server. Android only so far.

## Design rules carried into the code

- Metrics render by `type`, never by `id`; unknown types are skipped.
- `category` is shown, never `grade_label`; `low_confidence` softens the word ("Possibly mild").
- Every result has its band as a word (Fine, Some care, Info, Beta), and its confidence if the
  model gives one.
- How each check works, its limits, privacy and when to see a doctor are in one policy page
  (`lib/screens/policy_screen.dart`). It is accepted once before the camera can open, and stays
  readable in Settings. Raise `AppState.policyVersion` when a change needs a new yes. The result
  pages do not repeat it; a severe breakout score still shows the server's advice to see a doctor.
- No composite skin score. Age, tone and T-zone are Info, not verdicts. A skin type is only shown
  when the person's own answers point to one, never from the photo.
- Early checks always say "Beta" and never feed the routine. When a model graded one (it has a
  `reader` and a score), it has its own row and page, like dark circles. The ones that only
  measure colour stay together on the Beta checks screen.
- A photo that fails the quality gate shows the retake hints and builds no routine.
- Progress compares changes with the noise band (placeholders until repeat photos are measured;
  for the skin reader, measured on pairs of internet photos of one person). Redness and pores are
  scored but have no trend, because two photos of one person differ too much.
- The short disclaimer is on the main results screen only.

## Tests

```
flutter analyze
flutter test
```

Fixtures in `test/fixtures/` were produced by the server's own code (`serve/schema.normalise`,
`serve/recommend`, `serve/progress.summarise`) on a stand-in analyzer output, and
`test/history_test.dart` checks that the phone's progress maths matches the server's.

Screen previews for review: `flutter test tool/screenshots/screens_test.dart --update-goldens`
writes PNGs to `tool/screenshots/out/`.

## Not built yet

- Reading an ingredient label from a photo (needs on-device text recognition).
- On-device face guide with ML Kit; the live guide uses `/v2/precheck` instead.
- Nepali text, notifications for the weekly scan, sharing as a PDF (the share button copies
  a text report).
