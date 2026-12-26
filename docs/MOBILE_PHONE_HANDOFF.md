# Mobile app: phone viewing handoff

26 December 2026. Base commit `3b10f86` (`main`), plus one uncommitted change.

**Status: not yet run on a phone, and no APK was built on this PC.** No phone was connected
or visible to adb, and this PC lacks the build dependencies listed below. A debug APK of
`3b10f86`, without the change below, is available from GitHub Actions.

## Change

`mobile/lib/screens/camera_screen.dart`: the camera stayed closed after the app left the
foreground (screen lock, app switch, cancelled gallery pick). Now:

- It reopens when the app returns.
- If the app leaves again while the camera is still opening, that camera is closed, not held
  in the background, and it opens once on the next return.
- If Android refuses the camera because the app is in the background, it retries on return.
- The first permission dialog does not start a second camera, and a denied permission is not
  asked again in a loop. After allowing it in phone settings, close and reopen the camera screen.

## Checks

| Check | Result |
|---|---|
| GitHub CI on `3b10f86` (Flutter 3.50.3): analyze, 42 tests, debug APK | Passed. Does not include the change above |
| Local tests with the change | 44 passed: 39 existing, 5 new camera cases |
| Camera cases on the old code | The 3 background/return cases fail, as expected; the 2 permission cases pass |
| Dart analyzer on the changed file (same local copy) | No issues |
| Real camera, permissions, gallery, layout, scan on a phone | **Not tested** |

Limits of the local tests: they ran in a temporary copy on Flutter 3.41.9 with simple
stand-ins for `camera`, `image`, `image_picker`, `material_ui` and `shared_preferences`.
They check the app's logic, not the real camera plugin. The 3 image conversion tests could not
run. The 5 camera cases are not in the repo. CI has to run on the change before it is trusted.

## Get the app onto a phone

### Option A: APK from GitHub (recommended; nothing to install on the PC)

1. To include the camera fix, commit and push it, then wait for the **Flutter app** workflow.
   Without the fix, use the existing run:
   https://github.com/shishiradk/skin-analyser/actions/runs/51604691355
2. Download `skin-analyser-debug-apk` (about 93 MB; the existing one expires 7 January 2027)
   and unzip it to get `app-debug.apk`.
3. Install it with the wireless steps below, or open the file on the phone.

If Android reports a signature conflict, uninstall the old Skin Analyser app first. Debug
builds from different machines are signed with different keys. This erases the app's data.

### Option B: build on this PC (needs downloads)

| Dependency | Needed | On this PC | Source |
|---|---|---|---|
| Flutter | 3.50.3 stable, the CI version (lock file minimum: Flutter 3.47.0, Dart 3.14.3) | 3.41.9, Dart 3.11.5: too old | https://docs.flutter.dev/install/archive |
| Dart packages | 84 hosted, pinned in `mobile/pubspec.lock` | 62 missing | pub.dev, by `flutter pub get` |
| Gradle | 9.5.0 (`-all`) | 8.14 and 8.14.3 only | services.gradle.org, by the build |
| Android Gradle plugin | 9.3.1 | Not cached | Google Maven, by the build |
| Kotlin Gradle plugin | 2.4.20 | Not cached | Maven Central / Gradle plugin portal, by the build |
| Android NDK, CMake | 28.2.13676358, 3.22.1 (from the CI log) | Present | - |
| Android platform | Set by Flutter 3.50.3; not confirmed | 36 and 36.1 | Android SDK Manager, if asked |
| JDK | 17 or newer (CI uses 17) | Android Studio's bundled JDK; `JAVA_HOME` is 11 | - |

C: has only 3.1 GB free, so put Flutter and the caches on E: (766 GB free). After unpacking
Flutter 3.50.3 to `E:\flutter-3.50.3`, in PowerShell:

```powershell
$env:PUB_CACHE = "E:\pub-cache"; $env:GRADLE_USER_HOME = "E:\gradle-home"
cd "E:\skin analyser\mobile"
E:\flutter-3.50.3\bin\flutter.bat pub get
E:\flutter-3.50.3\bin\flutter.bat analyze
E:\flutter-3.50.3\bin\flutter.bat test
E:\flutter-3.50.3\bin\flutter.bat build apk --debug
```

The APK is `mobile\build\app\outputs\flutter-apk\app-debug.apk`. Memory may also be a problem:
about 1 GB was free, and `mobile/android/gradle.properties` allows Gradle up to 8 GB. Close
other programs first.

## Wireless debugging (Android 11 or newer)

1. Put the phone and PC on the same Wi-Fi.
2. Phone: Settings > About phone > tap **Build number** 7 times.
3. Phone: Developer options > turn on **Wireless debugging**, then open it.
4. Tap **Pair device with pairing code**. Keep that screen open.
5. In PowerShell, use the address and code from that screen:

```powershell
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
& $adb pair PHONE_IP:PAIRING_PORT
```

6. Go back to the main Wireless debugging screen. Its port is different from the pairing port:

```powershell
& $adb connect PHONE_IP:PORT
& $adb devices -l
& $adb install -r "C:\path\to\app-debug.apk"
```

The phone must show as `device`, not `offline` or `unauthorized`. With Option B, live reload
works from `mobile` with `flutter run -d PHONE_IP:PORT`, using the 3.50.3 `flutter.bat`.

## Before opening the camera

**The live guide sends camera frames to the server about once a second or faster, before the
shutter is pressed.** The default server is the public Hugging Face Space. Both
welcome choices ("Start my first scan" and "Scan now, set up later") open the camera straight
away. To keep photos on this PC, **deny the first camera permission**, close the camera screen,
then set the server first:

1. Start the API on the PC, from the repo root in an environment with `requirements.txt`
   installed: `python -m uvicorn serve.api:app --host 127.0.0.1 --port 8000`
2. `& $adb reverse tcp:8000 tcp:8000` (repeat after each reconnect). No firewall change needed.
3. In the app: Home > gear > server address `http://127.0.0.1:8000` > **Save and test
   connection**. Include `http://`; an address without it currently fails without a clear message.
4. Allow Camera for Skin Analyser in the phone's app settings, then open the scan again.

The API was not started or checked in this session.

## Phone checklist

- [ ] App opens; Settings reports "Connected"
- [ ] Denied camera permission shows a clear message; allowing it later works
- [ ] Preview is upright and not stretched; the oval and hints respond
- [ ] Lock and unlock, switch apps, and cancel a gallery pick: preview returns each time
- [ ] Leave and return several times quickly: preview returns, no camera indicator in background
- [ ] Take a photo, get results, then try Upload
