# Guided camera capture

The local preview now mounts the working `serve/` directory read-only into the existing production runtime. Refresh `http://localhost:8765/` to load source changes. The previously built production image does not contain these later camera changes; rebuild it from this updated source before deployment.

## Visitor experience

- Face outline, eye-level marker and detected-face box stay in alignment with the camera preview, including mirrored selfie mode. The full captured frame is shown rather than an unrelated cropped preview.
- Red outline and short instructions request an adjustment. Amber means loading, checking or waiting for stable results. Green means the current capture heuristics passed.
- Six text-and-symbol badges cover one face, distance/detail, framing, head position, even light and clarity. Unmeasured checks remain neutral.
- The shutter is disabled until four consecutive checks pass. Missing/stale checks, a hidden tab, model errors, camera switches and stopping the camera fail closed. Unsupported devices are directed to Upload instead of receiving a false green signal.
- Detailed image-quality percentages and raw measurements are inside an optional results disclosure. The server still checks the final photo and remains authoritative.

## Measurement limits

40–60 cm is an approximate starting distance, not a measured requirement or validated device-specific setting. Live prompts use detected face size/framing and original camera pixel dimensions. A face smaller than 280 pixels is rejected conservatively before capture; detector downscaling does not discard the original-resolution measurement.

Lighting and sharpness are evaluated in an estimated face crop. The landmark-based head-position estimate and pixel thresholds are heuristics, not clinical measurements or guarantees of passing the final server checks. Browser/device/lighting/skin-tone variability still requires real-user calibration.

## Privacy and dependencies

Face detection and pixel analysis run in a Web Worker on the visitor's device. Preview frames are never sent to the analysis API. Model, JavaScript and WASM files are pinned and self-hosted under `/assets/`; no third-party CDN is required. Camera frames are transferred within the browser and released after each check. Only a separately reviewed photo is uploaded after the existing consent step.

Dependency provenance and checksums: `serve/assets/vendor/manifest.json`. Official SDK reference: [Google MediaPipe face detection for Web](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/web_js).

## Verification

`node --test tests/capture-quality.test.mjs tests/camera-guide.test.mjs` exercises the 169-pixel failure case, near/far framing, multiple faces, pose, light, blur, original-resolution scaling, stable capture gating, stale results, hidden tabs and failure handling.

The full Python suite passed 111 tests, including same-origin asset delivery, WASM MIME and CSP requirements. The local homepage and camera assets are served successfully, and its inline script hashes match CSP. Interactive browser/camera validation could not be completed because the in-app browser failed to attach; physical-camera calibration remains unverified.
