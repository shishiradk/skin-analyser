# Local camera dependency

MediaPipe Tasks Vision **1.2.2**, fetched from the official npm package, with the downloaded archive checked against its npm SHA-512 integrity value. Apache 2.0 license included. `manifest.json` records SHA-256 hashes of the vendored assets and the versioned Google-hosted BlazeFace short-range model URL.

Only face detection runs here. The camera worker processes frames on the device and transfers no preview images to the analysis API. JavaScript, WASM and model assets are served from this application's own origin; visitors do not need to load them from a third-party CDN.

The SDK is used in a classic Web Worker so its WASM loader can use `importScripts`. Quality decisions are explicit heuristics in `capture-quality.mjs`; they are not calibrated physical-distance, pose-angle, diagnostic or skin-tone measurements. Green means the live capture heuristics passed, not that the final server analysis is guaranteed to pass.

Official implementation reference: [Google's face detection guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/web_js).
