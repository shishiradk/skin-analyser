---
title: Skin Analyser API
emoji: 🧴
colorFrom: pink
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Skin Analyser API

Multi-model facial skin analysis (acne severity, oily-region segmentation, skin type,
age, wrinkle severity) served over HTTP. **Not a medical device** — research-grade
approximations only.

## Endpoints
- `GET /health` — which models loaded + device
- `POST /analyze` — multipart form field `file` = a face image → analysis JSON

## Example
```bash
curl -F "file=@face.jpg" https://<user>-skin-analyser-api.hf.space/analyze
```

Models: DINOv2 ViT-B/14 (skin type, acne severity), U-Net++ EfficientNet-B4 (oily seg),
ViT-B/16 ordinal (age), EfficientNet-V2-L (wrinkle). Runs on the free CPU tier (~10–15 s/request).
