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

Multi-model facial skin analysis (acne severity, oily-region segmentation,
age, wrinkle severity) served over HTTP. **Not a medical device** — research-grade
approximations only.

## Endpoints
- `GET /health` — which models loaded + device
- `POST /analyze` — multipart form field `file` = a face image → analysis JSON

## Example
```bash
curl -F "file=@face.jpg" https://shishir11-skin-analyser-api.hf.space/analyze
```
Interactive docs: **`/docs`** (Swagger UI — upload an image in the browser).

Models: DINOv2 ViT-B/14 (acne severity; a second one for skin type is switched off), U-Net++ EfficientNet-B4 (T-zone regions),
two VOLO-d1 ordinal heads averaged (age, MAE 4.07 y), U-Net++ EfficientNet-B4 @1024 px
segmentation (wrinkle, Dice 0.63). Runs on the free CPU tier; each result's `_timing_ms`
reports the measured time per model.
