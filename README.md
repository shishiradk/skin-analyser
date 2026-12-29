# Skin Analyser

Production website setup and operations: [Production runbook](docs/PRODUCTION_RUNBOOK.md).
Free Vercel testing with the real local backend: [Test deployment guide](docs/VERCEL_TEST_DEPLOYMENT.md).
Release evidence and outstanding activation requirements: [Launch review](docs/LAUNCH_REVIEW.md).

Multi-model deep-learning system for **facial skin analysis**. Upload a face photo and get
back four analyses at once — acne severity, oily-region segmentation, age, and wrinkle
severity — from independently fine-tuned vision models, served as a single HTTP API. A fifth
model, skin type, is trained but switched off because it failed on photos it had never seen; the
suggested routine asks three optional questions about your skin instead.

> **Not a medical device.** All outputs are research-grade approximations, not clinical diagnoses.

**🚀 Live API:** https://shishir11-skin-analyser-api.hf.space &nbsp;·&nbsp;
**Interactive docs:** [`/docs`](https://shishir11-skin-analyser-api.hf.space/docs) &nbsp;·&nbsp;
**Health:** [`/health`](https://shishir11-skin-analyser-api.hf.space/health)

```bash
curl -F "file=@face.jpg" https://shishir11-skin-analyser-api.hf.space/analyze
```

---

## What it does

| # | Model | Architecture | Output | Result (validation) |
|--:|-------|-------------|--------|---------------------|
| 1 | **Acne severity** | DINOv2 ViT-B/14 + MLP | grade 0–3 | **83.5%** exact · **100%** within-1 grade on its own dataset. On 145 ordinary photos it caught strong acne but missed most mild acne ([details](docs/01-acne-severity.md)) |
| 2 | **Oily regions** | U-Net++ / EfficientNet-B4 | 3-class pixel mask | **mIoU 0.932** |
| 3 | **Skin type** | DINOv2 ViT-B/14 + MLP | oily / dry / normal | **Switched off.** 36.5% on 584 unseen photos, no better than guessing. The earlier 90.95% was measured mostly on copies of training photos ([details](docs/03-skin-type.md)) |
| 4 | **Age** | VOLO-d1, ordinal (soft-label), trained on the serving crop | age in years | **MAE 4.15 y** under serving conditions (v3) |
| 5 | **Wrinkles** | U-Net++ / EfficientNet-B4 **segmentation** @1024px | pixel mask → severity 0–3 | **Dice 0.632** on human-annotated masks · 95.5% within-1 severity |

Every model was fine-tuned from a strong pretrained backbone on free Kaggle T4 GPUs.
Full training write-ups (cell by cell) are in [`docs/`](docs/).

### Beyond the scores

What the commercial tools (Perfect Corp, Haut.AI, Revieve, TroveSkin, Skin Bliss) wrap around
their models, built here with the reasoning shown instead of hidden:

| Feature | What this project does differently |
|---|---|
| **Live capture guidance** (`POST /v2/precheck`) | One hint at a time on the camera preview; the same checks as the final quality gate, so preview and result cannot disagree. Head tilt is measured from landmarks, head turn estimated. |
| **Routine and ingredients** (`result.recommendations`) | Ingredient-first, no brands. Every step says which score triggered it and the ingredient's evidence level; unsure metrics are not used; irritating pairs go on alternate nights; severe acne gets "see a dermatologist", not stronger actives. |
| **Progress tracking** (`GET /v2/subjects/{id}/progress`) | Bad photos are left out of trends, and every change is compared with a photo-to-photo noise band, so a different window does not read as improvement. Optional diary tags are counted, never turned into causes. No photo is ever stored. |
| **Ingredient check** (`POST /v2/ingredients/check`) | Checks a product label against *your* scan, your answers to the skin questions and the routine you already use. |
| **Report** | A downloadable HTML report with no photo in it. |
| **Calibration** (`eval/calibrate.py`) | Temperature scaling for the classifiers, stamped into the checkpoint and disclosed in every result. |
| **Repeatability** (`eval/repeatability.py`) | Measures the photo-to-photo spread and ICC that vendors advertise, and feeds the progress noise band. |

Not built, because no public labelled data exists for them: dark spots, redness, pores, dark
circles, hydration and skin tone. See `GET /v2/metrics` and ROADMAP.md.

### Example response (`POST /analyze`)
```json
{
  "acne":         {"label": "mild",     "grade": 0,          "probabilities": {…}},
  "wrinkle":      {"label": "moderate", "severity_class": 2, "probabilities": {…}},
  "age":          {"predicted_age": 24.3, "mae_years": 4.4},
  "oily_regions": {"oily_percentage": 18.1, "skin_type_from_segmentation": "combination"}
}
```

---

## Architecture

```
                         ┌─────────────────────────────────────────────┐
   face image  ──POST──▶ │  FastAPI  (serve/api.py)                     │
   (multipart 'file')    │      │                                       │
                         │      ▼                                       │
                         │  SkinAnalyzer (serve/analyzer.py)            │
                         │      ├── DINOv2 ViT-B/14   → skin type (off) │
                         │      ├── DINOv2 ViT-B/14   → acne severity   │
                         │      ├── U-Net++ EffNet-B4 → oily regions    │
                         │      ├── VOLO-d1 (MiVOLO)  → age             │
                         │      └── U-Net++ EffNet-B4 → wrinkle mask    │
                         │      ▼                                       │
                         │  one JSON report  ◀── runs on CPU (~4 s)     │
                         └─────────────────────────────────────────────┘
        Docker image on Hugging Face Spaces (free CPU tier)  ·  same image → GPU host, no code change
```

**Design choices worth noting**
- **Five specialist models, not one multi-task model** — each task has a different optimal
  backbone (DINOv2 self-supervised for skin, supervised ViT for age, CNN for wrinkle texture),
  and modularity means any one model can be swapped/upgraded independently.
- **`serve/analyzer.py` rebuilds each architecture exactly as trained**, so the notebook
  checkpoints load `strict=True`. A missing checkpoint is skipped and reported, not fatal.
- **Weights ship in fp16** (~0.8 GB) to fit Hugging Face's 1 GB Space cap; they up-cast to
  fp32 at load, so CPU inference and accuracy are unchanged. See [GUIDE.md](GUIDE.md).

---

## Repository layout

```
skin-analyser/
├── README.md                 ← you are here
├── GUIDE.md                  ← train → serve → deploy, step by step (incl. HF Spaces)
├── requirements.txt          ← runtime deps (inference + API + deploy)
│
├── serve/                    ← inference + serving (the deployed product)
│   ├── analyzer.py           ← 5 model architectures + SkinAnalyzer orchestrator
│   ├── api.py                ← FastAPI: GET /health, POST /analyze
│   ├── deploy_hf.py          ← push the Space to Hugging Face
│   ├── fetch_checkpoints.py  ← download trained weights from Kaggle
│   └── shrink_checkpoints_fp16.py  ← fp32 → fp16 (fit the 1 GB Space cap)
│
├── deploy/                   ← deployment artifacts
│   ├── Dockerfile            ← HF Spaces CPU image (torch-cpu, port 7860)
│   ├── Dockerfile.gpu        ← Salad / CUDA GPU image (port 8000)
│   └── README.md             ← HF Space card (sdk: docker)
│
├── notebooks/                ← the 5 Kaggle training notebooks (one per model)
└── docs/                     ← cell-by-cell explanation of each notebook
```

Trained weights live in `checkpoints/` (git-ignored; fetched from Kaggle — see below).

---

## Quickstart

### A. Just call the live API
```bash
curl -F "file=@your_face.jpg" https://shishir11-skin-analyser-api.hf.space/analyze
```
…or open [`/docs`](https://shishir11-skin-analyser-api.hf.space/docs) and upload an image in the browser.

### B. Run it locally
```bash
pip install -r requirements.txt
python serve/fetch_checkpoints.py          # download the 5 weights from Kaggle into checkpoints/
uvicorn serve.api:app --host 0.0.0.0 --port 8000
# → POST http://localhost:8000/analyze

> First call after the free Space has been idle is a ~1-min cold start (models reload). After that, ~4 s/image on CPU.

---

## How it was built

- **Training:** each model has a self-contained Kaggle notebook (`notebooks/`) run on free
  **T4 GPUs** with two-phase fine-tuning (freeze head → unfreeze backbone with discriminative
  learning rates). Checkpoints are promoted to Kaggle datasets so runs resume across sessions.
- **The acne pivot (the project's best story):** lesion **detection** with YOLOv8 plateaued at
  ~0.27 mAP (lesions are tiny and overlapping). We **reframed** it as image-level severity
  **classification** — same data, tractable target — and went to 83.5% exact / 100% within-1.
- **Serving:** one `SkinAnalyzer` loads all five checkpoints and returns a single JSON report;
  wrapped in FastAPI and a Docker image that runs unchanged on CPU now and GPU later.

Per-model deep dives (architecture, losses, training curves, interview Q&A):
[01 Acne](docs/01-acne-severity.md) ·
[02 Oily seg](docs/02-oily-segmentation.md) ·
[03 Skin type](docs/03-skin-type.md) ·
[04 Age](docs/04-age-estimation.md) ·
[05 Wrinkle](docs/05-wrinkle-severity.md)

---

## Tech stack
PyTorch · timm · segmentation-models-pytorch · DINOv2 · FastAPI · Docker · Hugging Face Spaces · Kaggle (training)

## Datasets (public; training only)
ACNE04 · CelebAMask-HQ · Oily-Dry-Normal Skin Types · UTKFace · FFHQ-256. None are redistributed here.

## Ethics & limitations
Research/educational demo only — **not** medical advice. Two models (oily segmentation,
wrinkle severity) train on **proxy labels** (no public ground truth exists) and are
approximate; see their docs for the honest caveats.
