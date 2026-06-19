# Skin Analyser — Project Guide

## What this project does
A multi-model deep learning system that analyses a face photo and returns:
- Acne detection (lesion type + count)
- Oily region segmentation (T-zone vs general)
- Skin type classification (oily / dry / normal)
- Age estimation
- Wrinkle severity detection

All models are trained on Kaggle (free GPU). Each notebook is self-contained.

---

## Notebooks — run order & datasets

| # | Notebook | Kaggle dataset(s) to add | Model | Expected result |
|---|----------|--------------------------|-------|-----------------|
| 1 | `notebook-02-oily-region-segmentation.ipynb` | `celebamaskhq` by ipythonx | SegFormer-B5 | mIoU >0.93 |
| 2 | `notebook-03-skin-type-classification-dinov2-vit.ipynb` | `shakib25/skin-type-dataset` | DINOv2 ViT-B/14 | accuracy >0.85 |
| 3 | `notebook-04-age-estimation-vitb16-ordinal.ipynb` | `jangedoo/utkface-new` + optional `frabbisw/appa-real` | ViT-B/16 ordinal | MAE ~4y (3y with MiVOLO) |
| 4 | `notebook-05-wrinkle-detection-efficientnetv2l.ipynb` | `xhlulu/flickrfaceshq-dataset-nvidia-resized-256px` | EfficientNet-V2-L | acc ~65%, within±1 ~90% |
| 5 | `notebook-01-acne-1class-yolov8l.ipynb` | `shreyash1110/acne04-yolov8` only | YOLOv8-L | mAP@0.5 ~80-88% |
| 6 | `notebook-01-acne-3class-yolov8l.ipynb` | `shreyash1110/acne04-yolov8` only | YOLOv8-L | mAP@0.5 ~20-30% |
| 7 | `notebook-01-acne-4class-yolov8l.ipynb` | Roboflow acne dataset only (already added) | YOLOv8-L | mAP@0.5 ~20-30% |

> **Note on `skin-analyzer-project`:** The acne notebooks mention it as optional in Cell 1. It is NOT needed — they use `ultralytics` YOLO directly. If not added the notebook prints an info message and continues normally.

> Run nb-02 first — it has the biggest improvement pending (SegFormer rewrite not yet run).
> Notebooks 5-7 can run in parallel with 1-4 since they are independent.

---

## How to run each notebook on Kaggle

1. Go to [kaggle.com](https://kaggle.com) → **Code** → **New Notebook**
2. Upload the `.ipynb` file: top-right `...` → **Import Notebook**
3. Add datasets: **+ Add Data** (right sidebar) → search for each dataset listed above
4. **Settings → Accelerator → GPU T4 x2**
5. **Save Version → Save & Run All** (never run cells interactively)
6. Wait for the run to complete (check Output tab)

---

## How to run each notebook on Google Colab (Kaggle quota fallback)

Every notebook has a **Cell 0 environment adapter** that auto-detects Kaggle vs
Colab. On Colab it pulls the datasets from Kaggle via the API and persists
checkpoints to Google Drive — no code changes needed, same `.ipynb`.

**One-time setup:**
1. kaggle.com → your avatar → **Settings → API → Create New API Token** → downloads `kaggle.json`
2. In Colab: left sidebar **🔑 (Secrets)** → add two secrets from `kaggle.json`:
   - `KAGGLE_USERNAME` = the `username` value
   - `KAGGLE_KEY` = the `key` value
   - Toggle "Notebook access" ON for both
3. On kaggle.com, open each dataset page once and accept its rules (else API download 403s)

**Each run:**
1. Colab → **File → Upload notebook** → pick the `.ipynb`
2. **Runtime → Change runtime type → T4 GPU → Save**
3. **Runtime → Run all**
4. Cell 0 mounts Drive (approve the popup) + downloads datasets; rest runs as on Kaggle
5. Checkpoints land in `Drive/MyDrive/skin-analyser-ckpts/<task>/` and **survive disconnects** — re-running resumes automatically

**Caveats:**
- Colab **free** disconnects after ~90 min idle / ~12 h max — fine because checkpoints persist to Drive and notebooks auto-resume
- Datasets re-download each fresh session (UTKFace/skin-type/ACNE04 fast; FFHQ ~few min; CelebAMask-HQ ~10–20 min)
- nb-02 (SegFormer) writes a ~340 MB checkpoint to Drive every epoch — slower than Kaggle; acceptable trade for resumability
- To resume from a promoted checkpoint, uncomment the checkpoint slug line in Cell 0's `REQUIRED_DATASETS`

---

## After each run — promote the checkpoint

Every notebook saves a `.pt` file to the Output tab. Promote it so you can resume:

1. Output tab → find the `.pt` file → **Create Dataset**
2. Name it exactly as shown below:

| Notebook | Output file | Dataset name to create |
|----------|-------------|------------------------|
| nb-02 | `seg_segformer_final.pt` | `seg-segformer-checkpoint` |
| nb-03 | `classifier_dinov2_final.pt` | `classifier-dinov2-checkpoint` |
| nb-04 | `age_vitb16_final.pt` | `age-vitb16-checkpoint` |
| nb-05 | `wrinkle_efficientv2l_final.pt` | `wrinkle-efficientv2l-checkpoint` |
| nb-01 (1class) | `acne_yolov8_1class_final.pt` | `acne-yolov8-1class-checkpoint` |
| nb-01 (3class) | `acne_yolov8_3class_final.pt` | `acne-yolov8-3class-checkpoint` |
| nb-01 (4class) | `acne_yolov8_4class_final.pt` | `acne-yolov8-4class-checkpoint` |

When you re-run a notebook, add the checkpoint dataset to resume from where training stopped.

---

## Models used and why

| Task | Model | Why this model |
|------|-------|----------------|
| Oily segmentation | **SegFormer-B5** (`nvidia/segformer-b5-finetuned-ade-640-640`) | Transformer-based, best boundary detail, pretrained on 150 semantic classes |
| Skin type | **DINOv2 ViT-B/14** (`facebookresearch/dinov2`) | Self-supervised on 142M images, excellent general visual features |
| Age estimation | **ViT-B/16** (`vit_base_patch16_224.augreg_in21k`) | ImageNet-21k pretrained, same architecture as MiVOLO (can swap weights) |
| Wrinkle detection | **EfficientNet-V2-L** (`tf_efficientnetv2_l.in21k`) | ImageNet-21k pretrained, strong texture features, efficient |
| Acne detection | **YOLOv8-L** (COCO pretrained) | Best general object detector, well-supported, multi-scale |

---

## Accuracy — honest expectations

| Task | Expected | Why not higher |
|------|----------|----------------|
| Acne 1-class | 80–88% mAP@0.5 | Good — COCO pretrained + clean single-class task |
| Acne 3-class | 20–35% mAP@0.5 | Hard — grade labels are noisy, classes look similar |
| Acne 4-class | 20–30% mAP@0.5 | Hard — no acne-specific pretrained model exists |
| Oily segmentation | >93% mIoU | Good — SegFormer-B5 + 30K images + Dice+Focal |
| Skin type | >85% accuracy | Good — DINOv2 features are excellent |
| Age estimation | 3.5–5y MAE | Limited by dataset size (~23k UTKFace only) |
| Wrinkle | ~65% exact, ~90% ±1 | Proxy labels are imperfect (no annotated dataset exists) |

---

## Datasets used

| Dataset | Kaggle slug | Size | Used for |
|---------|-------------|------|---------|
| CelebAMask-HQ | `celebamaskhq` (ipythonx) | 30K faces + masks | Oily segmentation |
| Skin Type Dataset | `shakib25/skin-type-dataset` | ~1800 faces | Skin type classification |
| UTKFace | `jangedoo/utkface-new` | 23K faces | Age estimation |
| APPA-REAL (optional) | `frabbisw/appa-real` | 7.6K faces | Age estimation (+) |
| FFHQ 256px | `xhlulu/flickrfaceshq-dataset-nvidia-resized-256px` | 70K faces | Wrinkle proxy labels |
| ACNE04 YOLOv8 | `shreyash1110/acne04-yolov8` | 1.4K images | Acne detection |
| Roboflow Acne V1 | (Roboflow universe) | ~2K images | Acne 4-class |

---

## Loss functions

| Notebook | Loss | Why |
|----------|------|-----|
| nb-02 | `0.5 × DiceLoss + 0.5 × FocalLoss` | Dice handles class imbalance, Focal handles hard pixels |
| nb-03 | `CrossEntropyLoss (label_smoothing=0.1)` | Standard for balanced 3-class |
| nb-04 | `KL-divergence` with Gaussian soft labels (σ=2y) | Ordinal structure — nearby ages should have nearby loss |
| nb-05 | `CrossEntropy + 0.3 × ordinal MSE penalty` | Penalises predictions far from true class |
| nb-01 | YOLOv8 default (box + cls + dfl) | Standard detection loss |

---

## Training schedule (all notebooks)

- **Epochs 0–10**: backbone frozen, head only (fast convergence)
- **Epochs 11–60**: full fine-tune with lower backbone LR
- **Early stopping**: patience=15 (stops if no improvement for 15 epochs)
- **Batch size**: 32 (classification/age), 4 (segmentation — SegFormer is large)

---

## File structure

```
c:\skin analyser\
├── notebook-01-acne-1class-yolov8l.ipynb
├── notebook-01-acne-3class-yolov8l.ipynb
├── notebook-01-acne-4class-yolov8l.ipynb
├── notebook-02-oily-region-segmentation.ipynb    ← SegFormer-B5, needs re-run
├── notebook-03-skin-type-classification-dinov2-vit.ipynb
├── notebook-04-age-estimation-vitb16-ordinal.ipynb
├── notebook-05-wrinkle-detection-efficientnetv2l.ipynb
├── GUIDE.md                                       ← this file
├── facial_skin_analysis_memory.md                ← old reference (outdated)
├── models/          ← model architecture files
├── scripts/         ← data preparation scripts
└── colab/           ← older Colab training notebooks
```

---

## Next steps after all notebooks are trained

1. Collect all `.pt` checkpoint files into one folder
2. Build a Flask/FastAPI inference server that:
   - Accepts a face photo
   - Runs MediaPipe face detection + alignment (reuse from `C:\Face-shape-analyzer\`)
   - Passes aligned face through all 5 models in parallel
   - Returns JSON with all results
3. Integrate with the Flutter app

---

## For MAE <3 years (age estimation)

The current setup gets ~3.5–5y MAE from ImageNet-21k ViT alone.
To get below 3 years:
1. Download `mivolo_imbd.pth` from the MiVOLO GitHub releases
2. Upload it as a Kaggle dataset named `mivolo-pretrained`
3. Re-run nb-04 — it will auto-detect and load the MiVOLO backbone weights
4. MiVOLO was pretrained on 520K+ images, starting MAE ~2.3y

---

*Last updated: 2026-05-15*
