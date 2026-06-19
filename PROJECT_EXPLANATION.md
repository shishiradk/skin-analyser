# Skin Analyser — Comprehensive Project Explanation

## 🎯 Project Overview

This is a **multi-model deep learning system** that performs comprehensive facial skin analysis. Given a face photo, it analyzes five different skin-related aspects simultaneously using state-of-the-art vision models.

**Key Point:** This is **not a medical device**. All outputs are research-grade approximations for informational purposes only, not clinical diagnoses.

---

## 📦 5 Models Currently Deployed

The actual production inference (`serve/analyzer.py`) loads and runs these models:

| Model | Checkpoint File | Architecture | Input Size | Output | Performance |
|-------|-----------------|-------------|-----------|--------|-------------|
| **Acne Severity** | `acne_severity_dinov2_final.pt` | DINOv2 ViT-B/14 + MLP | 224×224 | Grade 0–3 | 92% accuracy |
| **Skin Type** | `classifier_dinov2_final.pt` | DINOv2 ViT-B/14 + MLP | 224×224 | Oily/Dry/Normal | 91% accuracy |
| **Oily Segmentation** | `seg_unetpp_final.pt` | U-Net++ EfficientNet-B4 | 512×512 | Pixel mask (3 classes) | mIoU = 0.932 |
| **Age Estimation** | `age_vitb16_final.pt` | ViT-B/16 (augreg_in21k) | 224×224 | Age scalar (1–100y) | MAE = 4.4y |
| **Wrinkle Severity** | `wrinkle_efficientv2l_final.pt` | EfficientNet-V2-L + head | 256×256 | Grade 0–3 | 76.4% exact / 99.6% ±1 |

**Status:** ✅ All 5 models ready for inference (find checkpoint files in `checkpoints/`)

---

## 🎯 Project Overview (Detailed)

---

## 📊 Models & What They Do

### 1. **Acne Severity Classification** (DINOv2 ViT-B/14) ← *Pivoted from Detection*

**What it does:** Grades overall acne severity (Hayashi criterion, grades 0–3)

**Checkpoint:** `acne_severity_dinov2_final.pt` (loaded by `serve/analyzer.py`)

**Why this over detection?**
- **Original goal:** YOLOv8-L lesion detection (bounding boxes per lesion)
  - Achieved: mAP@0.5 = **0.27** (27%) ✗ **Failed**
  - Root cause: Lesions too small (5–40px), fuzzy boundaries, severe overlapping
- **Current approach:** Image-level severity (no localization)
  - Achieved: Accuracy = **0.92** (92%) ✓ **Excellent**
  - Same recipe as skin-type classifier (proven DINOv2 works well)
  - Still clinically useful (user knows "overall severity is moderate")

**Architecture:** DINOv2 ViT-B/14 (frozen backbone) + 2-layer MLP head
- LayerNorm(768) → Linear(768→256) → GELU → Dropout(0.3) → Linear(256→4)

**Grades:**
- Grade 0: **Mild** — few comedones/papules
- Grade 1: **Moderate** — many papules/pustules  
- Grade 2: **Severe** — nodules present
- Grade 3: **Very Severe** — extensive nodules/cysts

**Performance:** Accuracy = **0.92** (92%)

### 2. **Oily Region Segmentation** (U-Net++ with EfficientNet-B4)
- **Task:** Identify oily vs. dry regions on the face
- **Output:** Pixel-level mask with three classes:
  - T-zone (forehead, nose, chin)
  - General face regions
  - Background
- **Performance:** mIoU = **0.932** ✓ Excellent

### 3. **Skin Type Classification** (DINOv2 ViT-B/14)
- **Task:** Classify overall skin type
- **Output:** One of five categories
  - Oily
  - Dry
  - Normal
  - Combination
  - Sensitive
- **Performance:** Accuracy = **0.910** (91%) ✓ Excellent

### 4. **Age Estimation** (ViT-B/16 with Ordinal Regression)
- **Task:** Estimate facial age
- **Output:** Predicted age in years (continuous value)
- **Performance:** MAE (Mean Absolute Error) = **4.4 years** 
  - Can improve to ~3 years with MiVOLO variant
- **Why not better?** Limited training data (only 23k images from UTKFace)

### 5. **Wrinkle Severity Detection** (EfficientNet-V2-L)
- **Task:** Assess wrinkle severity on face
- **Output:** 4-class severity score (0 = none, 3 = severe)
- **Performance:** 
  - Exact accuracy: **76.4%**
  - Within ±1 severity level: **99.6%** ✓ Very reliable for approximate assessment

---

## 📚 Datasets Used

All datasets are publicly available on Kaggle. **None are included in this repo** — download separately.

| Model | Dataset Name | Source | Size | Split |
|-------|-------------|--------|------|-------|
| **Acne Detection** | ACNE04 YOLOv8 | `shreyash1110/acne04-yolov8` (Kaggle) | ~1.4K images | Train: 1,000 / Val: 400 |
| **Acne Detection v2** | acne-ijcab (Roboflow) | `runner-e0dmy/acne-ijcab` | ~9.4K images | Planned upgrade |
| **Oily Segmentation** | CelebAMask-HQ | `ipythonx/celebamaskhq-img` | 30K faces + pixel masks | Train: 24K / Val: 6K |
| **Skin Type** | Oily/Dry/Normal Skin Types | `shakyadissanayake/oily-dry-and-normal-skin-types-dataset` | ~1,800 faces | Train: 1,200 / Val: 600 |
| **Age Estimation** | UTKFace | `jangedoo/utkface-new` | 23K faces | Train: 18K / Val: 5K |
| **Age Estimation (optional)** | APPA-REAL | `frabbisw/appa-real` | 7.6K faces | Optional extension |
| **Wrinkle Severity** | FFHQ 256px | `xhlulu/flickrfaceshq-dataset-nvidia-resized-256px` | 70K faces | Used for proxy labels |

---

## 🏗️ Model Architectures & Why We Chose Them

| Model | Architecture | Why This Choice |
|-------|-------------|-----------------|
| **Acne Severity** | DINOv2 ViT-B/14 | Self-supervised on 142M images → exceptional features; image-level task is simpler than detection; proven by skin-type success |
| **Skin Type** | DINOv2 ViT-B/14 | Same backbone as acne; self-supervised → no task-specific pretraining needed; excellent performance (91%) |
| **Oily Segmentation** | U-Net++ + EfficientNet-B4 | Transformer-style multi-scale decoding; EfficientNet backbone efficient + ImageNet-21k pretrained; strong boundary detail |
| **Age Estimation** | ViT-B/16 (augreg_in21k) | ImageNet-21k pretrained; ordinal regression captures age hierarchy; can swap to MiVOLO weights for better accuracy |
| **Wrinkle Severity** | EfficientNet-V2-L | ImageNet-21k pretrained; strong texture features for fine details; efficient; ordinal-aware training |

---

## 🎓 Training Strategy

### Overall Approach
All models use **two-stage fine-tuning**:

1. **Epochs 1–10:** Freeze backbone, train head only
   - Fast convergence (easier optimization)
   - Preserve pretrained knowledge
   
2. **Epochs 11–60:** Unfreeze backbone, full fine-tune
   - Lower backbone learning rate (10x reduction)
   - Fine-tune with full model
   - Improve specialized features for task

### Hardware Used
- **Primary:** Kaggle GPU (T4 x2 for parallel training)
- **Alternative:** Google Colab (free tier, auto-resume with Drive checkpointing)

---

## 📈 Loss Functions by Task

| Task | Loss Function | Why |
|------|--------------|-----|
| **Acne Detection** | YOLOv8 default (box + cls + dfl) | Standard YOLO: bounding box (CIoU) + classification (BCE) + distribution focal loss |
| **Oily Segmentation** | 0.5 × DiceLoss + 0.5 × FocalLoss | Dice: handles class imbalance; Focal: penalizes hard pixels; combined for balanced learning |
| **Skin Type** | CrossEntropyLoss + Label Smoothing (0.1) | Standard for balanced 3-class; smoothing prevents overconfidence |
| **Age Estimation** | KL-divergence with Gaussian soft labels (σ=2y) | Ordinal structure: nearby ages get nearby loss; soft labels → gradual penalties |
| **Wrinkle Severity** | CrossEntropy + 0.3 × Ordinal MSE penalty | Ordinal awareness: penalties increase for far predictions (class 0→2 worse than 0→1) |

---

## 📊 Performance Summary (Honest Assessment)

### What Works Well ✓
| Task | Score | Why |
|------|-------|-----|
| **Acne severity** | Accuracy = 92% | Image-level classification; DINOv2 features excellent |
| **Oily Segmentation** | mIoU = 93.2% | Large dataset (30K) + transformer backbone + good loss |
| **Skin Type** | Accuracy = 91% | DINOv2 features are exceptional + balanced classes |
| **Wrinkle (within ±1)** | 99.6% | ±1 class acceptable even if exact is 76.4% |

### What's More Challenging (or Abandoned)
| Task | Score | Why |
|-------|--------|------|
| **Acne Detection (YOLOv8)** ❌ ABANDONED | mAP@0.5 = 0.27 (27%) | Lesions too small (5–40px); blurry boundaries; severe class imbalance → switched to classification (92% accurate) |
| **Age Estimation** | MAE = 4.4 years | Small training data (23K UTKFace only); age estimation is inherently noisy; can improve to 3y with MiVOLO |
| **Wrinkle (exact)** | Accuracy = 76.4% | No annotated wrinkle dataset exists; trained on proxy labels from FFHQ; ±1 accuracy is 99.6% ✓ |

---

## 🔧 Detailed Training Settings (Deployed Models)

### Acne Severity Classification (DINOv2 ViT-B/14)
```
Notebook:     notebook-01-acne-severity-classification-dinov2.ipynb
Checkpoint:   acne_severity_dinov2_final.pt
Architecture: DINOv2 ViT-B/14 (frozen backbone) + 2-layer MLP head
             LayerNorm(768) → Linear(768→256) → GELU → Dropout(0.3) → Linear(256→4)
Epochs:       50
Batch Size:   32
Learning Rate: 0.001 (head only for first 20 epochs)
Optimizer:    AdamW
Loss:         CrossEntropyLoss + Label Smoothing (0.1)
Image Size:   224×224 (resized to 518×518 internally by DINOv2)
Best Metric:  Accuracy = 0.92 (92%)
Classes:      4 ordinal grades (mild, moderate, severe, very_severe)
Training Data: ACNE04 dataset with Hayashi severity labels
```

### Oily Region Segmentation (U-Net++ with EfficientNet-B4)
```
Notebook:     notebook-02-oily-region-segmentation.ipynb
Checkpoint:   seg_unetpp_final.pt (or seg_unetpp_best.pt)
Architecture: smp.UnetPlusPlus(encoder="efficientnet-b4", classes=3)
Epochs:       60
Batch Size:   16
Learning Rate: 0.001 (initial) → 0.0001 (decay)
Optimizer:    AdamW
Loss:         DiceLoss (0.5) + FocalLoss (0.5)
Image Size:   512×512
Best Metric:  mIoU = 0.932
Classes:      3 (background, t_zone, general_oily)
Training Data: CelebAMask-HQ (30K images with pixel masks)
```

### Skin Type Classification (DINOv2 ViT-B/14)
```
Notebook:     notebook-03-skin-type-classification-dinov2-vit.ipynb
Checkpoint:   classifier_dinov2_final.pt
Architecture: DINOv2 ViT-B/14 (frozen backbone) + 2-layer MLP head
             LayerNorm(768) → Linear(768→256) → GELU → Dropout(0.3) → Linear(256→3)
Epochs:       50
Batch Size:   32
Learning Rate: 0.001 (head only for first 20 epochs)
Optimizer:    AdamW
Loss:         CrossEntropyLoss + Label Smoothing (0.1)
Image Size:   224×224 (DINOv2 standard)
Best Metric:  Accuracy = 0.910 (91%)
Classes:      3 (oily, dry, normal)
Training Data: Oily/Dry/Normal Skin Types dataset (~1.8K images)
```

### Age Estimation (timm ViT-B/16 with Ordinal Regression)
```
Notebook:     notebook-04-age-estimation-vitb16-ordinal.ipynb
Checkpoint:   age_vitb16_final.pt
Architecture: timm ViT-B/16 (augreg_in21k, frozen backbone) + ordinal head
             LayerNorm(768) → Linear(768→256) → GELU → Dropout(0.2) → Linear(256→101)
             101 bins (ages 0–100); prediction = expected value (softmax over bins)
Epochs:       60
Batch Size:   128
Learning Rate: 0.0001
Optimizer:    Adam
Loss:         KL-divergence with Gaussian soft labels (σ=2 years)
Image Size:   224×224
Best Metric:  MAE = 4.40 years
Range:        Predicted: 1–100 years
Training Data: UTKFace (23K images); optional APPA-REAL (7.6K additional)
```

### Wrinkle Severity (EfficientNet-V2-L)
```
Notebook:     notebook-05-wrinkle-detection-efficientnetv2l.ipynb
Checkpoint:   wrinkle_efficientv2l_final.pt (or wrinkle_best.pt)
Architecture: timm EfficientNet-V2-L (in21k, frozen backbone) + ordinal head
             BatchNorm1d(1280) → Linear(1280→512) → SiLU → Dropout(0.3) → Linear(512→4)
Epochs:       60
Batch Size:   32
Learning Rate: 0.001 (decay to 0.00001)
Optimizer:    AdamW
Loss:         CrossEntropyLoss + 0.3 × Ordinal MSE penalty
Image Size:   256×256
Best Metric:  Exact Accuracy = 0.764 (76.4%), Within±1 = 0.996 (99.6%)
Classes:      4 ordinal grades (none, mild, moderate, severe)
Training Data: FFHQ 70K (256px subset); labels from vision model proxy
```

---

## 🚀 Inference Pipeline (Production)

**File:** `serve/analyzer.py` (this is the REAL inference layer matching trained notebooks)

The `SkinAnalyzer` class loads checkpoints and runs inference:

```python
from serve.analyzer import SkinAnalyzer

analyzer = SkinAnalyzer(checkpoint_dir="checkpoints/")
results = analyzer.analyze("face.jpg")

# Returns (example):
{
    "loaded": ["skin_type", "acne_severity", "oily_seg", "age", "wrinkle"],
    "missing": [],  # or ["acne_severity"] if checkpoint not found
    "skin_type": {"label": "oily", "confidence": 0.94, "all_probs": {...}},
    "acne_severity": {"label": "moderate", "grade": 1, "confidence": 0.87, ...},
    "oily_seg": {"mask": <H×W>, "class_names": [...], "iou": 0.932},
    "age": {"predicted_age": 32.5, "uncertainty_mae": 4.4},
    "wrinkle": {"label": "moderate", "severity": 2, "confidence": 0.82, ...}
}
```

**Why `serve/analyzer.py` (not `inference/pipeline.py`)?**
- Old `inference/pipeline.py` was wired to abandoned architectures (DEX age, HED wrinkle, scse U-Net++)
- `serve/analyzer.py` mirrors exactly what the notebooks trained → checkpoints load cleanly
- Gracefully skips missing models (e.g., if acne checkpoint not downloaded)

---

## 📝 Jupyter Notebooks (Training Code)

Each model has its own training notebook:

| Notebook | Model | GPU Time | Output Checkpoint |
|----------|-------|----------|-------------------|
| `notebook-01-acne-*class-yolov8l.ipynb` | YOLOv8-L | ~8–12 hours | `acne_detector.pth` |
| `notebook-02-oily-region-segmentation.ipynb` | U-Net++ | ~6 hours | `seg_unetpp_final.pt` |
| `notebook-03-skin-type-classification-dinov2-vit.ipynb` | DINOv2 ViT | ~2 hours | `classifier_dinov2_final.pt` |
| `notebook-04-age-estimation-vitb16-ordinal.ipynb` | ViT-B/16 | ~4 hours | `age_vitb16_final.pt` |
| `notebook-05-wrinkle-detection-efficientnetv2l.ipynb` | EfficientNet-V2-L | ~3 hours | `wrinkle_best.pt` |

All notebooks auto-detect Kaggle vs. Google Colab and adjust I/O accordingly.

---

## 📦 Checkpoints

## 📦 Checkpoints (Download from Kaggle)

These checkpoint files should be placed in `checkpoints/` directory:

| Model | Primary Checkpoint | Alternatives | Description |
|-------|-------------------|--------------|-------------|
| **Acne Severity** | `acne_severity_dinov2_final.pt` | `acne_severity_dinov2_last.pt`, `acne_severity_dinov2_best.pt` | DINOv2-based severity grader (92% acc) |
| **Skin Type** | `classifier_dinov2_final.pt` | `classifier_dinov2_last.pt`, `classifier_dinov2_best.pt` | DINOv2-based classifier (91% acc) |
| **Oily Segmentation** | `seg_unetpp_final.pt` | `seg_unetpp_best.pt`, `segmentation.pth` | U-Net++ segmenter (mIoU=0.932) |
| **Age Estimation** | `age_vitb16_final.pt` | `age_vitb16_last.pt`, `age_best.pt`, `age_estimator.pth` | ViT-B/16 age predictor (MAE=4.4y) |
| **Wrinkle Severity** | `wrinkle_efficientv2l_final.pt` | `wrinkle_efficientv2l_last.pt`, `wrinkle_best.pt`, `wrinkle_detector.pth` | EfficientNet-V2-L grader (76.4% exact, 99.6% ±1) |

**Note:** If any checkpoint is missing, `serve/analyzer.py` gracefully skips that model and reports it in `missing` list.

---

## 🔍 Known Limitations & Future Work

### Why Not Acne Detection Anymore?
1. **Tried YOLOv8-L detection** — Failed to achieve good performance
   - Achieved: mAP@0.5 = **0.27** (27%) ✗
   - Tried: 1-class, 3-class, 4-class variants
   - Root cause: Lesion detection is fundamentally hard
     - Lesions are very small (5–40px on 640px input)
     - Fuzzy, poorly-defined boundaries
     - Severe overlapping and occlusion
     - No acne-specific pretrained model exists
   
2. **Switched to severity classification** — Much better
   - Now: DINOv2 + MLP head = **92% accuracy** ✓
   - Image-level grade (0–3) instead of bounding boxes
   - Still clinically useful (user knows severity level)
   - Same proven recipe as skin-type classifier

### Other Current Limitations
1. **Age Estimation** — Limited by UTKFace size (23K images)
   - Current: MAE = 4.4 years
   - Potential: MiVOLO backbone (520K images) → MAE ≈ 3 years

2. **Wrinkle Severity** — No gold-standard annotated dataset exists
   - Trained on proxy labels (derived from FFHQ)
   - Exact accuracy: 76.4%; but within±1: 99.6% (acceptable for approximate assessment)

### Planned Future Additions
- ✅ Wrinkle segmentation (notebook-06) — pixel-level wrinkle locations
- ⏳ MiVOLO age variant (3-year MAE)
- ⏳ Acne detection v2 (if domain-specific pretrained model emerges)

---

## 💡 Why This Architecture?

### Multi-Model Approach
Rather than one "skin analysis" model, we use **5 specialized models** because:
- Each task has different loss landscapes → different optimal architectures
- Modular → can swap/upgrade individual models (e.g., age estimator)
- Interpretable → user sees what each module detected
- Efficient → only run needed models

### Pretrained Backbones
All models start from strong pretrained weights:
- **YOLO:** COCO (objects)
- **U-Net++:** ImageNet (general vision)
- **DINOv2:** 142M unlabeled images (self-supervised)
- **ViT:** ImageNet-21k (21,000 classes)
- **EfficientNet-V2:** ImageNet-21k

This reduces overfitting on small fine-tuning datasets (1-30K images).

---

## 🎬 Quick Start (for Users)

1. **Install:**
   ```bash
   pip install -r requirements-app.txt
   ```

2. **Run Streamlit demo:**
   ```bash
   streamlit run app.py
   ```

3. **Or use in Python:**
   ```python
   from inference.pipeline import SkinAnalysisPipeline
   
   pipeline = SkinAnalysisPipeline()
   results = pipeline.analyze("path/to/face.jpg")
   print(results)
   ```

---

## 📚 References & Frameworks

- **YOLO:** Ultralytics YOLOv8
- **Segmentation:** Segmentation Models PyTorch (SegFormer, U-Net++)
- **Vision Transformers:** timm (DINOv2, ViT)
- **General:** PyTorch, scikit-image, OpenCV
- **Demo:** Streamlit
- **Deployment:** Docker, Hugging Face Spaces, Kaggle

---

## 📄 License & Ethics

- **Models:** Fine-tuned from public pretrained models (COCO, ImageNet-21k, etc.)
- **Datasets:** All publicly available
- **Disclaimer:** NOT a medical device; for research/demonstration only
- **Bias Awareness:** See `inference/postprocess.py` for fairness considerations

---

**Last Updated:** 2025  
**Project Status:** Active development  
**Author:** Shishiradh (Kaggle)
