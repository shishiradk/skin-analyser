# Notebook 04 — Age Estimation (ViT-B/16, ordinal soft-label regression)

> **File:** [`notebooks/04-age-estimation-vit-ordinal.ipynb`](../notebooks/04-age-estimation-vit-ordinal.ipynb)
> **Produces:** `age_vitb16_final.pt` → served as the **`age`** model.
> **Result:** **MAE 4.40 years** (RMSE 6.44, within-5y 69%, within-3y 51%).

The most technically interesting notebook — how you frame "predict a number" matters a lot.

---

## 1. The big idea

You could treat age as plain **regression** (output one number, MSE loss) or plain
**classification** (101 classes, 0–100, cross-entropy). Both are flawed:
- Regression ignores uncertainty and is sensitive to outliers.
- Classification treats age 30 and 31 as totally unrelated classes (no notion of "close").

We use **ordinal regression with soft labels**, which gets the best of both:
1. **Soft label:** the true age `a` becomes a **Gaussian distribution** over 101 bins
   centered at `a` with σ = 2 years. So age 30 → a bell curve with most mass on 28–32.
   This teaches the model that "31 is almost as right as 30".
2. **Loss:** **KL-divergence** between the model's softmax over 101 bins and that Gaussian
   target — match the whole distribution, not just the peak.
3. **Decode by expected value:** the prediction is `Σ softmax(logits) · ageIndex`, i.e. the
   **mean** of the predicted distribution — a smooth continuous age, not an `argmax` bin.
   This is exactly what `serve/analyzer.py` does at inference, which is why the served output
   is e.g. `24.3` not a hard integer.

**Interview line:** *"I modeled age as a distribution, not a scalar — Gaussian soft labels +
KL divergence + expected-value decoding. It captures ordinal structure and label noise, and
gives calibrated, continuous predictions."*

**Dataset:** `jangedoo/utkface-new` — 23,708 face images, age in the **filename**
(`{age}_{gender}_{race}_*.jpg`), ages 1–100, mean 33. 20,152 train / 3,556 val.

---

## 2. Cell-by-cell

### Cell 1–2 — Setup + install
GPU check, dirs, `timm==1.0.3` pinned (the model name `vit_base_patch16_224.augreg_in21k`
must resolve), albumentations, sklearn.

### Cell 3 — Load UTKFace (+ optional APPA-REAL)
- Finds UTKFace by detecting a folder with >100 files whose names start with `digits_`.
- **Parses age from the filename** with `^(\d+)_`.
- Optionally pools in **APPA-REAL** (another age dataset) if present — more data, better MAE.
  It wasn't added in this run (UTKFace only).
- 85/15 split, seed 42. Prints age stats (range 1–100, mean 33.3, std 19.9).

### Cell 4 — Model: ViT-B/16 + ordinal head
- `timm.create_model('vit_base_patch16_224.augreg_in21k', pretrained=True, num_classes=0)`
  — a supervised ImageNet-21k ViT (strong, label-rich pretraining; good for a "read the face"
  regression task). `num_classes=0` strips timm's classifier so we get the 768-d feature.
- Head outputs **101 logits** (ages 0–100): `LayerNorm → Linear(768→256) → GELU → Dropout(0.2)
  → Linear(256→101)`.
- **`expected_age()`** helper = softmax · arange(101), summed → the decode step.
- **MiVOLO hook (optional):** if a `mivolo_*.pth` dataset is mounted, it partially loads those
  face-specialized weights into the backbone (`strict=False`, skipping the head). MiVOLO is
  trained on 500K+ faces and can push MAE under 3 years. Not used in this run → "Expected MAE
  3.5–5y" message. This is the documented path to improve the model.

### Cell 5 — Train: two-phase + KL-div
- `make_soft_label(age)` builds the Gaussian target distribution (σ=2y), normalized.
- `AgeDataset` returns `(image, soft_label_distribution, true_age)`.
- Loss: `F.kl_div(log_softmax(logits), soft, reduction='batchmean')`.
- Same two-phase schedule (freeze head-only 10 epochs → unfreeze backbone lr 1e-5 / head 1e-4).
  Watch the log: frozen phase sits at MAE ~5.0; the **moment the backbone unfreezes (epoch 11),
  MAE drops to 4.40 within 2 epochs**. Validated by **MAE** (lower is better); early-stopped
  at epoch 28, best at 13.

### Cell 6 — Evaluate + export
Reports MAE / RMSE / within-{1,3,5} years and exports `age_vitb16_final.pt`.

---

## 3. Results (from the saved run)

| Metric | Value |
|---|---|
| MAE | **4.40 years** |
| RMSE | 6.44 years |
| Within 1y | 19.9% |
| Within 3y | 50.6% |
| Within 5y | 69.0% |

**Honest read:** 4.4y MAE is solid for UTKFace-only with no face-specific pretraining. Age is
inherently noisy (even humans disagree by years), and UTKFace is only 23K images. The clear
improvement lever is MiVOLO init (the hook is already wired) or adding APPA-REAL.

## 4. Likely interview questions
- *Why soft labels / KL divergence instead of MSE?* → encodes ordinal closeness + label
  noise; predicts a distribution; decoding by expected value is smooth and calibrated.
- *Why decode by expected value, not argmax?* → continuous output, less sensitive to a single
  noisy peak bin.
- *How would you get MAE < 3?* → MiVOLO face-pretrained backbone (hook exists), add APPA-REAL,
  face alignment/cropping, test-time augmentation.
- *Why a supervised ViT here but DINOv2 elsewhere?* → age benefits from label-rich ImageNet-21k
  features; for the small skin datasets, DINOv2's self-supervised features generalized better.
  Picking the backbone per task is a deliberate design choice.
