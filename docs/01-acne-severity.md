# Notebook 01 — Acne Severity Classification (DINOv2 ViT-B/14)

> **File:** [`notebooks/01-acne-severity-classification-dinov2.ipynb`](../notebooks/01-acne-severity-classification-dinov2.ipynb)
> **Produces:** `acne_severity_dinov2_final.pt` → served as the **`acne`** model.
> **Result:** **83.5% exact** accuracy, **100% within-1 grade**, grade-MAE **0.17** (target was >0.80 exact).

---

## 1. The big idea (and the most important interview story in this project)

We originally tried to **detect** individual acne lesions with YOLOv8 (bounding boxes per
pimple). It failed: **mAP@0.5 ≈ 0.27**. Lesions are tiny (5–40 px), have fuzzy borders,
overlap heavily, and there is no acne-specific pretrained detector to start from.

So we **reframed the problem**. Instead of *"where is every lesion?"* (hard) we ask
*"how severe is the acne overall?"* (a 4-class image-level grade, 0–3). That is a far
easier learning target, it is what a user actually cares about, and it reuses the exact
recipe that got our skin-type classifier to 91% (Notebook 03).

**Interview line:** *"When detection plateaued at 0.27 mAP, I changed the task framing
from localization to image-level ordinal classification — same data, a tractable target —
and went from unusable to 83% exact / 100% within-one-grade."* This shows judgment, not
just model-tuning.

| Grade | Label | Meaning |
|------:|-------|---------|
| 0 | mild | few comedones/papules |
| 1 | moderate | many papules/pustules |
| 2 | severe | nodules present |
| 3 | very_severe | extensive nodules/cysts |

**Dataset:** `shreyash1110/acne04-yolov8` (ACNE04, ~1.4K face images). The grade is
**encoded in each filename** (`levle0_*.jpg`, `level3_*.jpg`, …) — there is no separate
label file. That single fact drives the whole data-loading cell.

---

## 2. Cell-by-cell

### Cell 1 — Setup + strict T4 enforcement
Creates working/checkpoint dirs and **aborts unless the GPU is a T4**. Why so strict?
Earlier runs on other accelerators (P100) hit driver/kernel incompatibilities, so the
notebook refuses to waste a session on the wrong hardware — fail in 2 seconds, not 2 hours.

### Cell 2 — Internet pre-check + minimal installs
- Opens a 5-second TCP connection to `github.com:443`. DINOv2 is pulled from `torch.hub`,
  which **needs internet ON**; this fails fast with a clear message instead of dying 10
  minutes later inside pip.
- Installs **only what's missing**, and installs `timm` with `--no-deps` so pip does **not**
  try to re-resolve torch/torchvision (Kaggle already ships them; re-resolving pulls a
  broken CUDA wheel). This "import-first, install-only-the-gap" pattern is repeated in every
  notebook — it's the single biggest reliability fix.

### Cell 3 — Build the dataset from filenames
This is the cell that's unique to this task.
1. **Regex `lev(?:el|le)[ _-]?(\d)`** tolerates the messy spellings in the dataset
   (`levle0`, `level-3`, `level_2`).
2. **Walks `/kaggle/input` with `followlinks=True`** (Kaggle mounts datasets as symlinks)
   and prints the directory tree first — a diagnostic so a wrong/missing dataset is obvious.
3. **Dedupes by basename** so the same image appearing under `Images/` and `train/` is counted once.
4. **Stratified 80/20 split per grade (seed 42)** so every grade — including the rare
   `very_severe` (only ~137 images) — is represented in validation.
5. **Computes `GRADE_COUNTS`** (train images per grade) — later turned into class weights.
6. **Augmentation:** `RandomResizedCrop(scale=0.8–1.0)` is deliberately **mild** (vs the
   aggressive crop in nb-03) so lesions aren't cropped out of frame; plus flip + light
   color jitter. Note `RandomResizedCrop(size=(224,224))` — the **keyword `size=`** is
   required by albumentations 2.x (positional args silently break). ImageNet normalization
   because the backbone expects it.

### Cell 4 — Model: DINOv2 ViT-B/14 + MLP head
- **Backbone:** `dinov2_vitb14` (86 M params) loaded *pretrained*. DINOv2 is self-supervised
  on 142 M images → extremely strong general visual features with **no labels**, which is
  exactly what you want when your fine-tuning set is small (~1.4K images).
- **Head:** `LayerNorm(768) → Linear(768→256) → GELU → Dropout(0.3) → Linear(256→4)`.
  Small head on top of frozen-then-unfrozen features.
- **Resume logic:** looks for a local `best/last.pt`, then any mounted
  `acne-severity-checkpoint` dataset, so a 2nd Kaggle session continues instead of restarting.

### Cell 5 — Training: two-phase + weighted CE + ordinal penalty
Three ideas worth being able to explain:
1. **Two-phase fine-tuning.** Epochs 1–10: **freeze the backbone**, train only the head
   (fast, stable, protects pretrained features while the random head settles). Epoch 11+:
   **unfreeze** with discriminative LRs — backbone `1e-5`, head `1e-4` — so the powerful
   features adapt gently while the head keeps learning faster.
2. **Class weights** (inverse frequency) + `label_smoothing=0.1` to counter ACNE04's
   imbalance (mild/moderate dominate; very_severe is rare).
3. **Ordinal MSE penalty** (`ORDINAL_W=0.3`). Plain cross-entropy treats grades as unordered:
   predicting `mild` for a `very_severe` face is penalized the same as predicting `moderate`.
   But grades are **ordered**. We compute the *expected* grade
   `E = Σ softmax · gradeIndex` and add `0.3 · MSE(E, true)`, so far-off predictions are
   penalized more. This is what drives **within-1 to 100%**.
   `CosineAnnealingLR`, gradient clipping (1.0), early stopping (patience 15), and best/last
   checkpointing round it out.

### Cell 6 — Evaluation + export
Reloads the best checkpoint and reports **exact accuracy, within-1, grade-MAE**, a full
`classification_report`, and a confusion matrix, then copies the weights to the Kaggle
**Output** tab as `acne_severity_dinov2_final.pt`. You then *promote* that output to a
Kaggle dataset (`acne-severity-checkpoint`) so it can be downloaded for serving.

---

## 3. Results (verified from the run)

| Metric | Value |
|---|---|
| Exact accuracy | **0.835** |
| Within-1 grade | **100%** |
| Grade MAE | **0.166** |

The only soft spot is `very_severe` recall (~0.65) — pure class imbalance (few examples).
The model plateaued at the LR floor, so it was **not** retrained further.

## 4. Likely interview questions
- *Why classification instead of detection?* → see §1 (task reframing after 0.27 mAP).
- *Why DINOv2 over a supervised ImageNet ViT?* → self-supervised features generalize better
  on small medical-ish datasets; no class bias from ImageNet labels.
- *How do you handle class imbalance?* → stratified split + inverse-frequency class weights +
  label smoothing; report per-class recall, not just accuracy.
- *Why is within-1 so high?* → the ordinal MSE term makes the model's mistakes "near misses".
- *What would you do with more time?* → collect more `very_severe` examples or oversample them;
  try ordinal-regression heads (CORN/CORAL) instead of softmax+MSE.
