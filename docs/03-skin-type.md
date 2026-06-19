# Notebook 03 — Skin-Type Classification (DINOv2 ViT-B/14)

> **File:** [`notebooks/03-skin-type-classification-dinov2.ipynb`](../notebooks/03-skin-type-classification-dinov2.ipynb)
> **Produces:** `classifier_dinov2_final.pt` → served as the **`skin_type`** model.
> **Result:** **90.95% accuracy** (oily F1 0.92, dry 0.88, normal 0.92). Target was >0.85.

This is the **reference recipe** of the whole project — Notebook 01 (acne severity) is a copy
of it with a different head size and an extra ordinal loss. Understand this one and you
understand the family.

---

## 1. The big idea

Classify a face into **oily / dry / normal** (3 classes). The model is a frozen-then-
fine-tuned **DINOv2 ViT-B/14** backbone with a small MLP head. DINOv2's self-supervised
features are strong enough that a tiny head + a ~3K-image dataset reaches 91%.

**Dataset:** `shakyadissanayake/oily-dry-and-normal-skin-types-dataset` — 3,152 images
already split into `train/valid/test` (normal 1,274, oily 1,120, dry 758). The notebook
re-pools them and makes its own 80/20 split (2,522 train / 630 val).
*(The header also lists `shakib25/skin-type-dataset` as an alternative source with the same
class structure.)*

---

## 2. Cell-by-cell

### Cell 1 — Setup
GPU check, working dirs, and a `find_in_input` helper that locates a dataset by the folders
it contains (robust to Kaggle's per-run mount paths).

### Cell 2 — Install
`timm`, `transformers`, `albumentations`, `scikit-learn`. (printed: timm 1.0.25,
albumentations 2.0.8 — note the 2.x API, which is why `RandomResizedCrop` uses `size=`.)

### Cell 3 — Data loading (the robust part)
This cell is deliberately defensive because Kaggle datasets come in inconsistent shapes:
1. **Prints the `/kaggle/input` tree with `followlinks=True`.** Kaggle mounts datasets as
   **symlinks**, and `os.walk` does *not* follow symlinks by default — forget this and you
   "find" zero images. This single flag is the most common Kaggle data-loading bug.
2. **Finds the dataset by class folders** (`oily`/`dry`/`normal`), and if it lands inside a
   `train/`/`valid/`/`test/` split, walks **up** to the dataset root and pools all splits.
3. **Dedupes**, builds an 80/20 split (seed 42), and **symlinks** images into `train/`/`val/`
   class folders (symlink = instant, no disk copy; falls back to copy on OSError).
4. **Augmentation:** `RandomResizedCrop(224, scale 0.7–1.0)` (aggressive — skin texture is
   somewhat scale-invariant), flip, strong color jitter, light noise; ImageNet normalize.
   Val is a plain resize. Batch 32.

### Cell 4 — Model: DINOv2 ViT-B/14 + head
- `torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=True)` →
  downloads the 330 MB self-supervised backbone once (needs internet). Output dim 768.
- Head: `LayerNorm(768) → Linear(768→256) → GELU → Dropout(0.3) → Linear(256→3)`.
- **86.8 M params total, but only 0.2 M trainable at first** (head only) — that's the point
  of starting frozen.
- The `xFormers is not available` warnings are harmless (a perf optimization, not required).
- Resume auto-detection identical to the other notebooks.

### Cell 5 — Training: two-phase fine-tuning (watch the curve!)
This is the clearest demonstration of why two-phase works — you can read it straight off the
epoch log:
- **Epochs 1–10, backbone frozen, head lr 1e-3:** accuracy climbs to ~0.80 then *stalls* —
  the frozen features can only get you so far.
- **Epoch 11, unfreeze backbone (lr 1e-5, head 1e-4):** accuracy jumps **0.76 → 0.84 → 0.89
  → 0.91** over the next few epochs. Letting the backbone adapt — gently, at a 100× smaller
  LR than the head — is what unlocks the last 10 points.
- `CrossEntropyLoss(label_smoothing=0.1)`, AdamW, cosine LR, grad-clip 1.0, early stop
  (patience 15). Stopped at epoch 43, best **0.9095**.

### Cell 6 — Evaluate + export
Reloads best, prints a full `classification_report` + confusion matrix, copies to
`classifier_dinov2_final.pt`. The confusion matrix shows the expected error mode: **dry**
is the hardest class (smallest, and visually closest to "normal").

---

## 3. Results (from the saved run)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| oily | 0.932 | 0.917 | 0.924 | 240 |
| dry | 0.893 | 0.858 | 0.875 | 155 |
| normal | 0.898 | 0.936 | 0.917 | 235 |
| **accuracy** | | | **0.9095** | 630 |

## 4. Likely interview questions
- *Walk me through two-phase fine-tuning.* → freeze→train head→unfreeze with discriminative
  LRs; point at the epoch-11 jump as evidence.
- *Why label smoothing?* → discourages overconfidence on a small dataset, improves calibration.
- *Why is "dry" weakest?* → fewest samples + most visually ambiguous vs "normal".
- *Why symlinks for the split?* → avoid copying gigabytes; instant; fall back to copy if the
  filesystem disallows links.
- *What's the `followlinks=True` story?* → Kaggle datasets are symlinked; without it you read
  an empty tree — a real bug we guard against.
