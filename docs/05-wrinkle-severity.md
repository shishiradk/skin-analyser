# Notebook 05 — Wrinkle Severity (EfficientNet-V2-L, ordinal)

> **File:** [`notebooks/05-wrinkle-severity-efficientnetv2l.ipynb`](../notebooks/05-wrinkle-severity-efficientnetv2l.ipynb)
> **Produces:** `wrinkle_best.pt` / `wrinkle_efficientv2l_final.pt` → served as the **`wrinkle`** model.
> **Result:** **~76% exact**, **~99.6% within-1 class** (4 grades). Trained on **proxy labels**.

The most "research-y" notebook: there is **no public annotated wrinkle dataset**, so we had
to *manufacture* the labels. Be ready to defend that honestly in an interview — it's a
strength (resourcefulness) if you're upfront about its limits.

---

## 1. The big idea

Grade forehead wrinkles into 4 ordinal classes: **none / mild / moderate / severe**.

**The label problem & our solution (proxy labeling):** since no labeled data exists, we
derive a weak label from **image texture**:
1. Crop the **forehead** region of each FFHQ aligned face (rows ~8–40% of height, centre 50%
   width — avoids hairline and eyebrows).
2. Compute **high-frequency texture energy** = `std(forehead − GaussianBlur(forehead))`.
   Wrinkles are high-frequency ridges, so more wrinkles → higher energy.
3. **Bucket by quartile** across the dataset → grades 0/1/2/3.

Because FFHQ spans all ages, older faces naturally land in higher-energy buckets, so the
proxy correlates with real wrinkles. It's imperfect (lighting, skin texture, and stubble all
add high-frequency energy too), but it's enough signal to learn a useful representation.

**Dataset:** `xhlulu/flickrfaceshq-dataset-nvidia-resized-256px` — FFHQ, 70K aligned 256px
faces. Labels are computed on the fly and cached to `wrinkle_labels.csv` (resume-safe).

**Interview line:** *"No labeled wrinkle data existed, so I built a texture-energy proxy
labeler over FFHQ — quartile-bucketed high-frequency energy in the forehead crop. The model
hits ~99.6% within-one-grade; I treat exact grade as approximate and would validate against a
small clinician-labeled set before trusting it."*

---

## 2. Cell-by-cell

### Cell 1–2 — Setup + install
GPU, dirs, `timm==1.0.3`, albumentations, sklearn.

### Cell 3 — FFHQ + proxy-label generation
- Walks `/kaggle/input` (`followlinks=True`, deep) to find FFHQ image folders (>500 images).
- `texture_energy()` does the forehead-crop + high-frequency-std computation per image.
- Computes **quartile thresholds** (Q25/Q50/Q75) over all energies and maps each image to a
  0–3 grade. Caches everything to `wrinkle_labels.csv` so a resumed run skips the recompute.
- 90/10 split, seed 42.

### Cell 4 — Model: EfficientNet-V2-L + ordinal head
- `timm.create_model('tf_efficientnetv2_l.in21k', pretrained=True, num_classes=0,
  global_pool='avg')` — a CNN (117.9 M params) chosen because **fine texture** is a CNN's
  strength (local high-frequency detail), more so than a patch-based ViT.
- Head: `BatchNorm1d(d) → Linear(d→512) → SiLU → Dropout(0.3) → Linear(512→4)`.
  **This exact head is what `serve/analyzer.py`'s `WrinkleModel` reconstructs** — the served
  weights load strict=True because the architecture matches byte-for-byte.
- **`ordinal_loss` = CE + 0.3·MSE(expected_grade, true)** — same ordinal trick as Notebook 01,
  which is why within-1 accuracy is so high (~99.6%).
- **Gradient checkpointing** (`set_grad_checkpointing(True)`): trades ~20% compute for ~50%
  less activation memory so the 118 M-param model fits on a T4 (16 GB) once the backbone
  unfreezes. **Batch size 24** (not 32) for the same reason. These two lines are the
  difference between "trains" and "OOM" — good systems-level detail to mention.

### Cell 5 — Train: two-phase (gentler LRs)
Same freeze→unfreeze pattern, but with **smaller** unfreeze LRs (backbone 5e-6, head 5e-5)
because the proxy labels are noisy — you don't want the backbone to over-fit noisy targets.
`torch.cuda.empty_cache()` at the unfreeze point clears fragmented memory before backbone
gradients allocate. Validated by exact accuracy + within-1; early stopping patience 15.

### Cell 6 — Evaluate + export
Prints exact accuracy, within-1, full report + confusion matrix, and **explicitly notes the
labels are texture-proxy, not clinician-annotated**. Exports `wrinkle_efficientv2l_final.pt`
(also keeps `wrinkle_best.pt`).

---

## 3. Results (reported)

| Metric | Value |
|---|---|
| Exact accuracy | ~76% |
| Within ±1 class | ~99.6% |

Read this as: the model reliably tells *roughly* how wrinkled a forehead is (almost never off
by more than one grade), but the exact grade is approximate — appropriate given proxy labels.

## 4. Likely interview questions
- *Where did the labels come from?* → texture-energy proxy over FFHQ; quartile buckets. Own
  the limitation: lighting/stubble confound it; validate on real labels before clinical use.
- *Why EfficientNet-V2-L instead of a ViT/DINOv2?* → wrinkles are fine local texture; CNNs
  capture high-frequency detail well; 21k-pretrained.
- *How did you fit 118 M params on a free T4?* → gradient checkpointing + batch 24 +
  empty_cache at unfreeze.
- *Why is within-1 ~99.6% but exact only ~76%?* → ordinal loss + adjacent-bucket proxy noise:
  errors are almost always one grade off.
- *How would you make it production-grade?* → collect a small clinician-labeled validation set,
  recalibrate thresholds, possibly segment wrinkles (a follow-up experiment) for localization.
