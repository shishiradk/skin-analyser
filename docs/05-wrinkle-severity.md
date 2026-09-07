# Notebook 05 — Wrinkle Severity (EfficientNet-V2-L, ordinal) — **RETIRED**

> ## STATUS: RETIRED. NOT SERVING. DELETED FROM THE SPACE.
>
> **Superseded by:** [`docs/06-wrinkle-segmentation.md`](06-wrinkle-segmentation.md) — a U-Net++
> / EfficientNet-B4 **binary segmentation** model at 1024px, trained on **1,000 real
> human-annotated masks** (FFHQ-Wrinkle / ICPR-2024), which is what the `wrinkle` key in
> `serve/analyzer.py` loads today.
>
> **Why it was retired:** its labels were **invented** — quartiles of a forehead
> texture-energy statistic. Its headline "~76% exact" was measured **against its own invented
> labels**, so it proved only that the model had learned to reproduce the labeller. On real
> selfies it collapsed to near-chance: measured **top-class confidence 0.31–0.49 on a 4-class
> problem** (chance = 0.25), with near-flat probability spreads.
>
> This page is kept as a **historical record**. The engineering below (texture-first backbone
> choice, ordinal loss, fitting 118M params on a free T4) is still good work; the *labels* are
> what killed it.

> **File:** [`notebooks/05-wrinkle-severity-efficientnetv2l.ipynb`](../notebooks/05-wrinkle-severity-efficientnetv2l.ipynb)
> **Produced:** `wrinkle_best.pt` / `wrinkle_efficientv2l_final.pt` — **no longer shipped**.
> **Reported result:** ~76% exact on its own proxy-labelled val split. **Not a real metric** — see §3.

---

## 1. The big idea (and the flaw baked into it)

Grade forehead wrinkles into 4 ordinal classes: **none / mild / moderate / severe**.

There is no public wrinkle-labelled classification dataset, so rather than stop, the notebook
**manufactured the labels** from image statistics — that decision is the whole story of this
model, good and bad.

**The proxy labeller** (Cell 3), exactly as implemented:

1. Crop the forehead of each FFHQ aligned face — rows **8–40%** of height, centre **50%** of
   width (avoids hairline and eyebrows).
2. High-frequency texture energy = `std(forehead − GaussianBlur(forehead, 5×5, σ=1.0))`.
   Wrinkles are high-frequency ridges, so more wrinkles should mean more energy.
3. Take the **Q25 / Q50 / Q75** of that energy across the images computed in that run and bucket
   each image into grade 0/1/2/3.

**Why this looked reasonable:** FFHQ spans all ages, so older faces do tend to land in
higher-energy buckets, and the proxy really is correlated with wrinkles.

**Why it was fatally wrong, stated plainly:**

- **Quartiles make the label distribution 25/25/25/25 by construction.** The "severity scale"
  is a rank within FFHQ's own energy histogram, not a property of any face. Nothing anchors
  grade 2 to a real clinical notion of "moderate".
- **The statistic is not wrinkle-specific.** Stubble, pores, lighting, skin tone, JPEG noise
  and sharpening all raise high-frequency energy exactly the same way a wrinkle does.
- **The augmentation fights the label.** Training uses `ColorJitter(contrast=0.3)` and
  `GaussNoise` — both directly perturb the very quantity the label was derived from.
- **The evaluation was circular.** The val split was labelled by the *same* function. Scoring
  76% against it measures agreement with the labeller, not with wrinkles — so the failure was
  invisible from inside the notebook.

**The consequence, measured later on real selfies:** top-class confidence **0.31–0.49** on 4
classes, near-flat spreads. That is a model that has learned very little transferable, dressed
in a good-looking number.

**Dataset:** `xhlulu/flickrfaceshq-dataset-nvidia-resized-256px` — FFHQ, 70K aligned 256px
faces. Labels computed on the fly, cached to `wrinkle_labels.csv` (resume-safe).

---

## 2. Cell-by-cell

### Cell 1–2 — Setup + install
GPU assert, working/checkpoint dirs, `timm==1.0.3`, albumentations, scikit-learn.

### Cell 3 — FFHQ discovery + proxy-label generation
- Walks `/kaggle/input` with **`followlinks=True`** and depth ≤ 8, collecting any folder with
  **>500 images**. (Kaggle mounts datasets as symlinks; without `followlinks` you find zero
  images — the same guard as every other notebook in this repo.)
- `texture_energy()` implements the forehead crop + high-frequency-std described above.
- Quartile thresholds computed over **all** energies, then `energy_to_label()` buckets to 0–3.
- Everything is persisted to `wrinkle_labels.csv` and re-loaded if present, so a resumed run
  skips the 70K-image recompute. **Side effect worth noting:** the thresholds are recomputed
  from whatever subset is new, so the label scale is not stable across partial runs.
- Split: `seed 42`, val = `max(500, 10%)`, rest train.

### Cell 4 — Model: EfficientNet-V2-L + ordinal head
- `timm.create_model('tf_efficientnetv2_l.in21k', pretrained=True, num_classes=0,
  global_pool='avg')` — **117.9M params**. A CNN was chosen deliberately: wrinkles are fine
  *local* high-frequency structure, which convolutional stacks capture better than a ViT that
  starts by averaging 14×14 or 16×16 patches. **This reasoning was right and it survived** —
  the replacement model is also a CNN (EfficientNet-B4 encoder), just solving segmentation
  instead of classification.
- Head: `BatchNorm1d(d) → Linear(d→512) → SiLU → Dropout(0.3) → Linear(512→4)`.
- **`ordinal_loss = CE + 0.3 · MSE(expected_grade, true)`** where
  `expected_grade = Σ softmax(logits)·[0,1,2,3]`. Same ordinal trick as Notebook 01: it makes a
  3-vs-0 error cost more than a 1-vs-0 error, which is correct for a graded scale. Also
  reusable — the same CE-plus-expected-value-MSE form is what the acne head (nb-01) uses. The age
  model went a different route: 101 Gaussian soft-label bins trained with KL-divergence.
- **Gradient checkpointing** (`backbone.set_grad_checkpointing(True)`): trades ~20% compute for
  ~50% less activation memory. Without it, 117.9M params OOM on a T4 (16 GB) the moment the
  backbone unfreezes. It is a no-op while the backbone is frozen, so phase 1 stays at full speed.
- Resume logic: local `wrinkle_best.pt` / `wrinkle_last.pt` first, else a symlink-following
  scan of `/kaggle/input` for any `*wrinkle*{best,last,final}.pt`.

### Cell 5 — Train: two-phase, deliberately gentle
- **`BATCH_SIZE = 24`**, not 32 — the second half of the memory fix. Checkpointing alone was
  not enough at unfreeze; 24 leaves headroom, at ~25% slower steps. Those two lines are the
  difference between "trains" and "OOM" on free hardware.
- Phase 1 (epochs 1–10): backbone frozen, head only, AdamW lr **1e-3**, cosine to 1e-6.
- Phase 2 (epoch 11+): unfreeze with **backbone 5e-6 / head 5e-5** — half the skin-type
  notebook's unfreeze LRs (backbone 1e-5 / head 1e-4), chosen *because the labels were known to be
  noisy* and a hot backbone would just memorise the labeller faster. Good instinct; wrong
  problem. `torch.cuda.empty_cache()` at the unfreeze point clears fragmented memory before
  backbone gradients allocate.
- Grad-clip 1.0, 60 epochs, early stop patience 15, checkpointing best-by-exact-accuracy.
- Validation tracks exact accuracy **and** within-±1 — the right pair of metrics for an ordinal
  task, pointed at the wrong ground truth.

### Cell 6 — Evaluate + export
Reloads best, prints exact accuracy, within-±1, `classification_report`, confusion matrix, then
exports `wrinkle_efficientv2l_final.pt`. The last two `print()` lines the cell is coded to emit
are the tell:

```
Note: labels are texture-proxy (not clinician-annotated).
Expect ~60-70% exact accuracy and ~90%+ within-1-class accuracy.
```

The caveat was written down at the time — but it stayed a footnote instead of blocking the
deploy. That is the actual process failure, and it is the reason the label-provenance question
is now asked *first* for every model in this repo (see the same audit applied to `oily_seg` in
[`docs/02-oily-segmentation.md`](02-oily-segmentation.md)).

---

## 3. Results — and why the good number is not real

| Measurement | Value | What it actually means |
|---|---|---|
| Exact accuracy, proxy-labelled val split | ~76% | Agreement with the **texture-energy labeller**, not with wrinkles. Circular. |
| Top-class confidence, real selfies | **0.31–0.49** | 4-class chance = **0.25**. Near-flat posteriors — effectively no decision. |

**What replaced it** ([nb-06 @1024](../notebooks/06-wrinkle-segmentation-1024.ipynb), live now):

| Model | Labels | Metric |
|---|---|---|
| **U-Net++ / EffNet-B4, binary seg @1024 (nb-06)** (deployed) | 1,000 **manual human-annotated** masks (FFHQ-Wrinkle, ICPR-2024) | Dice **0.6319**, IoU **0.4678**; severity **60.5%** exact, **95.5%** within-1, grade-MAE **0.440** |
| v2 — same architecture @512 (superseded) | same | Dice 0.6111, IoU 0.4463; severity 55.5% exact, 94.0% within-1, MAE 0.505 |
| **v1 — this notebook** (retired) | **invented** (energy quartiles) | ~76% "exact" against itself; 0.31–0.49 confidence on real input |

Note the headline inversion: the retired model's number (76%) is *higher* than the deployed
model's severity accuracy (60.5%) — and the deployed model is the one that works. **The 60.5%
is measured against human-drawn masks; the 76% is measured against a formula.** A lower number
against real ground truth beats a higher number against a fantasy, every time.

**The lesson, which is the point of keeping this page:** you cannot out-train bad labels. No
backbone, loss function, or memory trick recovers signal the labels never contained — and
*validating on the same proxy that generated the labels hides the failure completely*. The fix
was not a better model; it was going and finding 1,000 real annotated masks.

## 4. Likely interview questions

- *Why is this model retired?* → Its labels were quartiles of a forehead texture-energy
  statistic I invented. The 76% was scored against those same labels, so it only proved the
  net could imitate my formula. On real selfies top-class confidence was 0.31–0.49 on 4
  classes — chance is 0.25. I deleted it and rebuilt as segmentation on 1,000 human-annotated
  masks.
- *So the proxy-label idea was a mistake?* → Building it was fine — it unblocked me. **Trusting
  its validation set was the mistake.** A proxy label can bootstrap training; it can never be
  the thing you measure success against. The moment the eval set and the label generator share
  a function, the metric is a mirror.
- *How would you have caught it earlier?* → Hold out even 50 hand-labelled real faces before
  training. That is a couple of hours of work and it would have shown near-chance immediately,
  instead of after deployment.
- *Why EfficientNet-V2-L over a ViT?* → Wrinkles are fine local high-frequency texture; a
  conv stack keeps that resolution where a patch-embedding ViT averages it away up front. That
  call was correct and it carried into the replacement, which uses an EfficientNet-B4 encoder.
- *How did you fit 118M params on a free T4?* → Gradient checkpointing (~50% less activation
  memory for ~20% compute), batch 24 instead of 32, and `empty_cache()` at the unfreeze
  boundary to clear fragmentation before backbone gradients allocate.
- *Explain the ordinal loss.* → `CE + 0.3·MSE(Σ softmax·[0..3], target)`. Cross-entropy treats
  grades as unordered; the MSE term on the expected grade makes being 3 grades off cost more
  than being 1 off. The idea was sound enough to reuse in the acne head; the 101-bin age head
  uses a different ordinal objective (Gaussian soft labels + KL-divergence), sharing only the
  expected-value decode.
- *Why gentler unfreeze LRs than the skin-type notebook?* → I knew the labels were noisy, so I
  slowed the backbone to avoid over-fitting them. Correct reflex — but it was treating a data
  problem with an optimisation knob, which is exactly the trap.
- *What changed in the project because of this?* → Label provenance is now the first question
  for every model. That audit is why `oily_seg`'s doc states outright that its mIoU 0.932
  measures fidelity to a geometric T-zone rule derived from CelebAMask-HQ part annotations, and
  that no actual oiliness was ever measured.
