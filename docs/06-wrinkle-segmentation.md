# Notebook 06 — Wrinkle Segmentation @ 1024px (U-Net++ / EfficientNet-B4)

> **File:** [`notebooks/06-wrinkle-segmentation-1024.ipynb`](../notebooks/06-wrinkle-segmentation-1024.ipynb)
> **Produces:** `wrinkle_seg_1024_final.pt` → served as the **`wrinkle`** model (**live**).
> **Result:** **Dice 0.6319 / IoU 0.4678**; derived severity **60.5% exact, 95.5% within-1**, grade-MAE 0.440.

This is the flagship story of the project: the wrinkle model went from a classifier trained on
labels *we invented* — near-chance on real faces — to a segmentation model trained on 1,000
**human-annotated** masks, and then to **native 1024px**, which beat the 512px run on every
single metric.

---

## 1. The big idea

**What v1 was, and why it had to die.** Notebook 05 graded foreheads into 4 classes with an
EfficientNet-V2-L. There was no wrinkle dataset, so the labels were *manufactured*: quartiles of
high-frequency texture energy in an FFHQ forehead crop. It scored ~76% exact — **on its own
proxy-labelled val set**, i.e. it learned to reproduce the label generator. On real selfies it was
near-chance: measured top-class confidence **0.31–0.49 on a 4-class problem** (chance = 0.25),
with near-flat probability spreads. That model is **retired and deleted from the Space**.

Three changes fixed it.

**1. Segmentation instead of classification.** A wrinkle is a *location*, not a category. Framed
as segmentation, every pixel is a supervised label (~1M per image instead of 1), the output is
**auditable in principle** — the prediction is a mask you can overlay and check against the
actual lines, rather than a bare class index — and severity becomes something *derived* from the
prediction rather than guessed directly. (Neither the notebook nor the current API surfaces that
overlay yet; `/analyze` returns only the derived coverage and grade.)

**2. Real human labels.** `karmagames/wrinkles-dataset` = **FFHQ-Wrinkle** (labhai, ICPR 2024):
1,000 face images with **manually annotated** wrinkle masks at 1024px. Licence is
**CC BY-NC-SA** — non-commercial, fine for a portfolio demo, would need relabelling or
relicensing for a product. That swap is the whole difference between "learned the label
generator" and "learned wrinkles".

**3. Native 1024px.** The masks are drawn at 1024px, where a wrinkle is a **1–3px line**.
Downscale to 512 and that ridge becomes a sub-pixel smear averaged into the surrounding skin —
the *label* survives resizing far better than the *signal* does. Full resolution is THE lever for
thin-structure segmentation, and the numbers agree: 1024 beat 512 on Dice, IoU, severity-exact,
within-1 and MAE simultaneously.

**Severity 0–3 without severity labels.** The dataset has masks, not grades. So severity is
derived: take the **fraction of pixels** the predicted mask covers and bucket it against
thresholds computed from the **ground-truth** coverage quartiles —
`[0.003173828125, 0.005396842956542969, 0.008197546005249023]` — which are **saved inside the
checkpoint** next to the weights so serving cannot drift from training.

**The systems problem.** 1024×1024 activations through a U-Net++ do not fit on a free T4 (16 GB)
at any useful batch size. The run gets there with **AMP (fp16) + batch 2 + gradient accumulation
×4 (effective batch 8)**, plus a best-effort **gradient-checkpointing** call on the encoder
(wrapped in a try/except — it degrades to no-checkpointing rather than failing). Total:
**7,600 s on a Tesla T4**.

---

## 2. Cell-by-cell

### Cell 1 — Setup + a *strict* T4 assert
Aborts outright if the allocated GPU is not a T4. That looks paranoid until you remember the
whole memory budget (batch 2 / accum 4 / checkpointing) was tuned for exactly 16 GB — running it
elsewhere silently changes what fits and what the effective batch means.

### Cell 2 — Install
`segmentation-models-pytorch` + `albumentations`, behind a socket connectivity probe and an
`importlib` check, so a resumed session doesn't re-pip what's already there.

### Cell 3 — Data @ 1024px (and where the thresholds come from)
1. Locates `images_wrinkles` / `manual_wrinkle_masks` by folder name (`followlinks=True`), pairs
   them by filename stem → **1,000 pairs**. Masks binarised at `>127`.
2. **Computes the severity thresholds here, not at inference:** mask coverage
   (`(mask>127).mean()`) over every 5th image, then the 25/50/75 percentiles. Honest caveat —
   that subsample spans the whole pool, so the thresholds are a property of the *dataset*
   (a fixed rescaling of a continuous quantity), not a held-out-clean learned parameter.
3. Seed-42 shuffle → **800 train / 200 val**.
4. Aug: `Resize(1024)`, h-flip, `Affine(rotate ±12°, scale 0.9–1.1)`, brightness/contrast,
   `CLAHE(p=0.3)` — local contrast equalisation, which is exactly the operation that makes a
   faint 1px ridge visible — then ImageNet normalise. Albumentations applies the geometry to
   image and mask jointly. Val is a deterministic resize. **Batch 2.**

### Cell 4 — Model + gradient checkpointing
`smp.UnetPlusPlus(encoder_name='efficientnet-b4', encoder_weights='imagenet', classes=1)` — one
output channel, i.e. a **binary** wrinkle logit map. Same architecture family as the oily-region
model (Notebook 02); U-Net++'s dense nested skips are what recover fine boundaries. Then
`encoder.model.set_grad_checkpointing(True)` inside a `try/except` (recompute activations in the
backward pass instead of storing them — the trade that buys the resolution). Resume logic scans
`best` → `last` → any `wrinkle_1024*.pt` in `/kaggle/input`.

### Cell 5 — Train at 1024 with AMP + accumulation
- **Loss = 0.5·Dice + 0.5·BCE(pos_weight=5).** Wrinkle pixels are well under 1% of the image, so
  plain BCE has a trivial minimum at "predict all zeros". `pos_weight=5` prices a missed wrinkle
  pixel 5× a false one, and the Dice term optimises overlap directly rather than per-pixel
  likelihood.
- **The accumulation mechanics that are easy to get wrong:** the loss is divided by `ACCUM`
  *before* `scaler.scale(...).backward()`, the optimiser steps only every 4th batch, and
  `scaler.unscale_(opt)` is called **before** `clip_grad_norm_` — clip a still-scaled fp16
  gradient and the 1.0 threshold means nothing.
- AdamW lr 1e-4 (wd 1e-4), `CosineAnnealingLR` to 1e-6 over 60 epochs, fast-forwarded on resume.
- Validation Dice/IoU every epoch under `autocast` at threshold 0.5, averaged per image
  (+1 smoothing). Save `last` each epoch, `best` on Dice, patience 12.
- **Best Dice 0.6319 at epoch 16; early-stopped at epoch 28 of 60.**

### Cell 6 — Evaluate: Dice **and** severity, then export
Reloads best, re-reports Dice/IoU, then does the part that makes the model usable: for every val
image it computes **GT severity** = `digitize(GT mask coverage, THR)` and **predicted severity** =
`digitize(predicted mask coverage, THR)` against the *same* thresholds, and scores exact /
within-1 / MAE plus a per-class report. Exports
`{'model_state', 'dice', 'severity_thresholds'}` → `wrinkle_seg_1024_final.pt`.

---

## 3. Results

**1024 native vs the superseded 512 run** ([`06-wrinkle-segmentation-unetpp.ipynb`](../notebooks/06-wrinkle-segmentation-unetpp.ipynb) —
same architecture, same data, same split):

| metric | **1024 (deployed)** | 512 (superseded) |
|---|---|---|
| val Dice | **0.6319** | 0.6111 |
| val IoU | **0.4678** | 0.4463 |
| severity exact | **60.5%** | 55.5% |
| severity within-1 | **95.5%** | 94.0% |
| severity grade-MAE | **0.440** | 0.505 |

*(The notebook's own stretch targets — Dice > 0.65, exact > 62%, within-1 > 96% — were narrowly
missed; it still won on every axis against 512.)*

**Per-class severity F1:**

| grade | none | mild | moderate | severe |
|---|---|---|---|---|
| F1 | 0.736 | 0.513 | 0.376 | 0.765 |

**Read the numbers correctly.**
*Dice 0.63 is a modest absolute number, and that is expected for this task.* Thin-structure
segmentation has a brutal denominator: a 1–2px offset on a 2px-wide line destroys the
intersection even though the wrinkle was found in the right place. I did not benchmark against
published FFHQ-Wrinkle results, so I make no claim about where 0.6319 sits relative to the
literature — the comparison I can defend is the internal one against the 512px run. Compare the
oily-region model's mIoU 0.932 (Notebook 02) — large blobs, where a 2px boundary error is noise.
That comparison is uneven in a second way worth stating: nb-02's masks are *synthesised* from
CelebAMask-HQ face-part geometry (top 35% of the skin bounding box = 'forehead'; forehead+nose =
t_zone), so 0.932 measures reproduction of a geometric rule, not detection of oil. The wrinkle
masks here are human-drawn, which makes 0.6319 the harder and more meaningful number of the two.

*Severity-exact 60.5% looks low for a purely mechanical reason.* The grade is a **quartile bucket
over a continuous coverage value**, so two faces either side of 0.005397 get different grades from
a hair's difference in predicted area. That is why the per-class F1 is U-shaped: `mild` (0.513)
and `moderate` (0.376) are bounded on **both** sides and bleed in both directions, while `none`
(0.736) and `severe` (0.765) are bounded on one. The honest headline is **within-1 = 95.5%** —
the remaining 4.5% (about 9 of 200 val images) are off by two grades or more, so large misgrades
are uncommon rather than absent.

**Serving must run at 1024.** `serve/analyzer.py` forces `size = 1024` when the checkpoint
filename contains `1024`, and reads `severity_thresholds` out of the checkpoint (falling back to
`[0.0032, 0.0054, 0.0082]`). Serve a 1024-trained model at 512 and the predicted coverage — and
therefore the grade — shifts silently, with no error raised anywhere. Reported confidence is the
mean sigmoid probability over the predicted pixels — or, when the mask is empty (a predicted
`none`), `1 - max(prob)` instead, which is a different quantity carried on the same scale and
feeds the same `low_confidence < 0.5` flag.

### Would other thresholds grade better? No (2026-12-30)

The thresholds were fitted on whole images, but the server cuts out the face first. So we refitted
them on the cut-out face and tested three versions on 200 validation photos. The pass rule was
written first: clearly better exact agreement, and no worse at phone distance.

| Thresholds | Exact, 100 unused photos | Exact, all 200 | Within one grade, all 200 |
|---|---|---|---|
| **Current (kept)** | **54.0%** | 55.5% | 91.0% |
| Fitted on the cut-out face | 55.0% (+1.0, 95% CI -8 to +10) | 60.0% (+4.5, CI -2 to +11) | 95.5% |
| Scaled by the size of the face box | 55.0% (+1.0, CI -9 to +10) | 59.0% (+3.5, CI -3.5 to +10) | 96.0% |
| Curve fitted to the model's own output | 53.0% (-1.0, CI -11 to +9) | not a fair test | not a fair test |

- **The first 100 photos showed +8 points and the next 100 showed +1.** The first gain was luck.
- **Two versions did make fewer errors of two grades or more** (within one grade 91.0% to 95.5% and
  96.0%), but only on tightly framed photos. At phone distance that gain is gone.
- **Thresholds are not what holds the grade back.** Even cut-offs tuned on the answers reach only
  63-65.5%. The predicted area runs from 0.6 to 2.0 times the true one, and a middle grade is only
  1.5-1.7 times wide. A better model, or fewer grades, is what would help.
- **Distance alone changes the grade for 1 face in 5** (20.5%) when the same face fills 35%, 25% or
  15% of the picture, nearly always by one grade. Scaling by the face box cuts that to 13.5%, but is
  not more accurate. Test it on real repeat selfies before using it for progress tracking.

### On photos from another source (2026-12-30)

The live wrinkle score was compared with one person's grades on 145 killa92 photos that the model had
never seen. The number is Spearman rho; 0 means no link and 1 means the same order.

| Human grade | Live wrinkle score | NVIDIA C-RADIOv3-B with a small head |
|---|---|---|
| Fine lines round the eyes | **0.64** (95% CI 0.51-0.75) | 0.47 |
| Forehead lines | 0.35 (0.18-0.51) | 0.48 |

So this model carries over to other people's photos, best for lines round the eyes. The NVIDIA head was
trained on photos from this same source and still did worse there. On the forehead the two are too close
to call (difference 0.13, CI -0.06 to 0.33). Only 56 of the 145 photos pass our photo check; on those the
live score gets 0.58 and 0.33. One grader, so treat it as a sanity check, not as a clinical result.

## 4. Likely interview questions
- *Why did you replace the classifier?* → its labels were invented (texture-energy quartiles). It
  scored ~76% on its own proxy val set but was near-chance on real faces — 0.31–0.49 top-class
  confidence on a 4-class problem. Reproducing your own label generator is not a result.
- *Why segmentation and not a better classifier?* → 1M supervised pixels per image instead of 1,
  an auditable output you can actually look at, and severity becomes derived rather than guessed.
  Real masks existed; grades did not.
- *Why 1024 and not 512?* → wrinkles are 1–3px at native res; 512 averages them into skin. The
  1024 run beat the 512 run on all five metrics (table above). It is a run-to-run comparison
  rather than a clean ablation — same data, same seed-42 split, same architecture and loss, but
  the batch schedule (8 → 2 with accum 4) and epoch budget (80 → 60) changed alongside the
  resolution.
- *How did 1024 fit on a T4?* → AMP fp16 + batch 2 + grad-accum ×4 (effective 8) + gradient
  checkpointing; and `unscale_` before grad-clipping, or the clip threshold is meaningless.
- *Why Dice+BCE with pos_weight, not plain BCE?* → positives are <1% of pixels; plain BCE's
  trivial minimum is an empty mask. Dice optimises overlap; `pos_weight=5` buys recall.
- *Is Dice 0.63 good?* → it is low in absolute terms, but the metric is far harsher for thin
  structures than for blobs: a 1–2px offset on a 2px line zeroes the intersection even when the
  wrinkle was located correctly. I have no published baseline to cite for this dataset; my
  defensible comparison is the internal one — 1024 beat the identical-architecture 512 run on all
  five metrics.
- *Then why is severity only 60.5% exact?* → quartile bucketing of a continuous coverage value;
  boundary cases flip to the adjacent grade. Hence within-1 95.5% and the U-shaped per-class F1.
- *Where do the thresholds live?* → in the checkpoint (`severity_thresholds`), loaded by the
  server, so training and serving can't drift apart.
- *What's still weak?* → 1,000 images is small; the thresholds are fit on a subsample of the whole
  pool rather than a clean holdout; the licence is non-commercial; and grades are area-derived,
  not clinician-assigned — I'd validate against clinician labels before any clinical claim.
