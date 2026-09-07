# Notebook 02 — T-Zone / Facial-Region Segmentation (U-Net++ / EfficientNet-B4)

> **File:** [`notebooks/02-oily-region-segmentation.ipynb`](../notebooks/02-oily-region-segmentation.ipynb)
> **Produces:** `seg_unetpp_final.pt` → served as the **`oily_regions`** model.
> **Result:** **mIoU 0.932** (background 0.9765, t_zone 0.8805, general_oily 0.9389).

**Read this first.** This model segments the **anatomical T-zone**. It does **not** detect oil.
The labels it was trained on were *synthesized by a geometric rule we wrote ourselves* —
"top 35% of the skin bounding box + the nose = t_zone" — so **mIoU 0.932 measures how
faithfully the network reproduces that rule**, nothing more. No sebum, shine, or oiliness was
ever measured, labelled, or validated anywhere in this notebook. The name `oily_regions` is a
legacy name for a **region** model used as a **proxy** signal.

---

## 1. The big idea

We want to tell the user *where* on the face oil tends to accumulate. The honest chain of
reasoning is three links long, and only the first two are backed by data:

1. **Dermatology says the T-zone (forehead + nose) is the sebaceous-gland-dense region.**
   This is domain knowledge, not something this model learned.
2. **A segmentation net can find the T-zone reliably** — that is what we actually trained and
   what mIoU 0.932 scores.
3. **Therefore T-zone area is treated as a proxy for oil-prone area.** This link is an
   *assumption*, unvalidated by any measurement in this project.

The three classes:

| class | name | what it really is |
|------:|------|-------------------|
| 0 | background | not facial skin |
| 1 | t_zone | top 35% of the skin bbox, plus the annotated nose |
| 2 | general_oily | the remaining annotated facial skin |

### Where the labels came from (the whole problem)

There is **no public sebum- or oiliness-labelled face dataset**. So Cell 3 manufactures ground
truth out of **CelebAMask-HQ face-*part* annotations**: it takes the `skin` part mask, finds its
bounding box, declares the **top 35%** of that box "forehead", unions it with the `nose` part
mask to make class 1, assigns the rest of the skin to class 2, and everything else to 0.

That rule is a **deterministic function of the CelebA part masks**. The network is therefore
being asked to learn a fixed geometric transform of an existing annotation — which is why it is
so easy: **mIoU was already 0.9133 after a single epoch** (read it off the Cell 6 log), and the
remaining 40 epochs bought 0.019 — all of which had landed by epoch 26, since the last 15
epochs produced no improvement at all, which is what tripped the patience counter. A metric
that starts near its ceiling is a tell that the task is easy by construction, not that the
model is unusually good at a hard problem.

**Why this is still defensible.** Weak supervision is a legitimate, standard response to "no
labels exist": the T-zone genuinely *is* the oil-prone region, the resulting model does a real
and useful job (per-pixel facial-region parsing — though the only evaluation is 750 held-out
CelebAMask-HQ images, which are aligned and curated, so behaviour on in-the-wild selfies is
untested, and the YuNet crop in `serve/analyzer.py` is what tries to close that gap), and it
degrades gracefully — a wrong pixel is a slightly wrong region boundary, not a wrong medical
claim. What is **not** defensible is calling the output
"oiliness detection", so we don't.

**What would make a real oiliness claim possible:** sebumeter / Sebutape clinical readings, or
cross-polarised vs parallel-polarised photography to isolate specular shine, as per-pixel or
per-region targets. Failing that, the minimum credible step is a **small human-labelled
validation set** — a few hundred selfies where an annotator marks visibly shiny areas — scored
*separately* from the proxy mIoU. Neither exists yet.

**Why U-Net++ and not SAM 2:** SAM 2 would not build on Kaggle (dependency/build failures, noted
in the notebook header). U-Net++ with an ImageNet EfficientNet-B4 encoder is 20.8 M params,
trains in one session, and its dense nested skips give clean boundaries on the thin nose strip.

**Dataset:** `ipythonx/celebamaskhq` — CelebAMask-HQ faces with per-part masks. We use the
first 5,000 images (4,250 train / 750 val, seed 42, 512px).

---

## 2. Cell-by-cell

### Cell 1 — Setup + dataset discovery
GPU print (Tesla T4, 15.6 GB), working dirs, and a `find_in_input` walker that locates the
project/dataset by the folders it contains instead of a hard-coded path — Kaggle mounts
datasets at different paths run-to-run.

### Cell 2 — Install
`segmentation-models-pytorch` (0.5.0), `albumentations`, `timm`, headless OpenCV. SMP is what
gives us `UnetPlusPlus` with a pretrained encoder in one line.

### Cell 3 — Build the masks (the cell that defines what this model actually is; 10m40s for 5,000 images)
Per image:
1. Locate the CelebAMask-HQ part masks. Files are bucketed 2,000 per folder
   (`folder_id = img_id // 2000`, filenames `{img_id:05d}_{part}.png`) — a CelebA quirk you must
   handle or you silently load zero masks.
2. Binarise each part at `>128`, and `INTER_NEAREST`-resize to the image if shapes differ —
   **never bilinear on a label map**, it invents fractional class IDs.
3. **The invented rule.** `y_min, y_max` = vertical extent of the `skin` mask;
   `fh = y_max - y_min`; everything above `y_min + 0.35*fh` that is skin becomes *forehead*;
   `t_zone = clip(forehead + nose, 0, 1)`; skin below that line minus the t_zone becomes
   *general*. The 0.35 is a hand-picked constant. There is no anatomical landmark detection
   here — it is a horizontal line at a fixed fraction of a bounding box.
4. **Fallback** for a face with no `skin` annotation: two hard-coded proportional rectangles
   (`h*0.05–0.35 × w*0.15–0.85` for the forehead band, `h*0.35–0.70 × w*0.38–0.62` for the nose
   strip) so no image is wasted. Even cruder. The notebook never counts how often it
   fired — the **Skipped: 0** line only tracks unreadable images and near-empty masks, and a
   fallback mask is never near-empty, so the fallback rate is unmeasured. Note too that the
   fallback emits only class 1; it never produces a `general_oily` region at all. The split
   came out exactly 4,250 / 750.
5. Images are symlinked (instant, no copy); masks written as PNG.

### Cell 4 — Model + resume
`smp.UnetPlusPlus(encoder_name='efficientnet-b4', encoder_weights='imagenet', classes=3)` →
**20.8 M params**. Auto-detects a prior `seg_*/unet*.pt` in `/kaggle/input` to resume; this run
printed *Fresh start from ImageNet weights*.

### Cell 5 — Dataset + DataLoaders
`SegDataset` pairs `image` with `{stem}_mask.png` and pushes both through the **same**
albumentations call (`transform(image=..., mask=...)`) — jointly, so a flip flips the label too.
Train: `RandomResizedCrop(512, scale 0.7–1.0)`, hflip, colour jitter, light Gaussian noise. Val:
deterministic 512 resize. Batch 8 (512px on a T4). 532 train / 94 val batches.

Note the colour jitter: brightness/contrast/saturation ±0.3. If this model were really keying on
*shine*, jittering brightness that hard would be sabotage. It isn't, because the target is
geometry — another sign of what the network is actually learning.

### Cell 6 — Train (80 epochs, early-stopped at 41)
- **Loss:** plain `CrossEntropyLoss` per pixel. Adequate — no class here is rare enough to need
  Dice or Focal.
- **Optimiser:** AdamW lr 1e-4, wd 1e-4, cosine anneal to 1e-6 over 80 epochs.
- **Metric:** per-class IoU accumulated per batch, averaged over the 3 classes.
- Train loss 0.3023 → 0.0292. Best **mIoU 0.9320 at epoch 26**; patience 15 tripped and stopped
  it at epoch 41.

### Cell 7 — Evaluate + export
Reloads best, re-scores the val set per class, copies to `seg_unetpp_final.pt` (84.1 MB).
**t_zone is the weakest class at 0.8805** — it is a thin region and its forehead boundary is
fuzzy *because the proxy rule itself only defines it approximately*: a horizontal cut at 35% of
a bbox lands in a slightly different anatomical place on every face, so the label is noisy right
where the model is being asked to be precise. Background is easiest (0.9765) — it is large and
its boundary is a real edge, the face outline.

---

## 3. Results (from the saved run)

| class | IoU | note |
|---|---|---|
| background | 0.9765 | large region, real edge |
| t_zone | 0.8805 | thin; boundary defined only approximately by the proxy rule |
| general_oily | 0.9389 | large region |
| **mIoU** | **0.9320** | best at epoch 26, early-stopped at 41/80 |

| training fact | value |
|---|---|
| images | 5,000 CelebAMask-HQ (4,250 train / 750 val, seed 42) |
| resolution / batch | 512×512 / 8 |
| params / checkpoint | 20.8 M / 84.1 MB |
| mIoU after **1 epoch** | **0.9133** |

**All of the above is fidelity to synthesized labels.** There is no oiliness accuracy number in
this table because no oiliness measurement was ever taken.

### What the API actually returns

`serve/analyzer.py::_segment` runs the mask, then reports:

```
class_areas     = pixel share of each class over the whole 512×512 crop
oily_percentage = (t_zone + general_oily) * 100
skin_type_from_segmentation = oily >0.35 | combination >0.15 | normal/dry
```

Two things to be blunt about:
- `oily_percentage` is **the share of the face that is oil-*prone by anatomy***, not measured
  oiliness.
- Because it sums *both* skin classes over the whole frame, it is arithmetically **the fraction
  of the cropped image that is facial skin at all** — so it moves with framing and crop tightness
  as much as with anything about the face. The YuNet face-crop in front of every model
  (`serve/analyzer.py`) is intended to hold that framing roughly constant. Whether it actually
  does — and whether the hand-picked 0.35 / 0.15 cut points are stable across real framings —
  was never measured; those constants are uncalibrated. The genuinely informative field is `class_areas` — the
  **t_zone : general_oily ratio**, which is framing-invariant. The real `skin_type` answer comes
  from Notebook 03's classifier (90.95% on actual oily/dry/normal labels), not from here.

---

## 4. Likely interview questions

- ***How do you know it detects oiliness?*** → **I don't, and it doesn't.** It detects the
  T-zone. The labels were synthesized by a geometric rule I wrote — top 35% of the skin bbox
  plus the nose — so 0.932 mIoU measures agreement with that rule, not with sebum. The T-zone
  being oil-prone is dermatological domain knowledge I'm layering on top; the model contributes
  the *localisation*, not the *oiliness*. If you want a real oiliness claim, you need sebumeter
  or polarised-imaging labels, or at minimum a small human-labelled shine validation set — none
  of which exist here.
- *Then why ship it?* → because localising the T-zone is genuinely useful and genuinely solved,
  and no public sebum dataset exists. Weak supervision is the standard answer to "no labels".
  The mistake would be *naming* it detection, so the field is documented as "oil-prone by
  anatomy" and the actual oily/dry/normal call is delegated to Notebook 03's classifier.
- *Isn't 0.932 suspiciously high?* → yes, and that's the tell. mIoU was 0.9133 after **one
  epoch**. The target is a deterministic function of an annotation the network can already see,
  so the task is easy by construction. High score, easy problem — not a strong model on a hard
  problem.
- *Why is t_zone the weakest class (0.8805)?* → it's thin, so boundary pixels dominate its
  union; and its top/bottom edge is a horizontal cut at 35% of a bounding box, which lands
  somewhere slightly different on every face. The label is noisiest exactly where precision
  matters most.
- *What would you do next with a week?* → hand-label 200–300 selfies for visible shine and
  report a second, separate metric against that. Even at that size it converts "unvalidated
  proxy" into "proxy with a measured correlation", which is the honest claim.
- *Why U-Net++ over SAM 2 / SegFormer?* → SAM 2 wouldn't build on Kaggle; U-Net++'s nested skips
  give good thin-structure boundaries at 20.8 M params and one training session. For a target
  this easy, architecture was never the bottleneck — the labels are.
- *Why CrossEntropy and not Dice/Focal?* → no class is pathologically rare here; CE converged
  fine. Dice/Focal is the lever you pull when a class is tiny.
- *Why nearest-neighbour when resizing masks?* → bilinear interpolates between class IDs and
  produces labels like 1.4, which mean nothing.
- *Why does albumentations get the image and mask in one call?* → geometric augs must apply
  identically to both; passing them separately silently decouples the flip from its label.
