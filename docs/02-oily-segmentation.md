# Notebook 02 — Oily-Region Segmentation (U-Net++ / EfficientNet-B4)

> **File:** [`notebooks/02-oily-region-segmentation.ipynb`](../notebooks/02-oily-region-segmentation.ipynb)
> **Produces:** `seg_unetpp_final.pt` → served as the **`oily_regions`** model.
> **Result:** **mIoU 0.932** (background 0.977, T-zone 0.881, general 0.939). Target was >0.85.

This is the only **pixel-level** model — it outputs a per-pixel mask, not a single label.

---

## 1. The big idea

We want to know *where* on the face is oily. The face's **T-zone** (forehead + nose) is the
anatomically oil-prone region, so we segment the face into **3 classes**:

| class | name | meaning |
|------:|------|---------|
| 0 | background | not skin |
| 1 | t_zone | forehead + nose (oil-prone) |
| 2 | general_oily | the rest of the facial skin |

At inference the served model turns these areas into an `oily_percentage` and a coarse
`skin_type_from_segmentation` (oily / combination / normal-dry).

**Two honest caveats that are great to raise in an interview:**
1. **There is no ground-truth "oiliness" dataset.** We **synthesize weak labels** from
   CelebAMask-HQ's *face-part* annotations: forehead (top 35% of the skin region) + nose
   → T-zone; remaining skin → general. So the model learns *anatomical regions that
   correlate with oiliness*, not measured sebum. This is **weak/proxy supervision** — a
   pragmatic move when no labeled data exists.
2. **We wanted SAM 2** (Segment Anything 2) but it would not build on Kaggle. We fell back
   to **U-Net++ with an EfficientNet-B4 encoder** — lighter (20.8 M params), trains in one
   session, and clearly good enough (0.93 mIoU).

**Dataset:** `ipythonx/celebamaskhq` — 30K face images + per-part mask annotations. We use
a 5,000-image subset (4,250 train / 750 val) for speed.

---

## 2. Cell-by-cell

### Cell 1 — Setup + dataset discovery
Prints the GPU, makes working dirs, and **searches `/kaggle/input`** for the project files /
dataset rather than hard-coding a path (datasets mount at different paths run-to-run).

### Cell 2 — Install
Installs `segmentation-models-pytorch` (SMP), `albumentations`, `timm`, headless OpenCV.
SMP is the library that gives us `UnetPlusPlus` with a pretrained encoder in one line.

### Cell 3 — Build the masks (the heart of this notebook, ~10 min)
For each image:
1. Find the matching CelebAMask-HQ part masks (`skin`, `nose`, …). Files are bucketed in
   folders of 2,000 (`folder_id = img_id // 2000`) — a CelebA quirk you must handle.
2. **Construct the 3-class mask:** take the skin region's bounding box; the **top 35%**
   becomes "forehead", `forehead + nose` → **T-zone (1)**; the remaining skin → **general (2)**;
   everything else stays **background (0)**.
3. A **fallback** draws a proportional T-zone rectangle if a face has no skin annotation, so
   no image is wasted.
4. Resizes masks to the image with **nearest-neighbour** interpolation (never blur a label
   map — bilinear would invent fractional class IDs).
Images are symlinked (fast, no copy); masks are written as PNG.

### Cell 4 — Model + resume
`smp.UnetPlusPlus(encoder_name="efficientnet-b4", encoder_weights="imagenet", classes=3)`.
U-Net++ adds **dense nested skip connections** over a plain U-Net, which recovers fine
boundaries (important for the thin T-zone). EfficientNet-B4 is a strong, efficient encoder
pretrained on ImageNet. Auto-detects a previous `seg_unetpp_*.pt` to resume.

### Cell 5 — Dataset + DataLoaders
`SegDataset` reads `image` + `{stem}_mask.png` and applies the **same** albumentations
transform to both (albumentations transforms images and masks jointly — critical so a flip
flips the label too). Train aug: `RandomResizedCrop(512, scale 0.7–1.0)`, flip, color
jitter, light Gaussian noise. Val: deterministic resize to 512. **512×512** is large for
segmentation — it preserves the thin nose/forehead boundaries (batch size 8 to fit T4 VRAM).

### Cell 6 — Train (80 epochs, early-stopped at 41)
- **Loss:** plain `CrossEntropyLoss` over the 3 classes (per pixel). It was enough; no Dice
  needed because the classes aren't extremely rare.
- **Optimizer/sched:** AdamW (lr 1e-4) + cosine anneal to 1e-6.
- **Metric:** mean IoU computed per class each epoch (intersection/union), averaged.
- **Checkpointing:** save `last` every epoch + `best` on mIoU; early stop after 15 epochs
  with no improvement. It hit **0.9320** by epoch 26 and stopped at 41.

### Cell 7 — Evaluate + export
Reloads best, prints **per-class IoU** (this is where you see T-zone is the hardest at 0.881
— it's thin and its boundary is fuzzy) and the mIoU, then copies to `seg_unetpp_final.pt`
in the Output tab.

---

## 3. Results (from the saved run)

| class | IoU |
|---|---|
| background | 0.977 |
| t_zone | 0.881 |
| general_oily | 0.939 |
| **mIoU** | **0.932** |

## 4. Likely interview questions
- *Where did the labels come from?* → synthesized from CelebAMask-HQ face-part masks
  (weak/proxy supervision); be upfront that it's anatomical, not measured sebum.
- *Why U-Net++ and not SAM2 / SegFormer?* → SAM2 wouldn't build on Kaggle; U-Net++'s nested
  skips give good boundaries cheaply; one-session training.
- *Why CrossEntropy and not Dice/Focal?* → classes aren't pathologically imbalanced here, CE
  reached 0.93; Dice/Focal would be the next lever if a class were rare.
- *Why nearest-neighbour resize on masks?* → bilinear would create non-integer class labels.
- *Why is T-zone IoU the lowest?* → thin region, fuzzy forehead boundary; the proxy label
  itself is approximate there.
