# Notebook 04 — Age Estimation (VOLO-d1 + MiVOLO init, ordinal soft-label regression)

> **File:** [`notebooks/04-age-estimation-v2-mivolo.ipynb`](../notebooks/04-age-estimation-v2-mivolo.ipynb)
> **Produces:** `age_volo_mivolo_final.pt` → served as the **`age`** model.
> **Result:** **MAE 4.23 years** (RMSE 6.20, within-5y 69.5%) with **25.9 M params**.
> **Supersedes:** v1 ViT-B/16 ([`notebooks/04-age-estimation-vit-ordinal.ipynb`](../notebooks/04-age-estimation-vit-ordinal.ipynb)) — MAE 4.40y, 86 M params, retired.

The most technically interesting notebook twice over: how you *frame* "predict a number"
matters a lot, and the v2 backbone swap produced the best debugging story in the project.

---

## 1. The big idea

### 1a. Ordinal soft labels (unchanged from v1 — this is the part that already worked)

You could treat age as plain **regression** (one number, MSE loss) or plain **classification**
(101 classes, 0–100, cross-entropy). Both are flawed:
- Regression ignores uncertainty and is sensitive to outliers.
- Classification treats age 30 and 31 as totally unrelated classes (no notion of "close").

We use **ordinal regression with soft labels**, which gets the best of both:
1. **Soft label:** the true age `a` becomes a **Gaussian distribution** over 101 bins centred
   at `a` with **σ = 2 years**. So age 30 → a bell curve with most mass on 28–32. This teaches
   the model that "31 is almost as right as 30".
2. **Loss:** **KL-divergence** between the model's softmax over 101 bins and that Gaussian
   target — match the whole distribution, not just the peak.
3. **Decode by expected value:** the prediction is `Σ softmax(logits) · ageIndex`, i.e. the
   **mean** of the predicted distribution — a smooth continuous age, not an `argmax` bin.
   `serve/analyzer.py::_estimate_age` does exactly this, which is why the served output is
   e.g. `24.3` and not a hard integer.

**Interview line:** *"I modeled age as a distribution, not a scalar — Gaussian soft labels +
KL divergence + expected-value decoding. It captures ordinal structure and label noise, and
gives calibrated, continuous predictions."*

### 1b. Why the backbone changed

v1 used `vit_base_patch16_224.augreg_in21k` — strong, label-rich, but **generic**: pretrained
to recognise objects, not to read faces. The documented improvement lever was **MiVOLO**, an
age model trained on 500K+ faces. v1 had a "MiVOLO hook" wired in that `strict=False`-loaded
any `mivolo_*.pth` it found into the ViT backbone, under a code comment asserting
*"MiVOLO is ViT-B/16 based — backbone keys are compatible with partial loading."*

**That comment is wrong.** MiVOLO is built on **VOLO** (Vision Outlooker), not ViT. The v1 hook
could never have loaded those weights — it would have matched nothing, failed v1's
`len(miss) < 10` success gate silently, and fallen through to printing `MiVOLO weights not found
— using ImageNet-21k ViT-B/16.`, a message that reads like the file was absent rather than
incompatible. So v2 rebuilds the model on the *right* family: `timm volo_d1_224`, and
transplants the MiVOLO checkpoint into it with a shape-checked key map. The ordinal recipe
above carries over **unchanged** — only the backbone moved.

**Dataset:** `jangedoo/utkface-new` — ~23K face images, age in the filename
(`{age}_{gender}_{race}_*.jpg`). 85/15 split, seed 42. APPA-REAL is supported and optional.
The saved v2 notebook carries no output cells, so the deployed run's exact dataset attachment
isn't reproducible from this repo — the code path pools APPA-REAL in only if its `gt_avg_*.csv`
files are present.

---

## 2. Cell-by-cell

### Cell 1 — Setup + strict T4 enforcement
Asserts CUDA, prints the device, and **`raise SystemExit` if the GPU name doesn't contain
"T4"**. Kaggle's session metadata is not the runtime truth — you can request a T4 and land on
something else — and the epoch budget and batch size here are tuned for a T4. Better to abort in
five seconds than to discover it in the epoch log. Creates `checkpoints/age_volo/`.

### Cell 2 — Internet pre-check + installs
Opens a socket to `pypi.org:443` **before** touching pip and aborts with an actionable message
if Kaggle's Internet toggle is off. Then installs `timm==1.0.3` with `--no-deps`, and only if
timm isn't already importable (Kaggle ships it), plus albumentations and scikit-learn.

### Cell 3 — Load UTKFace (+ optional APPA-REAL)
Same defensive loader as v1: `os.walk(..., followlinks=True)` (Kaggle mounts datasets as
symlinks — without this you walk an empty tree), find the folder holding >100 files matching
`^\d+_`, parse the age out of the filename, clamp to 100. APPA-REAL is pooled in if its
`gt_avg_*.csv` files are present. Dedupe by path, shuffle with seed 42, hold out 15% for val.

### Cell 4 — `volo_d1_224` + the MiVOLO transplant *(the load-bearing cell)*
- `timm.create_model('volo_d1_224', pretrained=True, num_classes=0)` → **384-d** features
  (v1's ViT gave 768-d). **`pretrained=True` is the v2.1 fix** — see §3.
- Locates the MiVOLO `.pth` among the mounted datasets, unwraps whichever of
  `state_dict` / `model_state` / `model` / `state` it is nested under, then tries a list of
  prefixes (`''`, `'model.'`, `'module.'`, `'encoder.'`, `'backbone.'`, `'model.encoder.'`) and
  keeps whichever mapping matches the most keys.
- Every candidate key is filtered twice: it must **exist in the target state dict** *and*
  **have the same shape**. Then `load_state_dict(..., strict=False)`.
- **Guardrails:** prints `matched X/Y keys (Z%)`, prints the **first 8 unmatched backbone
  keys**, and `SystemExit`s if coverage < 50% — "not burning GPU on a bad init".
- Head is shape-identical to v1's, just a narrower input:
  `LayerNorm(384) → Linear(384→256) → GELU → Dropout(0.2) → Linear(256→101)`.
  `expected_age()` = `softmax · arange(101)`, summed.
- **25.9 M params total** — about **3× smaller than v1's 86 M** (v1's checkpoint was 344 MB),
  which matters directly: the Space runs on a free CPU tier under a 1 GB weight budget.

### Cell 5 — Train: two-phase + KL-div
`σ=2.0`, 40 epochs, batch 32, patience 10, **`UNFREEZE_AT = 5`** — half of v1's 10, because a
face-pretrained init doesn't need as long a head-only warm-up. Augs: `RandomResizedCrop(224,
scale 0.75–1.0)`, h-flip, colour jitter, light Gaussian noise, ImageNet normalise; val is a
plain resize. Frozen phase: AdamW on the head only at 1e-3. From epoch 6 the backbone unfreezes
at **1e-5** with the head at **1e-4** (discriminative LRs), cosine schedule, grad-clip 1.0.
Validated on **MAE**; the last checkpoint is written every epoch and the best one whenever val
MAE improves, so a Kaggle timeout is survivable and Cell 4's resume path can pick the run back
up.

### Cell 6 — Evaluate + export
Reloads the best checkpoint, recomputes MAE / RMSE / within-{1,3,5}y on the val split, and
copies to `age_volo_mivolo_final.pt` (+ `_last.pt`) for promotion as a Kaggle dataset.

**Serving:** `serve/analyzer.py` picks the architecture from the checkpoint *filename* —
anything containing `vitb16` builds the 768-d ViT v1 model, otherwise the 384-d VOLO v2 model.
That keeps the retired v1 checkpoint loadable as a fallback without a config flag.

---

## 3. The bug: 92% of the keys matched, and that made it worse

The **first** v2 attempt built the backbone with `pretrained=False` — reasoning "MiVOLO is
about to overwrite everything anyway, don't waste the download." The transplant reported:

```
transplant: prefix="..." matched 236/256 keys (92%)
unmatched backbone keys (first 8): ['patch_embed.conv...', ...]
```

92% is comfortably past the 50% abort threshold, so training ran. It finished at **MAE 5.69y** —
**worse than the v1 baseline it was meant to beat (4.40y)** — and the frozen phase had sat at
**~14.5y MAE**, which is about what you get from a model that has learned the age prior and
cannot see the face at all.

**Root cause.** The 20 unmatched keys were **all** of `patch_embed.*` — the convolutional stem
that turns pixels into tokens. MiVOLO stores it as **`patch_embed.conv1.*`**; timm's
`volo_d1_224` expects **`patch_embed.conv.*`**. At minimum a naming difference — and possibly
more: the shape-check can only compare shapes for keys that *exist in the target*, so `conv1.*`
was dropped by the filter before shapes were ever compared, which means we never established
whether the two stems are layout-compatible; `strict=False` meant nothing raised. The result was a
**randomly-initialised input stem feeding a face-tuned body**. The 92% that did load was
worthless because it was being fed noise — and with the backbone frozen for the first epochs
the head had nothing to learn from, hence the ~14.5y frozen phase and a final number below
baseline even after unfreezing partially repaired it.

**Why it was findable.** Nothing failed. No exception, no warning, no low-coverage abort — the
only signal in the entire run was the `unmatched backbone keys (first 8)` diagnostic print.
Reading that line and noticing that every entry was `patch_embed` is the whole debug.

**The fix — one keyword.** Build with **`pretrained=True`** so `patch_embed` starts from a real
ImageNet stem, then overlay the 92% of MiVOLO keys that *do* match. Now every parameter is a
trained parameter: an ImageNet stem under a face-tuned body instead of noise under one.

| | first attempt (`pretrained=False`) | v2.1 deployed (`pretrained=True`) |
|---|---|---|
| frozen phase | ~14.5y MAE | **5.25y** at epoch 1 |
| final | 5.69y (worse than v1) | **4.23y** |

**Two transferable lessons.** (1) A coverage *percentage* is not a health check — 8% of the keys
can be 100% of the input path. Weight the check by *which* keys are missing, not how many.
(2) `strict=False` buys flexibility by turning a crash into silence, so you have to pay for it
with a diagnostic that prints what it skipped.

---

## 4. Results (deployed run)

| Metric | v2.1 VOLO-d1 + MiVOLO **(deployed)** | v1 ViT-B/16 *(retired)* |
|---|---|---|
| MAE | **4.23 years** | 4.40 years |
| RMSE | **6.20 years** | 6.44 years |
| Within 1y | **20.2%** | 19.9% |
| Within 3y | **50.8%** | 50.6% |
| Within 5y | **69.5%** | 69.0% |
| Params | **25.9 M** | 86 M |

*(For the record, not deployed: the failed `pretrained=False` transplant finished at MAE 5.69y.)*

**Honest read:** v2.1 beats v1 on every metric while being 3× smaller, and for a free-tier CPU
deployment the size win is arguably the bigger one. But it is **not** what a full MiVOLO
fine-tune reaches — the official MiVOLO checkpoint we transplant from is
`model_imdb_cross_person_4.22_99.46.pth` (MAE 4.22 on IMDB), and this notebook's own stated
target was 3.8y, which we did not hit. It shouldn't be sold as a MiVOLO-grade result: we
transplanted a *partial* checkpoint into a differently-named timm model and trained on UTKFace
(~23K images). Age is also irreducibly noisy — humans disagree by years on the same face — so
within-1y at 20.2% is closer to the honest ceiling of the task than to a defect. The remaining
levers are unchanged: attach APPA-REAL, try mapping the `patch_embed.conv1.*` stem keys onto
timm's `patch_embed.conv.*` — untested, and Cell 4's own comment notes MiVOLO's stem is a
different conv layout, so the shape check may still reject them — and add test-time
augmentation.

## 5. Likely interview questions
- *Why soft labels / KL divergence instead of MSE?* → encodes ordinal closeness and label
  noise; predicts a distribution; decoding by expected value is smooth and calibrated.
- *Why decode by expected value, not argmax?* → continuous output, less sensitive to a single
  noisy peak bin.
- *Tell me about a bug nothing reported.* → §3: 92% key coverage cleared a 50% guard,
  `strict=False` swallowed the rest, and a random input stem under a face-tuned body produced a
  *worse-than-baseline* model (5.69y vs 4.40y). The one print of unmatched keys is what made it
  findable; the fix was `pretrained=True`.
- *Your guard said "abort under 50%" — why didn't it catch it?* → it counted keys instead of
  weighting them. The right guard asserts that specific critical prefixes (`patch_embed`, the
  first block) are covered, not that a percentage is high.
- *Why VOLO and not ViT?* → because MiVOLO is VOLO-based. v1's code comment claimed the
  opposite, and that wrong assumption is why the "MiVOLO hook" sat there for an entire version
  doing nothing.
- *Smaller model, better score — how?* → the parameters are better *placed*. 25.9 M of
  face-relevant capacity beats 86 M of generic ImageNet-21k capacity on a face task;
  pretraining domain outweighed parameter count here.
- *How would you get MAE < 3?* → try the stem-key mapping (untested — the shapes may not
  match), add APPA-REAL, keep the YuNet face-crop at inference, and add TTA.
