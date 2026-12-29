# Notebook 03 — Skin-Type Classification (DINOv2 ViT-B/14)

> **File:** [`notebooks/03-skin-type-classification-dinov2.ipynb`](../notebooks/03-skin-type-classification-dinov2.ipynb)
> **Produces:** `classifier_dinov2_final.pt` → served as the **`skin_type`** model.
> **Result:** **not fit for use.** 36.5% accuracy on 584 photos it had never seen. The 90.95%
> below is withdrawn as a measure of real accuracy; see the correction.

> **Correction, 2026-12-30.** The dataset holds about 3,152 files made from only about 1,124
> different photos: most photos appear several times as flipped, rotated or re-lit copies. The
> split was made by file, so about 86% of the validation images had a copy of the same photo in
> the training set. The model could score well by recognising the photo.
>
> | Test | Accuracy |
> |---|---|
> | Its own validation split, with copies in training | 90.95% |
> | 584 photos from another dataset that it had never seen | **36.5%** (95% CI 32.4-40.2) |
> | Always answering the most common class, same 584 photos | 40.2% |
>
> The two datasets give the same label to 99.6% of the 791 photos they share, so a difference in
> labelling does not explain the drop. (The labels were probably copied, not judged twice: see
> "Could a photo model work with clean data?" below.) The API leaves skin type out by default. `SKIN_TYPE_ENABLED=1`
> turns it back on, for example to score a new checkpoint with `eval/score_labelled.py`. Any new
> model must keep all copies of a photo on one side of the split and be tested on people it never saw.
> The rest of this page describes the original run as it happened.

## What replaced it: three questions

The routine needs to know whether skin is oily or dry, mainly to pick a moisturiser. One photo does
not show that, but the person notices it every day, so the results page asks
([`serve/skin_quiz.py`](../serve/skin_quiz.py); any client can use the same endpoints, see
[API.md](API.md#get-v2skin-questions)). Answering is optional.

1. About 30 minutes after washing, with nothing on your face, does your skin feel tight or flaky?
2. By midday, do your forehead and nose look shiny or feel greasy?
3. Do your cheeks get shiny or greasy too?

| Answers | Skin type | Moisturiser in the routine | Also adds |
|---|---|---|---|
| Cheeks get shiny (and "no" was not said for the forehead and nose) | oily | light gel | niacinamide |
| Forehead and nose get shiny, cheeks do not | combination | on the cheeks and dry spots only: ceramide if skin feels tight, simple if not | niacinamide on the forehead and nose |
| Forehead and nose do not get shiny, skin feels tight | dry | with ceramides | hyaluronic acid or glycerin |
| Forehead and nose do not get shiny, skin does not feel tight | normal | simple | |
| Anything else: a "not sure" or skipped answer that the rows above need, or answers that contradict each other | not clear | ceramide if skin feels tight and the cheeks were not called shiny, simple if not | |

For dry and normal the cheeks need no answer, because the nose makes the most oil on the face. The
page then says "your forehead and nose do not get shiny" and nothing about the cheeks.

When the scan also adds acne treatments or a retinoid, those dry the whole face. Combination skin then
moisturises all over: ceramide if it feels tight, light gel if not. Normal and unclear skin gets the
gel with acne treatments, unless the table already gives it ceramide. The answers never add or remove a
treatment.

**Where the rule comes from.** The four types and the 30-minute wait are how
[Cleveland Clinic](https://health.clevelandclinic.org/understanding-skin-types) describes the check at
home. The American Academy of Dermatology matches
[gel to oily skin, cream to dry skin](https://www.aad.org/public/everyday-care/skin-care-basics/dry/pick-moisturizer)
and tells people with combination skin to moisturise the dry spots and skip the oily areas. Nothing
was fitted to data.

**How far to trust it.** It is a rough guide, and it has not been tested on our own users.
- For: people who called their skin oily had 1.6 to 2.1 times the oil of people who called it dry
  ([62 women, 2020](https://pubmed.ncbi.nlm.nih.gov/31562649/)). Among 709 acne patients, measured oil
  fell in the order oily, combination, normal, dry
  ([2013](https://pubmed.ncbi.nlm.nih.gov/23279191/)). Oil is highest on the nose and lowest on the
  cheeks ([460 people, 2023](https://pubmed.ncbi.nlm.nih.gov/37753695/)), which is why shiny cheeks
  count as an oily face.
- Against: most people underestimate their oil, and only oily and dry differed clearly
  ([2002](https://pubmed.ncbi.nlm.nih.gov/12236886/)). Oil also peaks in summer
  ([2005](https://pubmed.ncbi.nlm.nih.gov/15998330/)), so the answer changes with the season.

A wrong answer costs little: it picks between moisturisers and gentle ingredients, never a treatment.

## Could a photo model work with clean data? No (2026-12-30)

We pooled both datasets, kept every copy of a photo and every photo of a person on one side of the
split, and tried again. The bar was set first: balanced accuracy of at least 0.60, with the lower 95%
limit above 0.50. Guessing gives 0.33.

| Test | Accuracy | Balanced accuracy |
|---|---|---|
| Live model, 561 photos sharing no photo or person with its training | 34.6% (30.6-38.6) | 0.366, fails |
| Best of 26 new models, clean split, 1,654 photos in 1,471 groups | 41.5% (39.2-43.7) | 0.414 (0.391-0.436), fails |
| The same model when copies may sit on both sides | **90.6%** (89.6-91.5) | 0.903 |

- **The last row explains the old 90.95%.** Copies alone produce it.
- **The labels are the main limit.** 42 photos appear twice under different ids, and their labels agree
  for only 24 of them (57%, 95% CI 43-71; chance is 34%). No model can score well against labels that
  disagree with themselves.
- **More photos like these would not help.** With 25, 50, 75 and 100% of the training photos the
  balanced accuracy was 0.38, 0.40, 0.41 and 0.41. Closer crops and larger pictures did not help either.
- **Hiding the face changes little** (0.37-0.39), so much of the small signal is not skin at all.

These models were small ones on top of a frozen DINOv2. A full fine-tune was not run: the rule said to
skip it when no quick test could reach 0.50, and the best upper limit was 0.436. So keep skin type off
and ask the person. A photo model would need new labels made by one consistent method, such as an oil
measurement, not more photos of this kind.

---

# The original run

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

## 3. Results (from the saved run, inflated by copies: see the correction above)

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
