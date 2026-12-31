# Notebook 01 — Acne Severity Classification (DINOv2 ViT-B/14)

> **File:** [`notebooks/01-acne-severity-classification-dinov2.ipynb`](../notebooks/01-acne-severity-classification-dinov2.ipynb)
> **Produces:** `acne_severity_dinov2_final.pt` → served as the **`acne`** model.
> **Result:** **83.45% exact** accuracy, **100% within-1 grade**, grade-MAE **0.166** (target was >0.80 exact),
> all on ACNE04's own photos. On ordinary photos it catches strong acne and misses mild acne: see §5.
> **v2 experiment** ([`01-acne-severity-v2-balanced.ipynb`](../notebooks/01-acne-severity-v2-balanced.ipynb)) tied exactly and was **not** deployed — see §4.

---

## 1. The big idea (and the most important interview story in this project)

We originally tried to **detect** individual acne lesions with YOLOv8 (bounding boxes per
pimple). It failed at roughly 0.27 mAP. (That earlier YOLOv8 run is not preserved in this
repo — the figure is carried over from the project notes, not from a committed notebook
output.) Lesions are small relative to the frame, have fuzzy borders, overlap heavily, and
there is no acne-specific pretrained detector to start from.

So we **reframed the problem**. Instead of *"where is every lesion?"* (hard) we ask
*"how severe is the acne overall?"* (a 4-class image-level grade, 0–3). That is a far
easier learning target, it is what a user actually cares about, and it reuses the exact
recipe as our skin-type classifier (Notebook 03; its 91% was later found to be inflated by
duplicate photos, see the correction there).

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

**Dataset:** `shreyash1110/acne04-yolov8` (ACNE04, **1,457 face images**). The grade is
**encoded in each filename** (`levle0_*.jpg`, `level3_*.jpg`, …) — there is no separate
label file. That single fact drives the whole data-loading cell. It is also a small
dataset, which is the thread that runs through §4.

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
4. **Stratified 80/20 split per grade (seed 42)**, with a floor of 5 val images per grade,
   so every grade — including the rare `very_severe` — is represented in validation.
5. **Computes `GRADE_COUNTS`** (train images per grade) — later turned into class weights.
6. **Augmentation:** `RandomResizedCrop(scale=0.8–1.0)` is deliberately **mild** (vs the
   aggressive crop in nb-03) so lesions aren't cropped out of frame; plus flip + light
   color jitter. Note `RandomResizedCrop(size=(224,224))` — the **keyword `size=`** is
   required by albumentations 2.x (the 1.x positional signature no longer works). ImageNet
   normalization because the backbone expects it.

### Cell 4 — Model: DINOv2 ViT-B/14 + MLP head
- **Backbone:** `dinov2_vitb14` (86 M params) loaded *pretrained*. DINOv2 is self-supervised
  → extremely strong general visual features with **no labels**, which is exactly what you
  want when your fine-tuning set is 1,457 images.
- **Head:** `LayerNorm(768) → Linear(768→256) → GELU → Dropout(0.3) → Linear(256→4)`.
  Small head on top of frozen-then-unfrozen features.
- **Resume logic:** looks for a local `best/last.pt`, then any mounted
  `acne-severity-checkpoint` dataset, so a 2nd Kaggle session continues instead of restarting.

### Cell 5 — Training: two-phase + weighted CE + ordinal penalty
Three ideas worth being able to explain (50 epochs, patience 15):
1. **Two-phase fine-tuning.** Epochs 1–10: **freeze the backbone**, train only the head
   (fast, stable, protects pretrained features while the random head settles). Epoch 11+:
   **unfreeze** with discriminative LRs — backbone `1e-5`, head `1e-4` — so the powerful
   features adapt gently while the head keeps learning faster.
2. **Class weights** (inverse frequency) + `label_smoothing=0.1` to counter ACNE04's
   imbalance (mild/moderate dominate; severe/very_severe are rare).
3. **Ordinal MSE penalty** (`ORDINAL_W=0.3`). Plain cross-entropy treats grades as unordered:
   predicting `mild` for a `very_severe` face is penalized the same as predicting `moderate`.
   But grades are **ordered**. We compute the *expected* grade
   `E = Σ softmax · gradeIndex` and add `0.3 · MSE(E, true)`, so far-off predictions are
   penalized more. This is the mechanism intended to turn far-off errors into near misses;
   within-1 came out at 100%, though no `ORDINAL_W=0` ablation was run to isolate how much
   of that the ordinal term is responsible for.
   `CosineAnnealingLR`, gradient clipping (1.0), early stopping, and best/last
   checkpointing round it out.

### Cell 6 — Evaluation + export
Reloads the best checkpoint and reports **exact accuracy, within-1, grade-MAE**, a full
`classification_report`, and a confusion matrix, then copies the weights to the Kaggle
**Output** tab as `acne_severity_dinov2_final.pt`. You then *promote* that output to a
Kaggle dataset (`acne-severity-checkpoint`) so it can be downloaded for serving.
In production, `serve/analyzer.py` YuNet-crops the largest face (with forehead/chin margin)
**before** this model sees the image — it was trained on tight face crops, not selfies.

---

## 3. Results (from the Kaggle training run)

*The committed notebook is saved without output cells, so these numbers come from the run
log, not from the file.*

| Metric | Value |
|---|---|
| Exact accuracy | **0.8345** |
| Within-1 grade | **100%** |
| Grade MAE | **0.166** |

The only soft spot is **`severe` recall (0.65)** — pure class imbalance. Training used a
cosine schedule down to a 1e-7 LR floor with patience 15, and was not retrained further on
this recipe. Fixing that recall is exactly what v2 set out to do.

---

## 4. The v2 experiment — a measured null result (not deployed)

> **File:** [`notebooks/01-acne-severity-v2-balanced.ipynb`](../notebooks/01-acne-severity-v2-balanced.ipynb)
> **Outcome:** exact tie with v1 on every headline metric. **v1 retained in production.**

**Hypothesis.** v1's one weakness is `severe` recall at 0.65. Inverse-frequency class
weights re-weight the *loss*, but the rare grades still appear in only a handful of
batches per epoch, so their gradient signal is bursty. Balance the *sampling* instead and
every batch should contain severe/very_severe examples.

**The change is three lines.** Everything else — seed-42 stratified split, DINOv2 ViT-B/14,
the same head, two-phase freeze/unfreeze at epoch 11, `ORDINAL_W=0.3`, 50 epochs, patience
15 — is byte-identical to v1:

1. `WeightedRandomSampler` over the train set with per-sample weight `1 / GRADE_COUNTS[g]`,
   `num_samples=len(train_s)`, `replacement=True`.
2. The train `DataLoader` swaps `shuffle=True` → `sampler=sampler`.
3. `CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)` → `CrossEntropyLoss(label_smoothing=0.1)`.

**Why (3) matters — the honest caveat.** A balanced sampler and inverse-frequency loss
weights are two implementations of the *same* correction. Stacking them would
double-correct: a rare image is drawn ~N× more often *and* each of those draws is scaled up
in the loss, so the effective correction compounds. We did not run that combination —
dropping the weights was a reasoning call, made partly to keep v2 a clean single-variable
change. v2 therefore keeps the sampler and drops the weights. (`class_weights` is still computed and
printed in Cell 5 for comparability, but is no longer passed to the loss — worth knowing if
you read the cell and wonder why it's there.)

**Result:** the intervention did nothing.

| Metric | v1 (deployed) | v2 (balanced sampler) |
|---|---|---|
| Exact accuracy | 0.8345 | **0.8345** |
| Within-1 grade | 100% | **100%** |
| Grade MAE | 0.166 | **0.166** |
| `severe` recall | 0.65 | **0.62** |
| `very_severe` recall | — | **0.926** |

An exact tie on all three headline metrics, and the one number we were targeting moved the
**wrong** way: `severe` recall 0.65 → 0.62, while `very_severe` reached 0.926. The sampler
did not create new discriminative signal — it **traded errors between the two rare
classes**. Oversampling shows the model the same handful of severe images more times; it
does not show it a *new* severe image, and with a 1,457-image set there is nothing more to
extract. The two rare grades are also the pair most confusable with each other (nodules vs
extensive nodules/cysts), so pressure on one class simply leaks into the other.

**Decision: do not ship.** v2 is not deployed; `serve/analyzer.py` still loads the v1
checkpoint. Swapping a production model for a tie — with the target metric slightly worse —
buys nothing and costs a redeploy plus a second lineage to maintain. The experiment's real
output is the *conclusion*: **the ACNE04 dataset is at its ceiling for this recipe, and the
next real gain comes from more labelled severe/very_severe images, not from another
re-weighting scheme.** That closes off a whole family of cheap tricks (focal loss, harder
oversampling, threshold tuning) and points the next unit of effort at data collection.

---

## 5. On ordinary photos: it misses mild acne (2026-12-30)

The 83.45% comes from ACNE04's own validation photos. We also ran the live model on 145 killa92 photos
that it had never seen, mostly front-facing, each graded 0-5 for acne by one person.

| What the live score has to tell apart | AUC (0.50 = guessing) |
|---|---|
| Any acne from none | 0.50 (0.41-0.60) |
| Grade 2 or more from the rest | 0.49 (0.37-0.61) |
| Grade 3 or more from the rest (11 people) | 0.69 (0.45-0.89) |
| Grade 4 or more from the rest (4 people) | 0.98 (0.95-1.00) |

So it catches strong acne and does not see a few pimples. A score under 25 used to read "clear", and 26
of the 30 people with grade 2 and 5 of the 7 with grade 3 got that word. It now reads "clear to mild".
The code is fine; the same code follows ACNE04's own grades closely.

**Why.** The training photos are not like a phone photo.
- They are taken from the side in a clinic, and every face has acne. There is no front view and no
  clear skin.
- 71% of the "very severe" photos are small web pictures, against 3-5% of the two lowest grades. The
  model can use a small, soft picture as a sign of bad acne.

**It also sees acne where there is none.** We ran it on 141 other people (press, portrait and stock photos,
and 27 phone photos from a salon), graded by two AI graders. 121 of them have no breakouts or next to none,
and the model gave 59 of those a score of 25 or more, where the routine starts to advise acne treatment. On
the photos that pass our own photo check it was 28 of 56. The 18 highest were looked at: mostly older faces
with wrinkles, freckles or red skin. On the killa92 photos it was rare (7 of 101 people without acne), so how
often it happens depends on who is in the photo. Moving the limit is no cure: at 35 the wrong ones fall from
59 to 26, but of the 23 people with grade 3 or more it then finds 8 instead of 12.

**What helps: look for pimples instead of grading the whole face.** ACNE04 also has a box round every
pimple. We taught a small model on top of a frozen image model whether a 16-pixel patch of the face
holds a pimple, using ACNE04 only, and used the average over the face as the score.

| Trained on ACNE04, tested on the 145 photos | Spearman rho with the human grade | Grade 2+ AUC |
|---|---|---|
| Live model, whole face | 0.03 (-0.14-0.21) | 0.49 |
| NVIDIA C-RADIOv3-B, whole face | 0.05 (-0.12-0.23) | 0.55 |
| NVIDIA C-RADIOv3-B, pimple patches | **0.37 (0.22-0.51)** | 0.73 |
| DINOv2-B (the size we run now), pimple patches | **0.40 (0.25-0.53)** | 0.75 |
| Same, with half of the "no pimple" patches taken from right beside a pimple | **0.46 (0.31-0.58)** | 0.79 |
| The live acne model's own features, pimple patches | 0.31 (0.16-0.45) | 0.72 |

Each pimple row is the average of 10 random draws of training patches; single draws of the NVIDIA row
ran from 0.25 to 0.42. The rule was written first (rho at least 0.35, lower limit above 0.15, and
better than the live score) and the averaged NVIDIA and DINOv2-B rows pass it. DINOv3-B, one draw, got
0.28 and does not. The versions after the NVIDIA row were a second look at the same photos.

**It is not ready for users.** It lights up the jaw edge on clear skin, because that is where most
pimples are in the side views. Compared at the same number of false alarms:

| Among 78 people with no acne and 41 with grade 2 or more | Finds, with 9 false alarms | Finds, with 16 false alarms |
|---|---|---|
| Live score | 9 of 41 | 11 of 41 |
| Pimple patches (DINOv2-B, with the nearby patches) | 10 of 41 | 24 of 41 |
| NVIDIA C-RADIOv3-B, learned from graded front-facing photos | 19 of 41 | **31 of 41** |

The last row was learned from killa92 itself, always tested on photos left out, so it must not ship
([TRAINING-RUNBOOK](TRAINING-RUNBOOK.md)). It shows what 100-150 of our own graded photos should bring,
and they are the same photos the other concerns need ([NEW-CONCERNS](NEW-CONCERNS.md)). The
collection kit in `collect/` grades acne too since 2026-12-30. The numbers are small and there was one
grader, so read the counts as a direction, not as a promise.

**A better reader is built, but switched off.** The skin reader learned from computer-made faces with AI grades
instead of ACNE04. On 196 photos graded by a person it agrees with that person at 0.58, where this model has
0.17; on 1,124 ACNE04 faces it agrees with the dermatologists at 0.75. What it can do, what is not proven
and why it is off: [NEW-CONCERNS](NEW-CONCERNS.md#ai-graders-as-teachers-the-skin-reader-2026-12-30).

**Until then,** read a low acne score as "no strong acne seen", not as "clear skin", and a score of 25-50 on an
older or freckled face with doubt.

---

## 6. Likely interview questions
- *Why classification instead of detection?* → see §1 (task reframing after 0.27 mAP).
- *Why DINOv2 over a supervised ImageNet ViT?* → self-supervised features generalize better
  on small medical-ish datasets; no class bias from ImageNet labels.
- *How do you handle class imbalance?* → stratified split + inverse-frequency class weights +
  label smoothing; report per-class recall, not just accuracy. And — see §4 — I measured
  whether a balanced sampler beat the weights. It didn't.
- *Why is within-1 so high?* → the ordinal MSE term makes the model's mistakes "near misses".
- *Tell me about an experiment that failed.* → v2. Clean single-variable change, exact tie,
  target metric slightly worse. I didn't ship it. A negative result you can act on is a
  result: it told me the bottleneck is data volume, not the loss function.
- *Why not just ship v2 anyway — it's not worse overall?* → a tie is not an improvement.
  Redeploying costs a validation pass and leaves two checkpoints to maintain, for zero user-
  visible gain and a small regression on the exact metric that motivated the work.
- *Why did you drop the class weights in v2 instead of keeping both?* → the sampler and the
  weights correct the same imbalance; stacked, the correction compounds and the model
  over-predicts rare grades. Changing one variable also keeps the comparison interpretable.
- *What would you do with more time?* → collect more `severe`/`very_severe` examples (the
  binding constraint), and try a true ordinal-regression head (CORN/CORAL) instead of
  softmax + MSE.
