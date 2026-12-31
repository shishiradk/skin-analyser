# Training runbook: dark circles first

Written 2026-12-22. The plan and its reasons are in `docs/TRAINING-PLAN.md`; this is the
order of work and the commands.

## What exists now

| Piece | Where | Status |
|---|---|---|
| Consented collection + grading app, five 0-4 grades | `collect/`, `docs/DATA-COLLECTION.md` | Built and tested. Consent text has placeholders to fill. |
| Grader agreement gate, per skin-tone group | `eval/rater_agreement.py` | Built and tested |
| Training + evaluation pipeline | `train/` | Built; tested end to end on synthetic faces with a tiny CNN. **The real DINOv2 download could not be run from the build environment**, so the first real run is on Kaggle. |
| Per-skin-tone gate for a trained model | `eval/per_tone_report.py` (called by `train/`) | Built and tested |
| Rule-based beta measure, used as the baseline to beat | `serve/concerns.py` | Live in the app as "beta" |

`train/train_concern.py` does, in order: loads graded photos, cuts the same aligned eye strip the
app and the grading page use, splits by person (stratified by Monk group, fixed by a hash, so
it does not depend on file order), trains a DINOv2 ViT-B/14 backbone with an ordinal 0-4 head
using batches balanced across skin-tone groups, picks the best epoch on validation people, and
then looks once at the held-out people. It writes `report.json` with: error and rank
correlation, a constant-guess baseline, the rule-based baseline (dark circles), per-tone
results, how much one person's three photos disagree, and `ship_ready` with the reasons when
it is not.

## Step 1: shake out the pipeline on public data (this week, free)

The only licensed public face photos with dark-circle grades are the 200 graded images in
`killa92/facial-skin-analysis-and-type-classification` (Apache 2.0, one unnamed annotator,
0-5 scale, stretched to 640x640; ROADMAP 2.1 explains why these labels are weak). A 2024
periorbital segmentation set (Chicago Face Database + CelebAMask-HQ crops) labels eyelids, iris
and brows but not dark circles. So killa92 can test the pipeline, and a model trained on it must
not ship.

On Kaggle: new notebook, GPU T4, Internet on, add the killa92 dataset, then

```
!git clone https://github.com/shishiradk/skin-analyser
%cd skin-analyser
!pip install -q openpyxl

# the 200 grades are split over two sheets (150 + 50): join them
import pandas as pd, pathlib
base = next(pathlib.Path("/kaggle/input").rglob("skin_type_classification_dataset"))
pd.concat([pd.read_excel(p) for p in sorted(base.glob("*.xlsx"))]).to_csv("killa92.csv", index=False)

!python -m train.train_concern --attr dark_circles --source killa92 --grade-max 5 \
    --labels killa92.csv --images {base} --mode probe --epochs 40
```

(The repo is private, so the notebook needs a GitHub token as a Kaggle secret to clone it, or
upload the repo as a private Kaggle dataset.) Expect `ship_ready: false`; the point is that it
runs, and the numbers become the floor the real data must beat. Optional: add
`--init-from <path to acne_severity_dinov2_final.pt>` to start from the app's face-tuned
backbone, and keep whichever does better on validation.

## Step 2: what you need to do before the 200-person pilot

These are yours; the code cannot do them.

1. **Decide where the pilot runs.** Two or three countries you can reach that together cover all
   four Monk groups (for example one South Asian, one African or Caribbean, one European or
   East Asian community). 50 people per tone group.
2. **Fill in `collect/consent_en.md`** (organisation, contact, data-protection contact, storage
   place, grader countries, deletion date, authority) and have it translated for each pilot
   country (`consent_<lang>.md`).
3. **Legal review** in each pilot country, and an ethics review if a university or clinic is
   involved. Ask the lawyer specifically about face photos as sensitive or biometric data and
   about sending photos to graders abroad.
4. **Recruit the graders:** one dermatologist (ideally experienced with skin of colour) for
   reference photos and tie-breaks, and three trained graders from at least two regions.
5. **Set up the server:** a private machine with HTTPS and an encrypted disk, running
   `uvicorn collect.app:app`, with `COLLECT_ADMIN_TOKEN` set.
6. **Budget for the pilot**, using your own local rates: 200 participants x payment, about
   200 x 3 photos x 3 graders x 1 minute = 30 grader-hours, and about 8 dermatologist hours.
   Grey cards for participants if you can.

## Step 3: pilot gates (after 200 people are graded)

```
python -m eval.rater_agreement labels.csv --mean labels_mean.csv
python -m train.train_concern --attr dark_circles --source collect \
    --labels labels_mean.csv --images collect_data/images --photos collect_data/photos.jsonl --mode probe
```

Go on to the 2,000-person collection only if all three hold:
- grader agreement passes (alpha >= 0.667 overall and per tone group);
- the probe model beats both the constant guess and the rule-based measure on validation;
- the probe's error falls as you train on 50%, 75% and 100% of the pilot (a learning curve
  that is still falling says more data will help).

With 50 people per group, `per_tone_report` will say "not enough people": that verdict is
expected for the pilot and only clears at full size.

## Step 4: full collection and the real model

2,000 people, then `--mode finetune` on Kaggle. Ship only when `report.json` says
`ship_ready: true`, which needs the per-tone gate to pass. Then wire the checkpoint into the
app in place of the beta measure (a small change to `serve/analyzer.py`, not built yet on
purpose: there is no model worth serving until then).

## Outside photo sets and draft labels (added 2026-12-22)

`train/external_sources.json` lists every outside face set checked, with licence, consent and a
verdict. As of 2026-12-22 none of the downloadable sets meets both bars (licence allows
commercial training, and the people pictured agreed to it):
- free stock and public-domain photos cover copyright only, not the subject's consent or
  biometric law;
- FFHQ, the Chicago Face Database and MST-E do not allow commercial training;
- MTF has no consent from the people pictured;
- SCIN covers the eyes with black boxes;
- the London Set has signed consent, but only for research: prototype use only, if your lawyer
  agrees;
- paid vendors with signed model releases are the only ready-made route that can meet both.

Since 2026-12-30 there is one more source: faces that an image model with an open licence made up. Nobody is
pictured, so there is nobody to ask. The skin reader learned from 3,732 of them
([NEW-CONCERNS](NEW-CONCERNS.md#ai-graders-as-teachers-the-skin-reader-2026-12-30)). Three things to keep in mind:
- check the maker's terms, not only the licence of the download. Faces from FLUX.1 pro and dev are left out for
  that reason (`train/external_sources.json`);
- they are for teaching only. A model is tested on real photos, because it finds made-up faces easier;
- their grades come from AI graders too, so the rule at the end of this section still holds.

Tools for any set that is allowed:
```
python -m train.external_import --source <id> --images <folder> --out external_data [--prototype-only]
python -m train.draft_label sheets --data external_data           # contact sheets to draft-grade
python -m train.draft_label record --data external_data --grades grades.csv --labeller claude-draft-v1
python -m train.draft_label review-sample --data external_data --frac 0.1 --to collect_data
python -m train.draft_label compare --data external_data --labels labels.csv   # after the dermatologist
```
Draft grades live only in `external_data/draft_labels.csv` (label_kind=model_draft). A model
trained on them, or on prototype-only photos, is always reported `ship_ready: false`.
