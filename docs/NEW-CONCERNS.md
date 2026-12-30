# New concerns: skin tone and four beta checks

Added 2026-12-19 on branch `feat/new-concerns`. Code: `serve/concerns.py`. Checks:
`eval/validate_concerns_synthetic.py` (results in `reports/new_concerns_synthetic.json`),
`eval/probe_new_concerns.py` (against human grades, run on a PC with Kaggle access).

A trained model that can stand in for three of these checks and for the acne model is built and switched off:
see [AI graders as teachers](#ai-graders-as-teachers-the-skin-reader-2026-12-30).

## What was added and how far to trust it

| Concern | Shipped as | What it measures | Checked so far | Not yet known |
|---|---|---|---|---|
| Skin tone | descriptor | ITA angle of cheek + chin skin, with a band (very light ... dark) | Colour maths matches textbook CIELAB. Synthetic faces: ITA within 1.5 deg of the truth. | Agreement with measured skin colour. **Phone exposure moves it a lot:** 0.7x exposure shifted ITA by 10-23 deg, warm/cool light by 3-11 deg, often enough to change the band. |
| Under-eye darkness (dark circles) | **beta** | How many L* units the skin under the eyes is darker than the cheek just below | Recovers an injected darkening with slope 0.98, R^2 ~1.0, on synthetic faces and on the one real test photo; within 0.3 L* under exposure / white-balance changes. Abstains on uneven light and turned heads; flags itself when the under-eye reads much lighter than the cheek (light from above, concealer). | Agrees weakly with human grades: rho 0.26, with a value on only 69 of 200 photos (killa92, 2026-12-30). ROADMAP 2.1 found an absolute version explained ~6% of one annotator's grades. Shadow and pigment look the same to it. |
| Spots (dark spots) | **beta** | Compact 1.5-12 mm patches darker than surrounding skin; red ones excluded | Synthetic: 87-93% of injected spots found at 6 L* contrast, 93-100% at 10+, 0 false detections. Real test photo: 40% at 6 L*, 67% at 10, 100% at 16, 0-2 false detections. Spots under 1.5 mm are ignored (pores, grain). | Rho 0.49 with human grades, but only 20 of 200 photos got a value (killa92, 2026-12-30). Moles and freckles count as spots. |
| Redness | **beta** | Share of skin more than 4.6 a* above the face's own average | Synthetic: a*+10 patch covering 17.5% of skin reads 17.8%, same under warm light. Real photo: 23% vs a true 26%. | Agrees weakly with human grades: rho 0.29 on 141 of 200 photos (killa92, 2026-12-30). Under-reports on darker skin. Evenly red skin reads as even. |
| Pores | **beta** | Small dark pits per cm^2 on nose + cheeks; needs 260+ px between the eyes | Count rises linearly with injected density (slope ~0.75, R^2 > 0.99). Reads 4-8 /cm^2 on pore-free synthetic skin. Abstains on smaller photos. | Agreement with human grades: no value on any of the 200 killa92 photos, which are too small for it. Focus, beauty filters, makeup and resolution change it. |
| Puffiness / eye bags | **not built** | - | - | Needs 3-D shape; one photo cannot separate a bulge from a shadow. Needs the collected, graded photos below. |
| Moisture, radiance | **not built** | - | - | No evidence a photo measures them. |

"Beta" means: shown with a beta label, no severity grade, `validated: false` in the API, layers
on the face map start hidden, and the advice is to compare your own scans under the same light,
not to compare people. Recommendations (`serve/recommend.py`) never use beta checks.

The synthetic checks prove the code measures what it says. Only one real face was available in
the build environment (the public-domain scikit-image "astronaut" photo), so real-photo numbers
are a sample of one.

## Why relative measurements

ROADMAP section 2 measured absolute colour indices against 200 human grades and found them
useless, mostly because white balance, exposure and camera differ between photos. Every beta
check here compares one part of your face with another part of the same face in the same photo,
which cancels most of that. Whether that is enough is exactly what the probe below decides.

## Promoting or removing a beta check

On a PC with Kaggle:

```
kaggle datasets download -d killa92/facial-skin-analysis-and-type-classification -p data/killa92 --unzip
pip install openpyxl
python -m eval.probe_new_concerns grades --images data/killa92 --labels data/killa92/<the .xlsx>
kaggle datasets download -d adityakammati/skintone-dataset -p data/skintone --unzip
python -m eval.probe_new_concerns tone --images data/skintone/train
```

The criteria are written in `eval/probe_new_concerns.py` and were fixed before any real result:
promote at Spearman rho >= 0.35 with CI lower bound > 0.15, beating every camera confound, on
at least half the photos; remove below rho 0.15. killa92 photos are 640x640, so pores will
abstain there. Change `STATUS` in `serve/concerns.py` only after a pass.

Result, 2026-12-30 (`reports/new_concerns_probe.json`): no check passed, so all four stay beta.

## A learned replacement: encoder test, 2026-12-30

Question: would a general image model that somebody else trained read these concerns better than our
rules? Five of them were kept frozen, and a small linear model on top learned the human grades. Scores
are Spearman rho on photos it had not seen, for 145 killa92 photos in 133 groups; copies of a photo
stayed on one side of every split. The bar was set in advance: rho >= 0.35 with the lower 95% limit
above 0.15.

| Concern | Our rule | NVIDIA C-RADIOv3-B | DINOv3-B | SigLIP 2-B | DINOv2-S |
|---|---|---|---|---|---|
| Redness | 0.29 | **0.74** (0.65-0.80) | 0.59 | 0.59 | 0.49 |
| Dark circles | 0.26 | **0.54** (0.41-0.65) | 0.39 | 0.34 | 0.31 |
| Dark spots | 0.49 on 20 photos | **0.62** (0.49-0.72) | 0.59 | 0.55 | 0.59 |
| Pores | no value | **0.62** (0.50-0.72) | 0.59 | 0.52 | 0.48 |
| Uneven texture | - | 0.59 (0.44-0.72) | 0.63 | 0.57 | 0.62 |
| Dehydration | - | 0.19, fails | 0.14 | 0.24 | 0.16 |

- **Same photos, rule against NVIDIA:** redness 0.31 against 0.74 (gain 0.43, 95% CI 0.22-0.64, 141
  photos); dark circles 0.27 against 0.53 (gain 0.26, CI 0.01-0.51, the 69 photos the rule could
  measure); dark spots no difference on the 20 it could measure.
- **It reads the concern, not only "bad skin":** with the other grades held constant, redness keeps
  0.67, dark spots 0.48, dark circles 0.47 and pores 0.37. Eye bags (0.26), forehead lines (0.16) and
  dehydration (0.11) mostly follow the other grades, so do not build those from this.
- **Acne too:** the same model reads acne at 0.58 (0.46-0.68). The live acne model gets 0.03 on these
  photos, because it misses mild acne ([01-acne-severity](01-acne-severity.md)).
- **Photos needed:** redness reaches 0.53 with 40 graded photos, 0.64 with 80 and 0.69 with 100. Dark
  circles reach 0.28, 0.42 and 0.49, and were still rising at 115 (0.52).
- **Cost:** 1.2 s per image on Kaggle's CPU, and about the size of the skin-type model that is now
  switched off. It loads with `trust_remote_code=True`, so pin the revision, and needs
  `open_clip_torch`. Its [licence](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf)
  allows commercial use and asks for a notice when the weights are passed on.

**Limits.** One unnamed grader, one dataset, 640x640 photos, and not phone selfies. The best of five
models looks a little better than it is. A model trained on killa92 must not ship
([TRAINING-RUNBOOK](TRAINING-RUNBOOK.md)), so the next step is 100-150 of our own photos, collected with
consent and graded as in [DATA-COLLECTION](DATA-COLLECTION.md), and this same test on them. The
collection kit grades dark circles, puffiness, dark spots, redness, pores and acne.

## AI graders as teachers: the skin reader, 2026-12-30

The encoder test above learned from the 200 killa92 photos that a person graded, and nobody has graded
photos of our own yet. Question: can AI graders give the grades, so that a model can learn from many more
photos?

**Answer: yes for breakouts, redness, pores and dark circles; not proven for dark spots.** The result is
one model for all of them, the skin reader (`serve/skin_reader.py`). It is switched off, and by our own rules
its file is a prototype; the last part of this section says why and what would change that.

**How it was done**
- AI graders (Claude, looking at numbered sheets without names) graded 2,129 faces from 0 to 5 with one
  written scale: 1,498 killa92 photos without a human grade, 216 ACNE04 faces with strong acne, and 415
  people from three Roboflow sets.
- NVIDIA's encoder from the table above learned from these grades: its last eight blocks, and a small head
  with one question per concern. One look at the face crop gives every grade.
- The pass mark was written down before any result: rho at least 0.35 with the lower 95% limit above 0.15,
  and better than what the app does today on the same photos, with the whole 95% range of the gain above 0.
- Dark circles and dark spots have a rule value on few photos, so their gain is averaged over both exams.
  That was decided after an earlier design had not passed for them on exam 1 alone, and before this model
  was tested.
- Designs were compared on teaching photos and on exam 2. The chosen file then took exam 1 once.

The scale the graders used, with half steps allowed. The words a person sees come from it: every limit in
`serve/skin_reader.py` lies between two half steps.

| Grade | Breakouts | Redness | Pores | Dark circles |
|---|---|---|---|---|
| 0 | none | none | not visible | same colour as the cheek |
| 1 | one or two small ones you have to look for | a slight pink tint in one small area | just visible on the nose | slightly darker |
| 2 | a few, about 3-6, or a patch of tiny bumps | clear redness on the nose or the centre of the cheeks | nose and inner cheeks | clearly darker |
| 3 | clearly visible, about 7-15, or clusters | most of both cheeks or the nose | clearly visible on nose and cheeks | an obvious dark band |
| 4 | many, over large parts of the face | strong and wide | large, across the cheeks | very dark |
| 5 | most of the face, or several large deep ones | very strong over most of the face | very large, rough surface | very dark and wide |

**Exam 1: a person's grades.** 196 killa92 photos of 169 people, read by the server's own code. It found no
face in 3 of them.

| Concern | App today | Skin reader | Gain on the same photos | Passed |
|---|---|---|---|---|
| Breakouts | 0.15 | **0.67** (0.58-0.76) | 0.52 (0.36-0.68) | yes |
| Redness | 0.26 (189 photos) | **0.76** (0.69-0.81) | 0.52 (0.36-0.67) | yes |
| Pores | no value | **0.65** (0.54-0.74) | - | yes |
| Dark circles | 0.33 (85 photos) | **0.53** (0.43-0.62) | 0.20 (-0.02-0.41) here, 0.42 (0.27-0.59) averaged over both exams | yes, with both exams |
| Dark spots | 0.27 (41 photos) | 0.58 (0.46-0.68) | averaged 0.23 (0.03-0.43), but 0.12 (-0.10-0.33) with a stricter face finder | no, the rule stays |

What that means for people, at the limits the app uses:

| Breakouts in exam 1 | Acne model today | Skin reader |
|---|---|---|
| Without breakouts, but told "mild" or more | 7 of 101 | 3 of 101 |
| Grade 2 or more, and told "mild" or more | 16 of 57 | 32 of 57 |
| Grade 4 or 5, and sent to a doctor | 2 of 10 | 8 of 10 |

Neither sent anybody below grade 3 to a doctor.

**Exam 2: other people, other cameras.** 141 people from the Roboflow sets, none of them used for teaching.
27 were photographed with a phone or tablet in a salon; the others are press, portrait and stock photos.
No person has graded them, so the reference is the mean of two AI graders. This shows whether the reader
sees in new faces what its teachers see, not whether the teachers are right.

| Concern | App today | Skin reader | Medium brown skin or darker (39 people) | The 27 phone photos | The two graders with each other |
|---|---|---|---|---|---|
| Breakouts | -0.17 | 0.69 | 0.63 | 0.68 (app today 0.17) | 0.72 |
| Redness | 0.35 | 0.91 | 0.87 | 0.81 (0.43) | 0.85 |
| Pores | no value | 0.86 | 0.85 | 0.55 | 0.78 |
| Dark circles | 0.27 (63 people) | 0.89 | 0.82 | 0.73 (0.40 on 16) | 0.79 |

121 of these people have no breakouts or next to none (grade 0.5 or less). The acne model we run today gives
59 of them a score of 25 or more, where the routine starts to advise acne treatment; the skin reader does so
for 1. The highest of those scores were on older faces with wrinkles, on freckles and on red skin.

**Check 3: dermatologists' grades.** ACNE04 is graded by dermatologists. 56 of its faces, and faces that look
like them, were kept out of teaching. On those 56 the reader agrees with the dermatologists' grade at **0.82**
(0.68-0.90) and with their count of pimples at 0.78. The acne model we run today learned from this set, so it
cannot be compared there. The reader is quicker to name a doctor than their word "severe" would be:

| Dermatologists' grade | Mild | Moderate | Severe | Very severe |
|---|---|---|---|---|
| Sent to a doctor by the skin reader | 1 of 5 | 9 of 12 | 25 of 25 | 14 of 14 |

**How steady it is**
- The same photo with strong JPEG, darker, brighter, warmer, cooler, at half size or mirrored: the middle
  change is 0-3 points, and 9 of 10 stay within 9 (12 photos).
- Two photos of one person (42 pairs, 19 people): 9 of 10 pairs are within 10 points for breakouts and 9
  for dark circles, but only within 32 for redness and 31 for pores. So do not show trends for redness and
  pores. The change limit of 8 points for breakouts stays (`serve/progress.py`).

**What is not proven**
- Exam 1 was used in several rounds while the design was found, so its numbers are probably a little too
  good. The 51 photos that joined it last, taken alone, say the same for breakouts: gain 0.12-0.59.
- One person gave its grades. 13 photos are in it twice, and 5 of those got a 0 for acne one time and a 2 the
  other.
- That person graded pores and dark circles 0.7-0.8 of a step higher than the reader does on average. The
  order of people agrees, the level does not, and the set does not say what its steps mean.
- Only 11 of the 169 people have medium brown skin and none is darker. Exam 2 has 39, with AI grades only.
- No photo was taken with this app, and only 65 of the 196 would pass our own photo check.

**What stops it from going to users**
- *The grades.* A model taught by AI grades is always `ship_ready: false`
  ([TRAINING-RUNBOOK](TRAINING-RUNBOOK.md)).
- *The photos.* killa92 does not say whether the people pictured agreed, and the Roboflow sets hold press and
  stock photos, some with a watermark, whatever licence their uploader chose. By the two bars in
  `train/external_sources.json` neither may teach a model that ships.
- *What would change that:* our own photos, taken with consent, to teach it again and for a new exam. People
  would have to grade only the exam, 100-150 photos ([DATA-COLLECTION](DATA-COLLECTION.md)). AI graders can
  grade the teaching photos with the same scale; in the first round about 500 were enough to pass for
  breakouts, redness and pores. If it passes that exam, the rule about AI grades is the owner's to change.

**Switching it on for a test.** Set `SKIN_READER=1` and keep `checkpoints/skin_reader_v1.pt` in place. It adds
about 0.9 GB of memory and 1.2 s per photo on 3 CPU threads. Every result it makes carries a `reader` name
([API](API.md)), and the server never compares old and new scores. The redness, pores and under-eye layers of
the face map still come from the colour rules, so a layer can show little where the word says "strong".

**Before users get it:** the phone app has to follow `reader` too. Versions from before 2026-12-30 do not; they
would draw one line through old and new scores and call the change "better" or "worse". Publish the newer app
first, then turn the switch on.

**Licence.** The weights file contains NVIDIA's encoder, changed by us: "Licensed by NVIDIA Corporation under
the NVIDIA Open Model License"
([text](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf)).
Commercial use is allowed, and the notice has to stay with the file.

## Training real models

`docs/TRAINING-PLAN.md` is the plan for replacing the beta checks with trained, per-skin-tone
validated models for a global audience; `docs/DATA-COLLECTION.md` is the collection how-to;
`eval/per_tone_report.py` is the per-tone gate a trained model must pass.

## API

`/analyze` (v1, and `/v2/scans/{id}?format=raw`) gains `skin_tone`, `beta` and `not_measured`.
The v2 envelope gains a `skin_tone` metric (type `scalar`, unit `degrees ITA`), one `beta` metric
per check that ran, and `abstained` (check -> reason). `GET /v2/metrics` lists them under
`rule_based`. Face-map layers `under_eye`, `dark_spots`, `redness`, `pores` carry `beta: true`.
Set `BETA_CONCERNS=0` to turn all of this off. Cost on CPU: about 0.15 s for a 1-2 MP photo, 0.5 s at 9 MP.
