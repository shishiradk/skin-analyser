# New concerns: skin tone and four beta checks

Added 2026-12-19 on branch `feat/new-concerns`. Code: `serve/concerns.py`. Checks:
`eval/validate_concerns_synthetic.py` (results in `reports/new_concerns_synthetic.json`),
`eval/probe_new_concerns.py` (against human grades, run on a PC with Kaggle access).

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
collection kit grades dark circles, puffiness, dark spots, redness and pores; add acne first.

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
