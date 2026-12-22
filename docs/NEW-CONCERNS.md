# New concerns: skin tone and four beta checks

Added 2026-12-19 on branch `feat/new-concerns`. Code: `serve/concerns.py`. Checks:
`eval/validate_concerns_synthetic.py` (results in `reports/new_concerns_synthetic.json`),
`eval/probe_new_concerns.py` (against human grades, run on a PC with Kaggle access).

## What was added and how far to trust it

| Concern | Shipped as | What it measures | Checked so far | Not yet known |
|---|---|---|---|---|
| Skin tone | descriptor | ITA angle of cheek + chin skin, with a band (very light ... dark) | Colour maths matches textbook CIELAB. Synthetic faces: ITA within 1.5 deg of the truth. | Agreement with measured skin colour. **Phone exposure moves it a lot:** 0.7x exposure shifted ITA by 10-23 deg, warm/cool light by 3-11 deg, often enough to change the band. |
| Under-eye darkness (dark circles) | **beta** | How many L* units the skin under the eyes is darker than the cheek just below | Recovers an injected darkening with slope 0.98, R^2 ~1.0, on synthetic faces and on the one real test photo; within 0.3 L* under exposure / white-balance changes. Abstains on uneven light and turned heads; flags itself when the under-eye reads much lighter than the cheek (light from above, concealer). | Agreement with human dark-circle grades. ROADMAP 2.1 found an absolute version explained ~6% of one annotator's grades. Shadow and pigment look the same to it. |
| Spots (dark spots) | **beta** | Compact 1.5-12 mm patches darker than surrounding skin; red ones excluded | Synthetic: 87-93% of injected spots found at 6 L* contrast, 93-100% at 10+, 0 false detections. Real test photo: 40% at 6 L*, 67% at 10, 100% at 16, 0-2 false detections. Spots under 1.5 mm are ignored (pores, grain). | Agreement with human grades. Moles and freckles count as spots. |
| Redness | **beta** | Share of skin more than 4.6 a* above the face's own average | Synthetic: a*+10 patch covering 17.5% of skin reads 17.8%, same under warm light. Real photo: 23% vs a true 26%. | Agreement with human grades. Under-reports on darker skin. Evenly red skin reads as even. |
| Pores | **beta** | Small dark pits per cm^2 on nose + cheeks; needs 260+ px between the eyes | Count rises linearly with injected density (slope ~0.75, R^2 > 0.99). Reads 4-8 /cm^2 on pore-free synthetic skin. Abstains on smaller photos. | Agreement with human grades. Focus, beauty filters, makeup and resolution change it. |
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
