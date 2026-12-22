# Training plan: dark circles, puffiness, spots, redness, pores, for a global audience

Written 2026-12-19. Costs and times are estimates with their assumptions stated; replace the
example rates with real quotes. The commands and first steps are in `docs/TRAINING-RUNBOOK.md`
(training code: `train/`).

## Saransh (Nepali ma)

- Yi 5 concern ko lagi sabai skin tone ma grade gareko, commercial use garna milne public face
  dataset chhaina. Public dataset haru test ra skin-tone check ko lagi matra kaam lagchhan.
- Tesaile mukhya bato: aafnai consented photo. 2,000 jana (Monk group 1-3, 4-5, 6-7, 8-10 ma
  500/500), 3 photo pratyek, kamti ma 6 region bata. Suru ma 200 jana ko pilot.
- 3 trained grader + 1 dermatologist. Har tone group ma grade ko arth eutai hos bhanna reference
  photo.
- Model: hamro DINOv2 backbone lai fine-tune garne, concern anusar crop (aankha, anuhar, pore
  patch). Har tone group ma chhuttai test; kunai group ma kamjor bhaye kasailai ship nagarne.
- Samaya: lagbhag 5-9 mahina. Kharcha: example rate ma lagbhag USD 18-20 hajar + legal review.

## 1. What public data exists, and what it is good for

Checked 2026-12-19. None of these is a commercially usable set of face photos graded for these
five concerns across all skin tones. That is why the plan rests on your own collection.

| Dataset | What it is | Licence / terms | Use it for |
|---|---|---|---|
| killa92 facial skin analysis (Kaggle) | 4,093 face images; only 200 have 0-5 grades (dark circles, redness, pores, spots), one unnamed annotator, stretched to 640x640 | Apache 2.0 | A first external check of the beta measurements (`eval/probe_new_concerns.py`). Too small and too weak to train on (ROADMAP section 2). |
| SCIN (Google / Stanford) | 10,000+ photos from 5,000+ volunteers, dermatologist condition labels, estimated and self-reported Fitzpatrick, estimated Monk | SCIN Data Use License: reuse with attribution, no re-identification; it does not say whether training models is covered | Skin-tone and redness sanity checks. Mostly body-site condition photos, not selfies; ask counsel before training on it. |
| MST-E (Google) | 1,515 images and 31 videos of 19 people across Monk 1-10, reference labels by Dr. Ellis Monk | CC BY; the paper says research, evaluation and annotator training, **not for training models** | Training your graders to label Monk, and testing the ITA skin-tone reading. |
| Casual Conversations v2 (Meta) | 26,467 videos of 5,567 paid participants in 7 countries (Brazil, India, Indonesia, Mexico, Philippines, US, Vietnam), Fitzpatrick and Monk labels | Limited: evaluation allowed, training only on some categories | Checking that face detection, quality gate and skin tone work across tones and countries. Not for training these concerns. |
| DDI (Stanford) | 656 clinical lesion photos, balanced across Fitzpatrick I-II / III-IV / V-VI | Stanford AIMI terms; check commercial use | Not faces; only an example of how to report results per tone. |
| Fitzpatrick17k, DermNet | Clinical lesion photos | Non-commercial / no-derivatives (ROADMAP 2.5) | Not usable. |
| trainingdatapro skin defects | 90 photos, under-eye bags and redness classes | CC BY-NC-ND (no derivatives) | Not usable for training. |
| Paid vendor sets (for example Nexdata's facial skin defects set, found inside a Kaggle re-upload in ROADMAP 2.1) | Labelled presence, not severity | Commercial licence, bought from the vendor | Possible top-up for one concern if a vendor shows consent records and per-tone counts. Ask for both before paying. |

## 2. What to collect

From `docs/DATA-COLLECTION.md`: **2,000 adults, 500 in each Monk group (1-3, 4-5, 6-7, 8-10)**,
3 photos each (about 6,000), at least 6 of 10 regions with none above 35%, both sexes, all adult
ages, and enough people with grades 3-4 in every tone group. Hold out 150 people per tone group
(600 people) as the test set before training.

Why 500 per group: a test set of 150 people per group pins a group's average error to roughly
+/-0.1 grade (assuming errors spread about 0.6 grade), small enough to see a 0.3-grade gap between
groups. The other 350 per group (1,400 people, ~4,200 photos) is the training set, about three
times the 1,457 images that got the acne model to its ceiling. The pilot's learning curve (below)
tells you whether that is enough or too much.

Extras that make the data far more useful:
- a grey card or colour chart in the photo where possible (white balance for redness and tone);
- for puffiness, an optional second photo turned about 30 degrees, if the pilot shows the
  frontal photo alone is not enough (a bag shows in profile);
- point annotations for spots on 1,000 faces and pore counts in fixed 1 cm patches on 500
  high-resolution photos, so the face map can show where, not only how much.

## 3. Who grades, and how

- **1 dermatologist** (ideally experienced with skin of colour) builds the 100 reference photos
  (every grade x every attribute x every tone group), trains graders, and settles disagreements.
- **3 trained graders per photo**, from at least two regions: annotators from different regions
  judge skin tone differently (MST-E paper), and the same will be true of redness and spots.
- Practice round of 50 photos, then grading; 5% re-graded a week later for self-consistency.
- Gate before training: `eval/rater_agreement.py`, alpha >= 0.667 overall and in every tone group.
  An attribute that fails is fixed or dropped, not trained.

## 4. Model approach

1. **Pilot first (cheap).** On the 200-person pilot, extract frozen DINOv2 ViT-B/14 features of
   the aligned crops and fit small linear/ordinal heads. Compare with (a) a constant guess and
   (b) the current beta measurement. If neither the agreement gate nor this beats the baselines,
   stop and redesign before collecting 2,000 people.
2. **Crops per concern**, all from the same landmark alignment as `serve/concerns.py`:
   eye strip (dark circles, puffiness), whole face at 518 px (spots, redness), high-resolution
   nose/cheek patches (pores).
3. **One backbone, fine-tuned jointly**, with one ordinal head per attribute (0-4). ROADMAP 3.0
   measured that freezing the backbone cost skin type 11 points, so fine-tune; sharing one
   backbone keeps the Space within memory. Output the expected grade plus calibrated
   probabilities (`eval/calibrate.py`).
4. **Maps:** a small heat-map head trained on the spot points; a count head for pore patches.
   Redness keeps the rule-based map for display, with the model giving the grade.
5. **Augmentation:** flips, small crops and brightness only. No hue or saturation jitter: it
   would teach the model to ignore exactly the colour that redness and spots are made of. Use
   the colour-card photos to measure how much phones shift colour, and augment only within that.
6. **Balance:** sample every batch evenly across the four tone groups. Do not give skin tone to
   the model as an input.
7. **Compute:** Kaggle's free T4 GPUs, as for the existing notebooks; a few GPU-hours per run.

## 5. When a model may ship

All fixed before training, and checked on the 600 held-out people only:
- beats a constant guess by 20% or more and beats the rule-based beta check;
- `eval/per_tone_report.py` PASS: every tone group's error within 0.30 grade of the overall
  error, and no group clearly worse than another;
- the same person's three photos agree (spread under 0.5 grade);
- otherwise it does not ship, for anyone, until the weak group is fixed. If a group cannot be
  fixed, the app says the check is not available for that skin tone rather than guessing.

## 6. Time and cost (estimates)

| Phase | Time | Main work |
|---|---|---|
| 0. Set-up | 2-4 weeks | Legal review per country, ethics review, consent translations, recruit graders and a dermatologist, print colour cards, run `eval/probe_new_concerns.py` on killa92 |
| 1. Pilot | 4-6 weeks | 200 people (50 per tone group), grade, agreement gate, frozen-feature check |
| 2. Collection | 3-6 months | 2,000 people across 6+ regions, grading as photos arrive |
| 3. Training and checks | 2-4 weeks | Fine-tune, per-tone report, repeatability, calibration, ship as beta then validated |

Effort: about 6,000 photos x 3 graders x ~1 minute for five grades = **~300 grader-hours**;
dermatologist ~40 hours (reference set, training, adjudicating ~15% of photos); spot points
~35 hours and pore counts ~10 hours.

Cost = participants x payment + grader hours x rate + dermatologist hours x rate + legal review.
With **example rates** of USD 5 per participant, USD 12/hour for graders and USD 120/hour for a
dermatologist: 2,000 x 5 + 345 x 12 + 40 x 120 = about **USD 19,000**, plus legal review, which
varies too much by country to estimate. Compute is free on Kaggle.
