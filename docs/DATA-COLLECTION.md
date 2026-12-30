# Collecting and grading face photos, worldwide

The plan for turning these photos into models is `docs/TRAINING-PLAN.md`. This file is the
how-to for the collection kit in `collect/`.

## Saransh (Nepali ma)

- Lakshya global ho: har skin tone (Monk 1-10), umer, linga ra region bata photo. South Asia
  pani euta region ho, ekmatra haina.
- `collect/` app aafno server ma chalaune (public Space ma haina). Manchhe le consent dinchha,
  3 selfie pathaunchha, delete garne code paunchha. Naam, phone, email lindaina.
- Har photo lai 3 jana grader (pharak region ka) le 6 kura ma 0-4 grade dinchhan: dark circle,
  puffiness, dark spot, redness, pores, acne. Skin specialist le reference photo banaunchhan ra
  bimati bhaeko photo milaunchhan.
- Train garnu aghi `eval/rater_agreement.py`: alpha 0.667 bhanda kam, wa kunai skin-tone group
  ma kam, bhaye train nagarne.
- Kanun desh anusar pharak chha (EU ko GDPR, Illinois ko BIPA, India ko DPDP, Brazil ko LGPD,
  Nepal ko Privacy Act 2075). Jun desh bata manchhe line ho, tyahan ko wakil sanga sodhnus.

## 1. Before you start

1. **Fill in `collect/consent_en.md`.** Every `[SQUARE BRACKET]` must be replaced: who
   collects, contact, data-protection contact, where photos are stored, who grades them and in
   which countries, the deletion date, and the authority people can complain to.
2. **One consent file per language**, as `collect/consent_<code>.md` (for example
   `consent_es.md`, `consent_hi.md`, `consent_ne.md`, `consent_pt-BR.md`). The page offers every
   file it finds and opens `/?lang=<code>`. Use professional translation and a native-speaker
   check: a person can only consent to what they understood.
3. **Legal review in every country you recruit from.** This kit is not legal advice. The
   laws differ, and face photos are treated as sensitive in many of them:
   - **EU / UK (GDPR, UK GDPR):** treat the photos as special-category data, rely on explicit
     consent (Art. 9(2)(a)), do a Data Protection Impact Assessment (Art. 35) before you
     start, and use an approved transfer mechanism if photos leave the EU/UK.
   - **United States:** Illinois' BIPA requires a written release and a published retention
     schedule for face geometry, and allows private lawsuits; Texas and Washington have their
     own biometric laws; California (CCPA/CPRA) treats this as sensitive personal information.
     Until counsel signs off, do not recruit in Illinois.
   - **India (DPDP Act 2023), Brazil (LGPD), Nepal (Privacy Act 2075):** consent notice in a
     language the person understands, purpose limited to what the form says.
   - **China (PIPL):** separate consent for sensitive data and strict limits on sending it
     abroad. Leave China out unless counsel has a plan.
4. **Ethics review.** If you work with a university, clinic or hospital, their ethics board
   (IRB / research ethics committee) should approve the protocol.
5. **Adults only.** 18 or older, and old enough to consent alone where they live (19, 20 or 21
   in a few places). The form asks the participant to confirm it. Do not recruit at schools.
6. **Storage.** Encrypted disk, access for the named team only, `collect_data/` out of git
   (it is in `.gitignore`), cloud-sync folders and chat apps.
7. **Payment.** Paying participants is normal and fair. Pay the same for the same time in every
   region, and never make payment depend on what their skin looks like.

## 2. Run it

```
pip install -r requirements.txt
export COLLECT_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export COLLECT_TARGET_PER_MONK_GROUP=500
uvicorn collect.app:app --host 0.0.0.0 --port 8090
```

For participants in other countries, put it behind HTTPS on a private server you control
(the camera only opens on `https://` or `localhost`). Never on the public Hugging Face Space.

The kit refuses photos with no face, two faces, blur, bad exposure, a turned head, or eyes
closer than 200 px, and says what to fix. It re-encodes every photo (no location or device
data), stores no name, phone or email, keeps the deletion code only as a hash, and deletes a
person's photos and grades when they enter their code.

## 3. Capture protocol (shown on the photo page)

Daylight from a window in front, no lamp behind, no direct sun. No makeup, no glasses, hair off
the forehead. Look straight at the camera, relaxed, not smiling. Phone at eye level, face
filling most of the screen, beauty mode off. Three photos, re-framed each time.

**Colour card (strongly recommended).** Where you can, give participants a printed grey card or
small colour chart to hold beside the cheek. It lets you correct white balance afterwards,
which matters most for redness and skin tone, and it lets you measure how much phones differ.
The form records whether a card was used.

## 4. Who to recruit: quotas

The aim is that every result is checked separately for every skin-tone group, so recruit to
quotas, not to whoever turns up.

| Dimension | Target |
|---|---|
| Skin tone (self-reported Monk 1-10, grouped 1-3 / 4-5 / 6-7 / 8-10) | **500 people per group** (2,000 people, about 6,000 photos). Pilot: 50 per group. |
| Sex | Within each tone group, at least 40% female and 40% male |
| Age | Within each tone group, at least 15% in each band: 18-29, 30-44, 45-59, 60+ |
| Region | At least 6 of the 10 regions on the form, none above 35% of the total. South Asia is one region. |
| The concerns themselves | Recruit on purpose so that grades 3-4 exist for each concern in each tone group, or the model never learns the severe end there. |

`GET /api/stats?token=...` shows counts by region, sex, age, Monk and sun reaction, and how many
people each Monk group still needs. Monk is self-reported, and how people judge tone differs by
region (Schumann et al., NeurIPS 2023, MST-E), so also have graders record Monk on a sample and
compare.

**Split by person, not by photo.** Before any training, set aside 150 people per Monk group
(all three photos each) as the test set. Never look at their grades while building the model.

## 5. Grading

- **Reference photos first.** A dermatologist (ideally one experienced with skin of colour)
  picks, from consented photos, one example of every grade (0-4) of every attribute in every
  Monk group: 6 x 5 x 4 = 120 reference photos. Graders keep them open while grading. A grade
  must mean the same on Monk 2 and Monk 9 skin.
- **Three trained graders per photo**, from at least two different regions, each alone at
  `/label`. Each grades six attributes 0-4: dark circles and puffiness on the eye strip;
  dark spots, redness, pores and acne on the face view. The acne words follow the five steps of
  the Investigator's Global Assessment (clear, almost clear, mild, moderate, severe).
- **The dermatologist adjudicates** photos where graders differ by 2 or more.
- **Practice round:** 50 photos across all tone groups, compare, discuss, delete the practice
  grades, then grade properly. Repeat 5% of photos a week later to measure each grader's
  consistency with themselves.
- "Cannot grade" is the right answer for makeup, glasses, hair over the area or heavy shadow.

## 6. Check agreement BEFORE training

```
curl "https://<your-server>/api/export?token=$COLLECT_ADMIN_TOKEN" > labels.csv
python -m eval.rater_agreement labels.csv --mean labels_mean.csv
```

Fixed in advance: **Krippendorff's alpha >= 0.667 overall and in every Monk group with 30+
double-graded photos** (0.8 is reliable). If one tone group falls short, fix the grading for
that group (more reference photos, retraining) before training anything. Puffiness and pores
will likely agree least; ship only what passes.

## 7. Then

Follow `docs/TRAINING-PLAN.md`. Honour deletion requests: a deleted person's photos and grades
leave the next training run.
