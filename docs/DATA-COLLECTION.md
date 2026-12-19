# Collecting and grading under-eye photos (dark circles and puffiness)

## Saransh (Nepali ma)

- `collect/` ma euta sano app chha: manchhe le consent dinchha, 3 ota selfie pathaunchha, ra
  pachhi delete garna euta code paunchha. Naam, phone, email lindaina.
- Yo app aafno computer wa private server ma chalaune, public Space ma haina.
- 2 jana bhanda badi rater le har photo lai 0-4 grade dinchhan (dark circle ra puffiness
  chhuttai). Ek arka sanga kura nagari.
- Train garnu aghi `eval/rater_agreement.py` chalaune: alpha 0.667 bhanda kam aayo bhane grade
  bharosa layak chhaina, guide sudhari pheri grade garne.
- Lakshya: 350-400 manchhe x 3 photo = 1,000-1,200 photo, umer, linga ra skin tone milayera.
- Kanuni kura: Nepal ko Privacy Act 2075 (2018) le photo jasto personal data sametchha. Yo
  guide legal salah haina; consent form chalaunu aghi wakil wa ethics committee lai dekhaunus.

## 1. Before you start

1. **Fill in `collect/consent_en.md`**: who is collecting, a contact, where photos are stored,
   and the deletion date. The placeholders in square brackets must not reach a participant.
2. **Translate it** to Nepali as `collect/consent_ne.md` (the page shows it automatically) and
   have a native speaker check the translation says the same thing.
3. **Get it reviewed.** Nepal's Privacy Act 2075 (2018) covers collecting personal data such as
   face photos. This kit is not legal advice. If you work with a hospital, college or clinic,
   their ethics committee should see the protocol; for health research in Nepal that is usually
   the Nepal Health Research Council.
4. **Adults only.** The form asks participants to confirm they are 18 or older. Do not recruit
   at schools.
5. **Storage.** Run the kit on a machine you control, with an encrypted disk, and keep
   `collect_data/` out of git (it is in `.gitignore`), cloud sync folders and chat apps.

## 2. Run it

```
pip install -r requirements.txt
export COLLECT_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
uvicorn collect.app:app --host 0.0.0.0 --port 8090
```

Participants open `http://<your-computer>:8090/` on their phone (same Wi-Fi), or you hand them
a phone already on that page. Browsers only allow the camera on `https://` or `localhost`; over
plain Wi-Fi the page still works by choosing a photo from the phone's camera app.

What the kit does for you:
- refuses photos with no face, two faces, blur, bad exposure, a turned head, or eyes closer
  than 200 px apart, and tells the person what to fix;
- re-encodes every photo, which removes location and device data;
- stores no name, phone or email; the deletion code is stored only as a hash;
- deletes a person's photos and grades when they enter their code (`/api/delete`).

## 3. Capture protocol (shown on the photo page)

Daylight from a window in front, no lamp behind, no direct sun. No makeup or concealer under the
eyes, no glasses, hair off the forehead. Look straight at the camera, relaxed, not smiling.
Phone at eye level, face filling most of the screen, beauty mode off. Three photos, re-framed
each time, so the model learns from small changes in angle and light.

## 4. How many, and from whom

Aim for **350-400 people x 3 photos (about 1,000-1,200 photos)**. Spread them across:
- sex (roughly half female, half male),
- age bands 18-24 up to 55+ (dark circles and bags change with age),
- skin tone (self-reported Monk 1-10 on the form; South Asian faces mostly fall in 3-8),
- people with and without visible dark circles or bags. If almost nobody has marked bags, the
  model cannot learn them; recruit on purpose to fill the high grades.

`GET /api/stats?token=...` shows the counts so far.

**Split by person, not by photo.** Keep 15% of PEOPLE (all three of their photos) aside as the
test set before any training. Three photos of one face in both train and test would make the
score meaningless.

## 5. Grading

- At least **two raters** grade every photo, alone, at `/label`. A third grades photos where the
  first two differ by 2 or more.
- The grading page shows both eyes, levelled and scaled the same way for every photo, and two
  separate 0-4 scales: dark circles (colour) and puffiness (shape). A dark band with no bulge is
  dark circles 2+ and puffiness 0.
- Start with a **practice round of 30 photos**, compare grades, agree on the borderline cases,
  then delete the practice grades and grade properly.
- "Cannot grade" is the right answer for makeup, glasses, hair over the eye or heavy shadow.

## 6. Check agreement BEFORE training

```
curl "http://localhost:8090/api/export?token=$COLLECT_ADMIN_TOKEN" > labels.csv
python -m eval.rater_agreement labels.csv --mean labels_mean.csv
```

The bar, fixed in advance: **Krippendorff's alpha >= 0.667** per attribute (0.8 is reliable).
Below it, the raters disagree too much for a model to learn anything stable: improve the grading
guide and re-grade. Puffiness is likely to agree less than dark circles; if it stays below the
bar, ship dark circles alone.

## 7. Then

1. Check whether the existing beta under-eye measure already tracks the grades:
   `python -m eval.probe_new_concerns grades --images collect_data/images --labels labels_mean.csv`
2. Train a small model (for example a linear head on frozen DINOv2 features of the eye strip,
   on Kaggle like the other notebooks) on the 85% of people, and test once on the held-out 15%.
3. Ship it only if it beats both a constant guess and the rule-based measure on the held-out
   people, by a margin you write down before testing.
4. Honour deletion requests: remove the person's photos and grades from the next training run.
