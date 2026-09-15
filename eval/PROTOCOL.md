# Real-world evaluation protocol

How to build a test set from photos of real people **without fooling yourself**.

The fear this document answers: *"if I collect selfies of random people, and the eval says
everything is fine, how do I know it isn't fine only because I have no idea what the truth
is?"* That fear is correct. An eval that cannot fail is not an eval.

---

## 0. The governing rule: validate the eval before you trust it

Before the test set is allowed to judge the model, the test set must catch a bug you
**already know about**.

We have one: the wrinkle model was reported firing on faces with no wrinkles. So:

1. Put ~15 faces under 25 in the set. They have no meaningful wrinkles. That is not a
   judgement call.
2. Run the eval.
3. If it does **not** flag the known false-positive behaviour, the eval is broken — fix the
   eval, not the model.

Only after the harness reproduces a known failure may its silence on other metrics be read as
evidence of anything. A green eval on an unvalidated harness means nothing at all.

The same logic drives `eval/invariants.py`: it is designed so the reported bug *must* trip the
`blur` ladder. If it doesn't, the ladder is wrong.

---

## 1. Ground truth is not equally available. Stop treating the five metrics alike.

| Metric | Truth obtainable? | Source | Cost |
|---|---|---|---|
| **Age** | **Yes, exactly** | Ask for birth year | Free |
| **T-zone region** | **Yes, objectively** | Hand-draw ~20 masks; it is anatomy | One afternoon |
| Skin type | Approximately | Self-report (what every brand quiz uses) | Free, noisy |
| Wrinkle severity | Perceptual only | Consensus of several lay raters | Medium |
| Acne severity | Clinical | A dermatologist, or lay "perceived severity" | High / medium |

**Build the test set around age.** It is the only metric with free, exact, independently
verifiable ground truth — a person's birth year is not a matter of opinion. Every other
measurement rides along on the same photos for free. A 60-person set gives you a real,
defensible MAE on the day you finish collecting, and everything else is a bonus.

Do not pretend the bottom three rows are as solid as the top two. Report them differently.

---

## 2. For perceptual metrics, rank — do not grade

Asking someone "grade this face 0–3 for wrinkles" produces mush; different raters anchor
differently and one person's "moderate" is another's "mild".

Asking "**which of these two faces has more wrinkles?**" produces agreement. People are far
more reliable at comparison than at absolute judgement.

So:

1. Sample ~200 random pairs from your 60 images.
2. Have 3 people answer the pairwise question for each.
3. Fit a Bradley–Terry (or Elo) score per image → a continuous perceptual ground-truth scale.
4. Score the model by **Spearman correlation** and **pairwise ranking accuracy** against it.

This is both cheaper and more honest than inventing a 4-point clinical scale you are not
qualified to define. And "I used pairwise comparison because absolute ordinal grading has poor
inter-rater reliability" is a genuinely strong thing to be able to say.

---

## 3. Measure the humans first. Their agreement is your ceiling.

Before comparing the model to the labels, compare the **labellers to each other**:

- ordinal grades → quadratic-weighted Cohen's kappa, pairwise between raters
- 3+ raters → Krippendorff's alpha
- pairwise comparisons → percent agreement on the same pair

If three people agree with each other at κ = 0.55, a model scoring κ = 0.50 against their
consensus is at ~91% of the achievable ceiling, **not** "barely better than chance". Without
this number you cannot tell a bad model from an ill-defined task — which is exactly the "it
failed and I didn't know" trap, in its most common form.

Report both numbers, always: `model κ=0.50 vs human ceiling κ=0.55`.

---

## 4. Stratify. Do not randomise.

60 random selfies from your contacts will be 60 clear-skinned 25-year-olds in the same
apartment lighting. Every metric will look excellent and you will have learned nothing.

Fill **cells**, deliberately, and record each as metadata:

| Axis | Cells | Why |
|---|---|---|
| Age | ≥5 each in 10s / 20s / 30s / 40s / 50s / 60s+ | The audit found MAE ranges 1.8y → 8.6y across age |
| Skin tone | Self-reported **Fitzpatrick I–VI**, ≥8 in IV–VI | The audit found a 1.5y gap, worst on Black faces |
| Condition present | ~half **with** visible acne, half **without** | You cannot measure false positives without negatives |
| Lighting | Indoor / window / outdoor / low | Where real failures live |
| Occlusion | Glasses, beard, makeup, hair over forehead | Each is a plausible detector break |

Use self-reported **Fitzpatrick**, not race. It is a standard scale, it is self-reportable, and
it is closer to the physical thing the model actually sees. (UTKFace's "race" label was an
annotator's guess; do not repeat that mistake in your own data.)

**The negatives matter most.** The known bug is a false positive. A set with no clear-skinned,
young, wrinkle-free faces in it is structurally incapable of detecting it.

---

## 5. Pre-register the thresholds

Write down, **before** you look at a single result:

```
age            MAE <= 6.0 y on real selfies            (val is 4.23 y; expect domain shift)
wrinkle        0 severity>=2 predictions on under-25s  (the known bug)
wrinkle        Spearman >= 0.5 vs consensus rank
acne           balanced accuracy >= 0.55 vs consensus
skin_type      accuracy >= 0.50 vs self-report         (3 classes, chance = 0.33)
face detection >= 95% of usable photos
```

Commit that file. Then run. A threshold chosen after seeing the number is not a threshold, it
is a rationalisation — and the whole point of this exercise is to build something that can
tell you bad news.

---

## 6. At N=60, you are the eval

Do not over-engineer. Sixty model outputs can be **eyeballed in half an hour**. Sit down, look
at every one, mark each obviously-wrong / plausible / obviously-right. Gross failure is
visible to you directly, with certainty, and no statistics can beat direct observation at this
sample size.

The formal machinery in sections 2–5 is for deciding whether 4.2 y is really better than 4.6 y.
It is not needed to notice that a 19-year-old was graded "severe wrinkles".

**Know what N buys you.** With 60 images and a residual spread of ~5 y, the standard error on
MAE is about 0.65 y. So you can distinguish 4.2 y from 6.5 y, and you *cannot* distinguish
4.2 y from 4.6 y. Say so in the report rather than quoting a difference the sample cannot
support. Likewise, if 20 under-25s produce zero wrinkle false positives, the rule of three puts
the 95% upper bound on that failure rate at ~15% — real evidence, but not "solved".

---

## 7. Consent and storage

A face photo is biometric data. Under Illinois BIPA a "scan of face geometry" is covered
whether or not you identify anyone, and BIPA — not GDPR — is this project's real exposure.

- **Written, specific, revocable consent** from every person. Name the purpose ("testing a
  skin-analysis model"), the retention period, and how to withdraw.
- **Never commit the images.** `eval/images/` is gitignored. Keep photos off the public repo,
  off the Space, and out of any dataset upload.
- **Commit only derived data**: the label CSV keyed by a per-subject pseudonym, plus a SHA-256
  of each file so the set is reproducible without publishing anyone's face.
- **Do not scrape.** Photos of people who did not agree are not a test set, they are a
  liability.
- Delete on request, and actually be able to — which is why the key is a pseudonym you control.

The deployed API already never stores images (`serve/store.py` persists scores only). Keep the
test set to the same standard.

---

## 8. Order of work

1. **`python -m eval.invariants`** — today, on any face photos you already have. Zero labels,
   zero consent, catches the loudest class of bug. Do this before collecting anything.
2. **Collect 60 photos with birth years.** Age MAE lands immediately.
3. **Hand-draw 20 T-zone masks.** Objective, one afternoon, gives a real Dice number.
4. **Pairwise-rank wrinkles** with 3 raters, measure their agreement first.
5. Acne and skin type last — they are the weakest ground truth and the least worth the effort.

---

## 9. The label file, and the one command that scores it

`eval/labels.csv` — one row per photo in `eval/images/`. Commit this file (it holds no pixels
and no names); never commit the photos.

| column | required | values | notes |
|---|---|---|---|
| `file` | yes | filename in `eval/images/` | |
| `birth_year` | yes | `1998` | the one exact label; ask, do not guess |
| `photo_year` | no | `2026` | defaults to the current year |
| `fitzpatrick` | no | `1`–`6` | **self-reported**, the standard scale; not race |
| `lighting` | no | `indoor` / `window` / `outdoor` / `low` | for slicing failures |
| `wrinkle_rank` | no | any number, higher = more wrinkled | from the pairwise ranking (§2), e.g. Bradley–Terry score |
| `acne_present` | no | `0` / `1` | "visible breakouts, yes or no" — the negatives are what catch false positives |
| `skin_type` | no | `oily` / `dry` / `normal` | self-report, what every brand quiz uses |
| `subject` | no | any pseudonym | so bursts of one person can be grouped; never a real name |

```
python -m eval.score_labelled --images eval/images --labels eval/labels.csv --local
python -m eval.score_labelled --images eval/images --labels eval/labels.csv --api https://…
```

It prints PASS/FAIL against the §5 thresholds (which live in the script as constants, so they
cannot drift from this document silently) and writes `reports/real_world_eval.json`. It runs
with only `file` + `birth_year` filled in; every optional column adds a section. **§0 applies**:
the under-25 wrinkle false-positive line must fire on a set that contains under-25s, or the
scorer is telling you nothing about the model.
