# Serving-crop audit — wrinkle, acne, skin type

`notebooks/10-serving-crop-audit-all.ipynb`, run 2026-09-16 on a T4. Raw numbers in
`serving_crop_audit.json`. The question, per model: *on its own held-out split, what does the
crop production feeds it cost, versus the frame it was trained on?* Same method as nb-09, which
found the age model was being served a crop worth the same as no face detection.

Every gate reproduced its published number **exactly** (Dice 0.6318 vs 0.632; 83.45%; 90.95%),
so each row below is the deployed fp16 weights on the true val split. Decision rules were fixed
in Cell 1 before any number was computed.

> **Correction, 2026-12-30.** The skin_type numbers here come from a validation split in which about
> 86% of the images had a copy of the same photo in training. They do not show real accuracy: on 584
> unseen photos the model scored 36.5%. The crop comparison may be affected in the same way. See
> [docs/03-skin-type.md](../../docs/03-skin-type.md).

| model | training frame (`full`) | production (`serve`) | cost | best | decision |
|---|---|---|---|---|---|
| **skin_type** (acc) | **0.9095** | 0.8556 | **+5.4 pp** [3.3, 7.6] | full | **ADOPT `full`** |
| acne (exact) | 0.8345 | **0.8483** | −1.4 pp | serve | keep |
| wrinkle (Dice) | 0.6318 | 0.6198 | +0.012 [0.007, 0.016] | full | keep (under the 0.02 bar) |

## skin_type — the second real crop finding

```
full 0.9095   sq1.4 0.8698   serve 0.8556   sq1.0 0.7651   box 0.6968
```

Monotonic: the tighter the crop, the worse. This model learned from whole dataset frames — **48
of its 630 val images have no detectable face at all** (skin close-ups, oddly framed shots) — and
it uses context outside the face. Stamped `crop_regime=full` into `classifier_dinov2_final.pt`;
the analyzer now feeds it the whole upload. **Caveat, stated in the model card:** a phone selfie
is a different kind of whole frame from a dataset image (more background, smaller face). The
90.95% was measured on dataset frames. Only real photos settle what `full` does on a selfie.

## acne — the crop helps, slightly

`serve` 84.83% vs the training frame 83.45%, within-1 100% under every regime. ACNE04 images are
already face-level, so `serve` on them is a modest re-centring. Nothing to change.

## wrinkle — a small, real cost, deliberately not acted on

`serve` costs 0.012 Dice against the aligned FFHQ frame, and the CI excludes zero — it is real.
It is also under the 0.02 bar set before measuring, and `full` here means "the aligned 1024 px
FFHQ frame", which is **not** what `full` would mean on a phone photo (that would be the entire
upload, background and all). Adopting `full` for wrinkle on this evidence would be adopting a
regime the audit could not actually test. Kept `serve`. Severity-bucket agreement on the served
crop: 55.5% exact, 91.0% within-1 (vs 60.0% / 95.5% on the frame) — the numbers now in the card.

## Fast mode: dead

TASKS.md T12 asked what a 512 px wrinkle input would cost before anyone wrote a switch:

```
serve crop @1024   Dice 0.620    severity 55.5% / 91.0%
serve crop @512    Dice 0.434    severity 50.5% / 87.0%    -0.186  CI [-0.204, -0.170]
```

Far below the 0.55 floor. The thin structures a wrinkle *is* do not survive the downscale. No
fast mode; a crowd waits for the real one. The queue and its ETA are what make that tolerable.

## What this leaves unmeasured

All three datasets are already face-level or aligned, so `full` on the val set is the training
frame, not "no detection". The audit can say what each face crop costs *relative to training*;
it cannot say what a raw phone frame does. That is `eval/score_labelled.py` on real photos.
