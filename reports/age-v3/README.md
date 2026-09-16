# Age v3 vs v3b — same model, two crop regimes

Both runs: `notebooks/04-age-estimation-v3-serving-crop.ipynb`, init from v2, UTKFace
(utk-head cut, YuNet-cropped) + APPA-REAL, validated on the same 3,402 held-out faces nb-08
audited. The only difference is `CROP_REGIME` — the crop the model is **both trained and
served** on.

| run | crop_regime | val MAE | v2 on the same crops | best epoch |
|---|---|---|---|---|
| **v3** (deployed) | `serve` (box grown 1.5×1.65) | **4.146** | 4.967 | 10 of 19 |
| v3b | `sq1.0` (square on the raw box) | 4.188 | 4.320 | 9 of 17 |

Paired on identical faces (`age_v3_per_image.csv` from each run):

```
sq1.0 − serve = +0.042 y     95% bootstrap CI [−0.037, +0.122]     sq1.0 better on 49.3% of faces
```

**The two are statistically indistinguishable.**

## What this means

nb-09 found `sq1.0` beat `serve` by 0.63 y — *for the v2 weights, which had never seen the
`serve` crop*. That gap was **train/serve mismatch**, not crop quality. Once the model is trained
on the crop it is served (either crop), the gap vanishes: 4.146 vs 4.188, CI through zero.

So the lever was never "which crop" — it was "the same crop at train and serve time". Both v3
runs have that; both are ~0.8 y better than v2 in production.

Per decade the two crops trade places (sq1.0 −0.35 to −0.67 y on 60+, +0.29 y on the 20s):
tight crops favour old faces where skin texture carries the signal, loose crops favour young
faces where hairline and context do. Suggestive at n=31–117 per old decade; not actionable.

## Decision (TASKS.md T4), and what replaced it

v3b did not beat v3 (the pre-registered rule for a *swap*), so it did not replace it. But two
equal models trained on different views of every face are exactly the case where averaging
helps, and the paired predictions were on disk:

```
v3 alone        4.146
v3b alone       4.188
mean of both    4.071    gain vs v3 +0.075 y    paired 95% CI [+0.034, +0.116]
```

| slice | v3 | ensemble | Δ |
|---|---|---|---|
| Black faces | 4.770 | 4.590 | **+0.18** — the largest group gain |
| 70s / 80s | 6.99 / 6.97 | 6.49 / 6.46 | +0.50 each |
| 20s | 2.81 | 2.89 | −0.08 |
| Indian / Others | 4.14 / 3.24 | 4.18 / 3.24 | ~0 |

**Deployed as an ensemble**: `age_volo_v3_final.pt` (`serve` crop) + `age_volo_v3_sq1.0_final.pt`
(`sq1.0` crop), served as the mean of the two expected ages. Cost: one extra 224 px forward pass
(~0.11 s on an idle machine, ~2 % of a scan) and 52 MB fp16. The pair's MAE, per-decade table
and gain CI are stamped **in the v3b checkpoint** (`ensemble_*` keys) and are used only when the
primary that loaded is the partner they were measured with; otherwise v3b is refused and v3
serves alone. Caveat stated in the model card: the combination was chosen after seeing both val
results, so the true gain is likely a little under 0.075.

## One untested argument for sq1.0

`serve` clipped at an image border on 75% of utk-head faces (nb-09) — those photos have little
room around the head, so in training the crop was effectively "as much as the frame allowed".
A phone selfie with plenty of room around the face will *not* clip, so the face lands smaller in
the 224 px input than anything v3 trained on. `sq1.0` is invariant to that: a square on the box
looks the same however much background surrounds it.

This is a hypothesis, not a measurement. It is the kind of thing `eval/invariants.py` with a
padding transform would settle in ten minutes on real faces (TASKS.md T8), and the real-photo
test is where v3's lead over v3b will hold or not. Until then, the validation number decides.

## Files

- `age_v3_report.json` — v3 (`serve`) run: history, per-decade MAE, signed error
- v3b checkpoint `age_volo_v3_sq1.0_final.pt` lives in the Kaggle kernel output
  (`age-estimation-v3-serving-crop`, version 3); not fetched into `checkpoints/`
