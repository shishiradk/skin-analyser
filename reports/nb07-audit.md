# nb07 confound-detector audit — findings and verification status

Raw findings: `nb07_audit_findings.json` (66 items).

## How this was produced, and what that limits

Six independent audits of the nb07 run + the serving code, each finding then sent to three
adversarial refuters. **The run hit a session token limit: 185 of 206 agents died**, including
every refuter for most findings and both synthesis agents.

That has one consequence worth stating plainly: an unverified finding is **not** a refuted one.
The harness marks a finding "rejected" when no verifier survives, so its rejected count is
mostly agents that never executed. Everything below is labelled by what was actually checked.

Four items were then verified by hand, directly against the checkpoint and the serving code.
Those are the only ones treated as established.

---

## VERIFIED — checked directly, evidence reproduced

### 1. Three shipped thresholds rest on a handful of predictions

Recomputed from `confound_heads_final.pt` `metrics.test` (n=19962):

| attr | true positives | TP found | predictions made | precision | recall |
|---|---|---|---|---|---|
| Mustache | 772 | **5** | **5** | 1.000 | 0.006 |
| Goatee | 915 | 39 | **41** | 0.951 | 0.043 |
| Blurry | 1010 | 43 | **51** | 0.843 | 0.043 |
| Eyeglasses | 1289 | 1252 | 1373 | 0.912 | 0.971 |
| Wearing_Hat | 839 | 672 | 735 | 0.914 | 0.801 |

"Mustache precision 1.000" is five predictions. It is not a measurement of precision, and it
must never be published as one. The `P>=0.90` threshold policy is also the wrong objective for
these detectors: they exist to *contextualise* a skin measurement ("facial hair covers the jaw,
so acne coverage there is unmeasured"), and for that a false negative — silently reporting an
occluded region as measured — is worse than a false positive, which only adds a hedge.

### 2. `shrink_checkpoints_fp16.py` silently deleted every threshold

The meta filter excluded **every dict-valued key**:

```python
meta = {k: v for k, v in ckpt.items()
        if not torch.is_tensor(v) and not isinstance(v, dict)}   # <- dropped dicts
```

Dropped from the confound checkpoint: `thresholds`, `derived_thresholds`, `derived_flags`,
`pos_rates`, `metrics`. Kept: `ship_makeup` (a bool).

So the fp16 artefact would arrive **looking correctly gated and carrying no operating
thresholds at all**. It never fired before because the wrinkle checkpoint stores
`severity_thresholds` as a *list*, which survived the filter.

**Fixed** — the filter now carries every non-weight key and prints what it carried, so a silent
drop cannot recur. Regression-checked: wrinkle metadata byte-identical, weights still fp16.

### 3. `quality.py` sharpness contradicts its own face-size check

Measured through the real `quality.assess()` path on tack-sharp synthetic face texture:

| native face px | Laplacian var @512 | sharpness verdict |
|---|---|---|
| 512 | 282 | pass |
| 400 | 49 | fail |
| 320 | 22 | fail, scores 0 |
| **224** | **5** | **fail, scores 0** |

`FACE_PX_PASS = 224` — the smallest face `face_size` accepts. At exactly that size, sharpness
cannot reach `SHARP_PASS = 80` and does not even clear `SHARP_ZERO = 30`, **however sharp the
photo actually is**. Upsampling invents no high-frequency content.

The *measurement* is defensible (a 224px face genuinely carries less usable detail, and the
wrinkle segmenter needs 1–3px ridges). The **advice** was not: it told a user whose photo was
perfectly still and in focus to "hold still / tap to focus".

**Fixed** — below the normalisation side the hint now names the binding constraint (resolution)
instead of blaming focus. Thresholds deliberately unchanged: they have never been calibrated
against real selfies, and loosening them on CelebA evidence would be calibrating on the wrong
distribution. See finding 4.

### 4. The CelebA Laplacian numbers do not transfer

nb07 found `var >= 80.0` would pass 0.2% of human-labelled-*sharp* CelebA images. CelebA is
178×218 upsampled to the 512 normalisation side — by the table above, that is exactly the
regime where variance collapses. The notebook's caveat is correct and sufficient: this
validates the statistic's **ranking** ability (ROC-AUC 0.7609 vs the learned head's 0.9416),
not the 80.0 threshold.

`SHARP_PASS = 80.0` remains **unvalidated against real selfies**. The repo says as much in its
own words — the constants are "tuned against the failure modes described in the module
docstring", i.e. reasoned, not measured.

---

## UNVERIFIED — plausible, refuters died before checking

### Blocker candidate: Haar/YuNet train/serve skew

This one **did** survive all three refuters (the only finding that did).

Feature extraction ran on **Haar** crops (`YUNET None` — the onnx was not attached). The
deployed service prefers **YuNet**: `serve/analyzer.py:250-256`, with `models/yunet.onnx`
(232 KB) shipped via `.dockerignore` whitelist and `deploy/Dockerfile`.

`serve/quality.py:111-112` documents the divergence in the serving code's own words: *"YuNet
emits ~0.75-0.85 w/h on a frontal face; the Haar fallback emits SQUARE windows by
construction."* Under the analyzer's expansion (x −0.25w/+1.25w, y −0.45h/+1.20h), a square
Haar box gives crop aspect 1.5/1.65 = 0.909 and a 0.80 w/h YuNet box gives 0.727 — a ~25%
relative difference. Because `_preprocess` squash-resizes to 224×224 identically at train and
serve, the effect is **anisotropic stretch**, not lost field of view. One refuter measured
expanded-crop IoU 0.765 with the face rendered 1.29× wider.

Root cause worth fixing regardless: the feature-cache key and `TRANSFORM_TAG` **omit the
detector backend**, so a Haar-built cache and a YuNet-built cache are indistinguishable and
silently interchangeable. Re-running with the onnx attached would reuse the Haar features.

**Recommendation: do not wire the head into serving until features are re-extracted with
yunet.onnx attached.** It is a dataset-attachment fix, not a research task. Record the backend
in the cache key and the checkpoint as part of it.

### The makeup gate fired, but its statistic is contestable

Multiple audits argued the gate is mis-specified, and none of it was refuted-or-confirmed:

- **The stated cause may be wrong.** The FAIL message says *"the head is reading gender, not
  cosmetics"*. Within-subgroup numbers push back: among women AP 0.9746 against a 0.7738 base
  rate; among men AP 0.1064 against a **0.0038** base rate — roughly 28× lift. The head does
  discriminate makeup inside each gender.
- **AP is prevalence-dependent**, so comparing it across subgroups with base rates 0.7738 and
  0.0038 compares quantities that are not on one scale. A 0.15 gap may be unreachable by any
  realistic classifier at those rates, in which case the FAIL carries little information about
  confounding.
- **The gate ranks; the product ships a boolean.** The audited statistic is not the served one.
- **The unarguable reason stands**: at CelebA's male base rate, a `P>=0.90` flag is not
  attainable for men at any model quality, and `Heavy_Makeup` has **9** male positives in val —
  it cannot be audited at all. *Cannot verify ⇒ do not ship* survives every objection to the
  statistic.

Do not ship the makeup flag. Do rewrite the gate's rationale — and consider replacing the
statistic (a prevalence-adjusted lift, or subgroup ROC-AUC) before reusing it.

### facial_hair was exempted from the same gate by assertion

Waived as "the association is causal". True — facial hair does correlate with sex — but the
female subgroup carries **11 positives** (pos_rate 0.0009, AP 0.0064), so false-positive
behaviour on women is **unmeasured, not benign**. If the union ships, publish the gender-only
baseline alongside it and say which half is unmeasured.

### Others not chased down

Serving design (shared-CLS-feature reuse, a `ship_makeup` backstop keyed on source attrs rather
than the flag name, `catalogue()`'s type ladder mis-filing a flag set as `severity`, `_build()`
running before `torch.load()` while the head's width comes from the checkpoint's `attrs`), the
underpowered backbone A/B, VAL reuse across model selection + threshold fitting + the audit, and
the Haar detection-failure subpopulation. See the JSON.

---

## Status

Not shipped. The head is downloaded and its metadata now survives fp16, but it is **not wired
into `serve/analyzer.py`** and should not be until the detector skew is resolved. The two
serving fixes above are independent of that and are live.
