# Skin Analyser — Expansion Roadmap

**Status:** decision document. Source of truth is `c:/tmp/roadmap_research.json` — eight research
agents. **Most** datasets were verified through the Kaggle API; the exceptions are marked
**unverified** in place (the two Roboflow Universe entries in §2.2, `himanshurajput123` and
`meriemaadou` in §2.3), and three non-Kaggle sources are cited as literature or vendor pages rather
than datasets. **Two** agents downloaded the data and ran the deciding experiment before
recommending anything (§2.1, §2.3); a third parsed the killa92 spreadsheets directly (§2.4).

**Reading rule for this document.** Every dataset is named by its verified Kaggle slug and its
label type. `REAL-human` / `REAL-clinical` means a person assigned the label. `PROXY-synthetic`
means a rule, a lookup table, or an algorithm assigned it. Where a research agent could not
confirm something through a tool call it is marked **unverified** and must stay that way.
**No external benchmark, published SOTA, or third-party accuracy figure appears anywhere in this
document, because none was verified.** "No benchmark verified" is the correct entry and it appears
often. This project has already shipped one fabricated benchmark ("published results on this
dataset are 0.4–0.6 Dice") into interview material; that must not recur.

---

## 1. Where the project stands today

Live at `https://shishir11-skin-analyser-api.hf.space`. Five models, each fed the same
YuNet-cropped face crop from one detection pass.

| Model | Architecture / input | Headline metric | Label provenance | Training set |
|---|---|---|---|---|
| `skin_type` | DINOv2 ViT-B/14 @224 | **Withdrawn 2026-12-30:** 36.5% on 584 unseen photos. The 90.95% val acc was inflated by copies of training photos ([docs/03](docs/03-skin-type.md)); switched off in the API | **REAL** human labels | Oily-Dry-Normal |
| `acne` | DINOv2 ViT-B/14 @224 | 83.45% exact / 100% within-1 on its own dataset. On 145 other photos it catches strong acne and misses mild acne ([docs/01](docs/01-acne-severity.md), 2026-12-30) | **REAL** human labels | ACNE04, 1,457 imgs — at ceiling |
| `oily_regions` | U-Net++ EffNet-B4 @512 | mIoU 0.932 | **MIXED — see §1.1** | CelebAMask-HQ |
| `age` | VOLO-d1 (MiVOLO) @224 | MAE 4.23 y | **REAL** human labels | `jangedoo/utkface-new`, 23,708 imgs |
| `wrinkle` | U-Net++ EffNet-B4 @1024 | Dice 0.632; severity 60.5% exact / 95.5% within-1 | **REAL** human labels | `karmagames/wrinkles-dataset` (FFHQ-Wrinkle), 1,000 manual masks — **licence "Unknown" per the Kaggle API; upstream correspondence to `github.com/labhai/ffhq-wrinkle-dataset` is asserted by the uploader and unverified** |

Every one of those numbers is that dataset's **own validation split**. None is a real-world number.

### 1.1 `oily_regions` — the precise provenance, because the loose version is wrong in both directions

The project's own summary calls this model "synthetic labels". That is imprecise, and the research
corrected it against `notebooks/02-oily-region-segmentation.ipynb` cell 3:

- The masks are built from CelebAMask-HQ's **human-annotated part files** `{id:05d}_skin.png` and
  `_nose.png`. The **skin-versus-not-skin boundary is real human supervision.**
- Only the **partition of that region into `t_zone` vs `general_oily`** is the invented rule
  (top 35% of the skin bounding box, plus the nose). That half is **PROXY-synthetic**.
- The **mIoU 0.932 is inflated by the easy background class** and must never be quoted bare as
  evidence that the T-zone rule is correct.

So: do not say the model is entirely synthetic, and do not now over-correct and call it
"real-labelled" without saying which half is which. Unioned, classes 1+2 are a genuine facial-skin
segmenter — which is what makes the `skin_region` re-badge in §3.15 legitimate.

### 1.2 Serving constraints

| Constraint | Value |
|---|---|
| Host | Free Hugging Face CPU Space, 2 vCPU, 16 GB RAM |
| Weight cap | **Hard 1 GB on committed repo files.** Pip packages installed in `deploy/Dockerfile` land in the image, **not** the repo, and do not count. |
| Measured usage | **483.5 MB of model weights** — 2 × DINOv2 ViT-B/14 @173.56 MB fp16 + age 52,060,827 B + wrinkle 42,149,991 B + oily_seg ≈42.2 MB. Plus `models/yunet.onnx` 232,589 B and code → **~484 MB committed. ~510 MB (51%) free.** |
| Latency | `/analyze` 7–10 s, ~60 s cold start |
| Binding constraint | **Latency, not memory.** Anything that trades accuracy for MB is a bad trade here. |
| Training | Free Kaggle T4 ×2, quota-limited, 9 h session cap |
| API surface | FastAPI, CORS on, `GET /` serves a testing UI, `/docs` Swagger enabled by default, `/analyze` unauthenticated and un-rate-limited |
| Quality gate | `serve/quality.py`, 6 checks (`face_detected`, `face_size`, `sharpness`, `exposure`, `frontality`, `framing`), `MIN_PASSING_CHECKS = 4`, fed the same YuNet box the models use |

Two bugs the research reported in `serve/quality.py` — an undefined `RATIO_FRONTAL` and a
three-argument call into a two-parameter `assess()` — **have since been fixed and committed**
(HEAD `8673712`; `assess()` now takes `face_found`, and `analyzer.py:330` wires it in). Verified in
this repo. Do not spend a step on them. Whether the live Space has been redeployed from that commit
is **unverified from here**.

### 1.3 The four open weaknesses

1. **`oily_regions`' t_zone/general split is an invented geometric rule** scored against itself
   (§1.1). **A recent honesty fix already removed `oily_percentage` and the model's own skin-type
   verdict** (verified in this repo at `serve/analyzer.py:412-419`; not from the research JSON):
   `oily_percentage` was `t_zone + general_oily`, i.e. every non-background pixel — *how much of the
   frame is face* — which sat in a 31–36% band on every measured face and flipped the verdict on
   ~2pp of framing; and the dropped `skin_type_from_segmentation` disagreed with the trained
   classifier (since withdrawn, see the table above) on 3 of 5 test faces.
2. **Wrinkle severity is bucketed at FFHQ quartiles.** The thresholds
   `[0.003174, 0.005397, 0.008198]` are the 25/50/75th coverage percentiles of FFHQ-Wrinkle's 1,000
   annotated images. **"Severe" means top quartile of that dataset** — not a clinical grade and not
   a population norm. Copy that says "moderate wrinkles" is a false claim about the user.
3. **No real-world labelled test set exists.** Every published metric is a dataset's own val split,
   on tight aligned crops, while real traffic is phone selfies. **Real-world accuracy is unknown and
   is very likely worse than every number in the README.**
4. **The shipped wrinkle model's training data has an unresolved licence.**
   `karmagames/wrinkles-dataset` returns `license_name: "Unknown"`. The same string is treated as a
   hard blocker for four datasets in §2 — it is an exposure this project already carries, and it
   should be stated rather than only applied to candidates.

### 1.4 Additional live defects the research found in code (all re-verified in this repo)

| Defect | Location | Note |
|---|---|---|
| `wrinkle.low_confidence` is **provably always `False`** | `serve/analyzer.py:398` | If the mask is non-empty, `prob[mask].mean() > 0.5` by construction. If empty, `prob.max() <= 0.5`, so `1.0 - prob.max() >= 0.5`. **Both branches give conf ≥ 0.5.** Dead code shipped as a safety signal. Minor: `1.0 - round(x,4)` rounds before subtracting. |
| Age fakes a per-request confidence | `serve/analyzer.py:367` | Returns `mae_years` — a val-split *aggregate* — inside each user's result as if it were their error bar. |
| No per-model timing anywhere | `serve/analyzer.py` | Every latency claim, including this document's, is currently unmeasured. |
| No thread pinning | `serve/`, `deploy/Dockerfile` | Confirmed by grep: no `set_num_threads`, no `OMP_NUM_THREADS`. In a container torch reads the **host** core count, not the 2 allocated vCPUs — classic oversubscription on a 2-core cgroup. |
| Train/serve aspect skew | `analyzer.py:310-311`, `:136` | Crop is `1.5·bw` wide × `1.65·bh` tall ≈ **0.73 w/h**; `_preprocess` does a plain `cv2.resize` with no aspect preservation. Every model was validated on square source images (UTKFace ~200², FFHQ 1024²), so the served face is squashed ~27% horizontally. |
| Split-reproduction hazard | `notebooks/01`, `03`, `04` | All seed the shuffle (`random.seed(42)`) but build the sample list from **unsorted** `os.listdir`. Directory order is not contractually stable, so a regenerated "val split" may not be the one the model was validated on — and part of it may have been in train. |
| Abuse surface | `serve/api.py` | `/analyze` unauthenticated and un-rate-limited; `/docs` enabled by default. A 12 MB upload cap and a 50 MP decompression-bomb guard are already enforced (`serve/api.py:32-33, 94-106`). |
| Stale public doc | `deploy/README.md` | Still advertises "ViT-B/16 ordinal (age), EfficientNet-V2-L (wrinkle)". The deployed models are VOLO-d1/MiVOLO and U-Net++ EffNet-B4. A public doc misstating which model is running is a real integrity defect in a project whose selling point is honesty. |

---

## 2. What we investigated and REJECTED

This section comes first because it is the most credible part of the document. **Five** candidate
features were investigated and **all five are rejected**. In **two** of them (§2.1 dark circles,
§2.3 redness) a research agent implemented the non-ML fallback end to end and measured it failing;
in §2.2 and §2.4 the fallback was costed and specified but **never built** — those rejections rest
on the absence of labels, not on a measurement. Those numbers are **internal pilot measurements from
this research session, never published results**, and must always be attributed as such.

> **Update 2026-12-19 (owner's decision).** The project owner asked for these concerns in the
> app anyway. They now ship as **beta, within-face RELATIVE measurements** (`serve/concerns.py`,
> `docs/NEW-CONCERNS.md`): under-eye darkness, spots, redness and pores, plus ITA skin tone
> (§3.6). The verdicts below are NOT reversed: none of them is a trained model or a severity
> grade, each says `validated: false`, and none feeds recommendations. They differ from what was
> rejected in one way that matters: §2.1 and §2.3 tested ABSOLUTE indices across photos, which
> white balance and exposure dominate; these compare regions of the same face in the same photo.
> Whether that is enough is decided by `eval/probe_new_concerns.py` against the killa92 grades,
> with kill criteria written before it is run. Puffiness is not built. A consent-based
> collection kit (`collect/`, `docs/DATA-COLLECTION.md`) is the route to real labels.

### 2.1 Dark circles / periorbital hyperpigmentation — NOT RECOMMENDED

**Searched.** `periorbital`, `eye bags puffy`, `under eye dark circle detection`,
`facial skin problems classification dark spots` — **all four Kaggle queries returned zero
results.** "dark circles" returns semantic noise (a stone-circles sentiment dataset, a Valorant
agents dataset); "under eye" returns drowsiness and ophthalmology (OCT, retinopathy) sets. **There
is no dedicated periorbital dataset on Kaggle.** Every genuine hit arrived via multi-attribute
skincare datasets, each assessed below.

**Found, and why each fails.**

| Slug | label_type | Size / licence | Why it fails |
|---|---|---|---|
| `hafsamahbub17/acne-wrinkles-and-eyebags-yolov8` | **PROXY-synthetic** | 91,378,943 B; 2,744 jpg + 2,746 txt; API says CC0, bundled `data.yaml` says CC BY 4.0 — **the two disagree** | Downloaded and audited. **Three independent killers:** (1) the "Eyebags" boxes are not under-eye ROIs — **median box area is 21% of the whole image**, and rendered they span both eyes + nose + cheeks, sometimes the mouth; (2) in the valid split the **median "Wrinkles" box covers 94% of the image** — whole-image classification labels auto-converted into full-frame boxes, the exact pattern that burned wrinkle v1; (3) **46.1% of test images (253/549) have a near-duplicate in train** by perceptual hash (dHash Hamming ≤4), so any metric is largely memorisation. Also heavily elderly-skewed with repeated identities, and wildly non-iid class balance across splits (441/549 valid images contain eyebags vs 60/549 in test). |
| `killa92/facial-skin-analysis-and-type-classification` | **REAL-human**, single unrated annotator | 171,615,143 B; 4,093 jpg + 2 xlsx; Apache 2.0 | The **only** verified source of genuine human `Dark circles around eyes(0-5)` severity labels — and only **200 images of 4,093** carry any severity annotation. Grade distribution across all 200: `0:20, 1:46, 2:87, 3:41, 4:6, 5:0` — effectively three usable classes. **Halo-contaminated:** the dark-circle column correlates **+0.468 with eye puffiness**, +0.356 with forehead wrinkles, +0.297 with skin elasticity, and 15 of 16 correlations with other attributes are positive (mean \|ρ\| 0.185). It tracks a general "tired/older-looking face" impression, not isolated periorbital pigmentation. |
| `drishyatomar/glowmix-merged-facial-skincare-dataset` | REAL-human upstream, **LICENCE-BLOCKED** | 4,085,624,658 B (4.09 GB); Kaggle page says MIT | Confirmed to physically contain the Nexdata `4788-images-Human-Facial-Skin-Defects-Data-main` folder — the best dark-circle source found (4,788 images incl. **994 dark circles**). Its own README ends **"Licensing Information: Commercial License."** GlowMix redistributes it under MIT, **which the uploader had no right to grant.** Labels are binary presence, not severity, and the filename-flag-to-class mapping could **not** be verified (per-class counts sum to 5,020 across 4,788 images — an unresolved inconsistency). Marked verified for existence and contents only, **not for label semantics**. Also 4× the entire Space budget. |
| `ahmedismaiil/skin-issues-version-2-dataset-balanced` | REAL-human | 430,250,207 B; 9,770 imgs; **licence literally "Unknown"** | Listed only to close the loop: classes are acne, blackheads, dark spots, pores, wrinkles. **No dark-circle or under-eye class at all.** |
| `https://www.nexdata.ai/datasets/computervision/1052` | REAL-human | 21,302 imgs; **PAID / commercial** | The largest cosmetic pigmentation-labelled set that exists, behind a paywall, out of scope for free infrastructure. Its ">97% label accuracy" is a **vendor claim copied from their page**, not an independent evaluation. |

**The empirical test that killed it.** The agent implemented the non-ML fallback end to end —
YuNet detect → the 5 landmarks it already returns → all ROIs scaled by inter-ocular distance →
median-Lab patch under the eye vs a cheek reference → report ΔL\*, ΔITA, Δa\* — and evaluated it
against all 200 killa92 human severity ratings (196 usable; 4 YuNet failures), across
3 cheek-reference geometries × 2 filters:

| Configuration | n | Spearman ρ (ΔL\*) | Spearman ρ (ΔITA) |
|---|---|---|---|
| cheek directly below eye, all faces | 196 | +0.171 | +0.146 |
| cheek directly below eye, **frontal only** | 96 | +0.188 | **+0.240** (best of six) |
| cheek lateral, all | 196 | +0.137 | +0.132 |
| cheek lateral, frontal only | 96 | +0.097 | +0.145 |
| cheek outer, all | 195 | +0.063 | +0.074 |
| cheek outer, frontal only | 96 | −0.055 | +0.037 |

The best number, **+0.240, is the best of six configurations on n=96** (critical ρ for p=0.05 at
n=96 is about 0.20), so after multiple comparisons **it is not reliably distinguishable from
noise**, and it implies **R² ≈ 0.06** — the measurement explains roughly 6% of the variance in the
human rating. Mean ΔL by grade is **non-monotonic and mostly negative** (grade 0: −2.49, 1: −6.17,
2: −1.87, 3: −1.71, 4: +6.11) — i.e. the under-eye region measured **brighter** than the cheek for
most faces — with per-grade SDs of 7–13 dwarfing the between-grade spread. Requiring frontality to
get even that discards half the images (196 → 96).

Root cause is visible in the rendered ROI overlays: uncontrolled scraped selfies with hard side
lighting, tilted heads, visible concealer, burnt-in watermarks and annotation overlays.
**Illumination gradient dominates the physiological signal. A measure that swings ±10 L\* on
lighting alone cannot resolve a grade difference worth ~2 L\*.**

**Honest limits on this rejection.** The null could be the agent's geometry rather than the method
— six variants and three ROI placements were tested, not every conceivable formulation, so the
finding is *"this does not work on this data with these six variants"*, **not a proof of
impossibility**. Equally, the 200 reference labels are one unknown annotator with a demonstrated
halo effect, which mechanically caps any correlation a measurement can achieve. **The two cannot be
separated at n=200 — which is exactly why the feature cannot be validated at all, and therefore
must not ship.** The `+0.240` figure must never be quoted as a result.

**If it is ever revisited**, the only honest unlock is collecting a few hundred images under
controlled, consistent lighting with 2+ independent raters and **measuring inter-rater agreement
first**. Absent that, there is nothing to validate against.

**What was harvested instead:** YuNet's 5 landmarks (§3.7) — 0 MB, 0 GPU hours, 0 added latency.

### 2.2 Hyperpigmentation / dark spots / melasma / post-acne marks — NOT RECOMMENDED

**Searched.** Nine Kaggle queries: `hyperpigmentation`, `melasma`, `dark spots skin`,
`skin blemish` **(0 results)**, `pigmentation segmentation`, `facial spots`, `freckles`,
`skin spot detection mask` **(0 results)**, `post inflammatory hyperpigmentation` **(0 results)**,
`acne scar segmentation` **(0 results)**. **Zero datasets with pigmented-spot masks were returned by
any of them.**

**Found, and why each fails.**

| Slug | label_type | Size / licence | Why it fails |
|---|---|---|---|
| `killa92/facial-skin-analysis-and-type-classification` | **REAL-human** | 171,615,143 B; Apache 2.0 | The **only verified source of real human pigmentation grades** — `dark spots(0-5) / pigmentation(0-5)`, `post acne marks(0-5)`, `freckles(0-5)`. Covers **150 train + 50 val = 200 images of 4,093**, per the dataset's own description. Annotator unnamed and unqualified — **assume one lay annotator, not a dermatologist**. Images **stretch-resized to 640×640**, distorting aspect ratio. **Too small to train on; excellent as an external eval set — see §3.5.** |
| `ahmedismaiil/skin-issues-version-2-dataset-balanced` | REAL-human (folder labels only) | 9,770 files, 435,065,866 B; **licence "Unknown"** | Class-folder labels, no masks, no boxes (Acne 2,060 / Blackheads 1,970 / Dark Spots 2,126 / Pores 1,632 / Wrinkles 1,982). The class is **confounded with image provenance and crop scale** — "dark spots" images are stock macro close-ups, "wrinkles" are older-adult portraits. A classifier learns crop scale and stock-photo style, posts 90%+ val accuracy, and collapses on a YuNet selfie crop. **This is wrinkle v1 with a stronger shortcut.** Licence "Unknown" is an independent hard blocker for a public Space. |
| `jhirshaikh/skin-assessment-dataset` | REAL-clinical | 1,077,217,672 B, ~17,900 imgs; **CC0 claimed by an uploader merging five other people's datasets — treat as unreliable** | Has a Dark Spots / Hyperpigmentation folder (~1,057 images) sitting inside a **16-class clinical disease set** (cellulitis, herpes, impetigo, psoriasis, ringworm, scabies, skin cancer, vitiligo). Class label only, no masks. Drags clinical dermatology imagery into a non-medical cosmetic demo; the uploader's own disclaimer says "not intended for clinical diagnostic use". Would nearly fill the 1 GB Space by itself. |
| `conghaidui/unified-acne-segmentation-dataset` (AcneSeg-3K) | **PROXY-synthetic** | 1,194,749,878 B; 3,164 samples (2,214/632/318); CC BY-SA 4.0 | The only free facial-lesion binary-mask dataset the search surfaced — and it is **acne, not pigmentation**. Its own description states masks were **auto-converted from YOLO boxes, Pascal VOC XML, LabelMe polygons and YOLO OBB** into binary masks, so a large share are box-shaped and **Dice against them partly scores agreement with rectangles**. Redundant with an acne model already at its ceiling. |
| `muhammadalirhojab/melasma` | REAL-clinical | 187 imgs, 7,710,734 B; **licence Unknown** | 187 images, no labels beyond the folder name, usability 0.19. **Melasma is a diagnosis** — a model here makes a clinical claim on 187 images. |
| `ranvijaybalbir/acne-wrinkles-spots-classification` | REAL-human | 600 files, 96,691,861 B; CC0 | ~200 "spots" images, folder-level labels, no masks. Same provenance confound as `ahmedismaiil` at 1/16 the size. Clean CC0 licence is its only advantage. |
| `trainingdatapro/skin-defects-acne-redness-and-bags-under-the-eyes` | REAL-human | 267,926,468 B; **CC BY-NC-ND 4.0** | Surfaced by the "facial spots" search but has **no pigmentation/dark-spot class** (acne, redness, under-eye bags only). The **NoDerivatives** clause independently forbids training a derived model on it. |
| `https://universe.roboflow.com/wajeeha-shafique-r8p6b/face-dark-spots` | **verified:false** | claimed ~200 imgs — **unconfirmed** | Web-search snippet only; the page returns **HTTP 403** to WebFetch. Image count, class definitions, mask quality and licence are **all unconfirmed**. **Never write the "200" figure into docs as fact.** Even if real, ~200 single-annotator polygons of an ambiguous boundary is below the 1,000 human masks that got wrinkle-seg only to Dice 0.632. |
| `https://universe.roboflow.com/class-ag7ih/skin-analysis-2iseo` | **verified:false** | claimed 169 imgs — **unconfirmed** | Same: HTTP 403, unverified, and at a claimed 169 images across 5 classes, too small to matter either way. |

**The specific reason it fails.** With no mask dataset, the only route to spot segmentation is
**generating masks from a CIELAB b\*/ITA threshold we invent** — producing a Dice score that
measures fidelity to our own threshold. **That is `oily_regions` verbatim, and it would be the
third proxy-label incident. The third is the one that stops reading as a learning experience.**
The classification alternative is wrinkle v1 with a stronger shortcut.

**Infrastructure cost is emphatically not the blocker, and that is the trap.** A U-Net++ EffNet-B4
@512 spot segmenter would reuse the wrinkle notebook's recipe almost unchanged, cost ~2–3 T4-hours,
and add only **+42 MB fp16** (483.5 → ~526 MB of 1,024 MB) plus ~1–2 s on `/analyze`. It is cheap.
**There is simply nothing to point it at**, and the near-zero build cost is precisely why the
missing-labels problem must be the deciding factor rather than the build cost.

**Escalated risk unique to this feature.** Pigmented facial macules are the presentation of lentigo
maligna, and sun-exposed facial skin is where it occurs. **A wrinkle or oiliness false negative is
cosmetic; a pigmented-lesion false negative is the one output in this project with a plausible path
to real harm.** The five current models have no equivalent exposure. See §4.

**Also unearned:** any per-type label (melasma vs PIH vs solar lentigo). Separating these on RGB is
**clinically hard by mechanism**, not merely by sample size — the research noted a 2025 hyperspectral
pilot that required non-visible-spectrum imaging on ~22 vs ~10 datapoints, but **supplied no
citation, so treat it as an unverified pointer, not a fact**. A DINOv2 or U-Net++ head on RGB selfies
cannot do what non-visible-spectrum imaging was needed for. **Melasma, solar lentigo, PIH and lentigo
maligna are diagnoses, not cosmetic descriptors — "uneven tone" is the ceiling of what this project
can honestly say.**

**Fairness exposure, unmeasured:** a threshold-based or small-sample pigmentation detector will
systematically **over-fire on darker skin**, where normal tone variance and PIH prevalence are both
higher. With no tone-stratified test set, that bias would ship undetected.

**What was harvested instead:** the killa92 external eval harness (§3.5).

### 2.3 Redness / erythema / rosacea — NOT RECOMMENDED

**Searched.** `rosacea`, `erythema`, `facial redness skin`; ~45 distinct dataset records reviewed.
**Nothing on Kaggle provides clinically graded facial erythema (e.g. a CEA / IGA rosacea severity
scale) on full-face images.** No published benchmark for erythema-index-versus-clinician agreement
was found: **no benchmark verified.**

**Found, and why each fails.**

| Slug | label_type | Size / licence | Why it fails |
|---|---|---|---|
| `killa92/facial-skin-analysis-and-type-classification` | **REAL-human**, single non-clinical annotator | 4,093 jpg + 2 xlsx; Apache 2.0 | Both workbooks were downloaded and parsed directly. `Redness Severity (0-5)` is real, on **exactly 200 images** (150 train + 50 val). Measured problems: grade histogram train `{0:33,1:32,2:50,3:18,4:10,5:7}`, val `{0:19,1:12,2:10,3:5,4:4}` — **only 21 images at grade 4–5 in total (17 in train, 4 in val) and zero grade-5 in val**, so *the severe end a redness feature exists to detect cannot even be evaluated*. Redness / irritation / sensitivity correlate at ρ 0.72–0.86 and are **exactly equal on 69 of 150 train rows** — one blurred latent "inflammation" impression, not three measurements. The two sheets **do not share a schema or a join key** (128 of 150 train `Image_ID`s lack the `.jpg` the val sheet has; train carries `dark spots(0-5)` where val carries `pigmentation(0-5)`). |
| `trainingdatapro/skin-defects-acne-redness-and-bags-under-the-eyes` | REAL-human, category only | 91 files, 267,926,468 B; **CC BY-NC-ND 4.0** | Every file was listed: the redness class is **subjects 20–29 only — 10 people × 3 views (front/left/right) = 30 images**, with no severity grade. The 268 MB is 90 huge photos, not a corpus. **NoDerivatives** independently makes training and shipping a derived model wrong. |
| `shubhamgoel27/dermnet` | REAL-clinical | 1,847,748,564 B, 23 train classes; **CC BY-NC-ND 4.0** | The class tree was verified: the relevant folder is literally `Acne and Rosacea Photos`, 840 train files — **acne and rosacea are merged into a single class**, so it cannot supervise redness or rosacea separately from the acne signal already modelled at 83.45%. DermNet images are clinical close-up lesion crops, not whole faces — off-distribution for a YuNet crop. NoDerivatives. |
| `sponishflea/classification-of-skin-diseases` | REAL-human, category only | 12,511,780 B; train/rosacea = 300 files at ~8 KB each; Apache 2.0 | Best licence of the rosacea options, still unusable. The folder was listed: files come in **exact triples per source image** (`ro100_jpg.rf.<hash>` ×3, `ro10` ×3, `ro11` ×3 …), so 300 files = **~100 unique images pre-multiplied by Roboflow augmentation**. A naive random split puts augmented copies of the same photo in train and val and **manufactures a fake high accuracy** — the exact self-deception this project has been burned by twice. ~8 KB per file is also very low resolution. |
| `himanshurajput123/erythema-dataset-v2` | **verified to exist, NOT verified as usable** | 1,448,631,485 B; CC0 | **7 downloads, 7 views, usability 0.25, no subtitle, no description.** Label structure, whether the images are faces, and provenance are all unconfirmed. A 1.4 GB undescribed CC0 dump is not a foundation for a health-adjacent feature. |
| `meriemaadou/acne-et-rosacea` | **unverified** — not inspected | 97,318,028 B; **licence Unknown** | **verified:false.** Exists per the search API; rejected without deeper inspection. Licence "Unknown", usability 0.125, no description. An unknown licence is a hard stop for a deployed public demo. |

**The empirical test that killed it.** The agent ran the deciding experiment first, because the
question is empirical and cheap to settle. Self-check before anything else, so a null could not be
blamed on the maths: the hand-written sRGB→linear→XYZ(D65)→Lab conversion reproduces textbook values
exactly — pure red (255,0,0) → L 53.2, a 80.1, b 67.2; mid grey → L 53.6, a 0.0, b 0.0; white →
L 100.0, a 0.0, b 0.0. **The conversion is correct, so the null below is real and not a bug.** Then
4 skin masks × 2 indices against the human `Redness Severity (0-5)`, n=200:

| Skin mask | a\* vs redness (Spearman) | (R−G)/(R+G) vs redness |
|---|---|---|
| central box | 0.133 | 0.092 |
| chroma skin rule | 0.084 (p=0.23) | 0.062 (p=0.39) |
| permissive | 0.092 | 0.066 |
| cheek band | **0.165** (best) | 0.113 |

Gray-world white-balance correction **did not rescue it** (a\* ρ fell to −0.062). The single best
number across all eight variants, ρ = 0.165, explains **~2.7% of label variance**, and at p≈0.02
across 40 tests **does not survive Bonferroni correction** (threshold ≈0.00125). Effect size, which
matters more than the p-value: mean a\* rises from **13.20 ± 3.76 at grade 0 to only 15.41 ± 4.90
at grade 5** — about 2.2 a\* units of separation across the entire scale against ~4 units of
within-grade spread. The distributions almost completely overlap.

**The killer result: a one-feature linear predictor from a\*, leave-one-out cross-validated, gets
MAE 1.118. Always predicting the median grade gets MAE 1.100. The colour index is worse than a
constant.**

Two controls that make the null trustworthy rather than suspicious:

- **Discriminant validity** — a\* correlates ~0 with acne severity (0.048) and excessive oil
  (0.050). It is not a broken feature that correlates with nothing; **the null is specific to
  redness**, which is the honest reading.
- **Confound exposure** — `skinfrac`, the fraction of frame the detector accepted as skin (a pure
  composition / framing / skin-tone artefact with no dermatological meaning), correlated **better**
  with the redness label (ρ 0.205, p=0.004) than any redness index did. **When image composition
  beats your physics-motivated index, the index is not measuring the person.**

**Do not ship this number with a disclaimer.** It predicted worse than a constant; a disclaimer does
not fix a number that is worse than a constant.

**Melanin confound, unmeasured and unquantifiable here.** Erythema contrast in RGB falls as melanin
rises, so a redness index is expected to under-report on darker skin. This could **not** be
quantified: killa92 carries no Fitzpatrick or tone labels, and no Kaggle dataset pairs facial
erythema severity with skin tone. Stated as a **mechanism and an unquantified risk — no benchmark
verified**, no number supplied.

**Caveat on the pilot's own validity.** The agent's skin mask was **not** the project's real one —
the `oily_seg` checkpoint is not on this machine and cv2 was unavailable in that local Python, so a
chroma rule and a cheek band were substituted. A cleaner mask would remove hair/background noise,
but the dominant confounds (per-image white balance, camera pipeline, ambient colour temperature,
skin tone) are **between-image effects no mask can remove.** Re-running with the real mask is a
~1 h Kaggle job if anyone wants to close it properly. Also: n=200 means ρ=0.084 has a wide CI that
includes zero but **cannot rule out a genuinely modest ρ of ~0.2–0.3**. The defensible conclusion is
*"the effect is far too weak to build a scored feature on"* — **not** *"the effect is exactly zero"*,
and **not** *"redness is impossible"*. The LOO-MAE-worse-than-a-constant result is the sturdier half
of the evidence.

**What was harvested instead:** the `color_cast` quality check (§3.8) and the `oily_regions`
provenance correction now recorded in §1.1.

### 2.4 Enlarged pores / skin texture — NOT RECOMMENDED (no model)

**Searched.** `facial pores segmentation` and `pore detection face mask annotation` — **both queries
returned literally nothing (an empty object).** A sort-by-Hottest search for `pores` returns
`franzwagner/concrete-pores` (8,360,586,704 B, CC BY-NC 4.0), `ehsankhani/micro-ct`
(1,231,406,508 B rock micro-CT with expert porosity maps, MIT) and `mrhexin/woodmicroscopicpores`
(6,025,012 B, GPL 2) — high-quality expert-segmented porosity datasets for **materials science**.
**On Kaggle, "pores" does not resolve to human skin. That is the receipt for the claim that no
facial pore segmentation data exists.**

**Found, and why each fails.**

| Slug | label_type | Size / licence | Why it fails |
|---|---|---|---|
| `killa92/facial-skin-analysis-and-type-classification` | **REAL-human**, weak provenance | 171,615,143 B; Apache 2.0 | The **only real ordinal pore label verifiable anywhere.** The spreadsheet was downloaded and parsed rather than trusted: column F is literally `Open pores (0-5)`, 151 rows = 1 header + **150 labelled images**, verified distribution `{2:55, 3:31, 1:29, 0:20, 4:14, 5:1}` — **grade 5 has exactly one example.** Plus 50 val rows (not independently downloaded) = 200 total. Compare: the wrinkle win needed **1,000 human masks**; this is **5× smaller than ACNE04 (1,457)**, which the project already calls at its ceiling. The description says "meticulously annotated" but names no dermatologist, reports no inter-rater agreement, and gives no protocol. |
| `shijo96john/facial-skin-acne-pigmentation-pores-wrinkles` | **PROXY-synthetic** | 4,235 files, 263,518,401 B; Apache 2.0 | Has a `pores/` folder among 8 condition folders — **folder structure asserted by the description, not independently counted.** A folder label answers *"was this image filed under pores by an uploader"*, not *"how enlarged are this subject's pores"*. No severity, no mask, no localisation. The presence of a `desktop.ini` is the tell that this is a hand-assembled scrape folder, not a curated release. |
| `auraalimi/facial-skin-acne-pigmentation-pores-wrinkles` | **PROXY-synthetic** | 261,014,006 B; **CC0 — conflicting with the Apache 2.0 on the byte-identical `shijo96john` upload, so at least one licence claim is wrong** | A **byte-identical re-upload**. `shirinalimi/facial-skin-acne-pigmentation-pores-wrinkles` is a **third** identical copy (also 261,014,006 B, also CC0). **Three copies of one scrape inflate the apparent availability of facial pore data in search results. Counting distinct sources, not distinct slugs, is part of why the honest answer is "the data does not exist".** |
| `ahmedismaiil/skin-issues-version-2-dataset-balanced` | **PROXY-synthetic** | 9,770 files, 435,065,866 B; **licence "Unknown"** | The first 40 files were listed and the provenance is visibly **web-scraped before/after marketing photos and news assets** (`1-inst-natural-acne-solutions-36374-150x150`, `0_before`, a tabloid CDN asset id). **Several files are 3,082 and 3,575 bytes at 150×150 px. A facial pore is roughly 0.3–0.5 mm; at 150×150 the pore signal is not merely noisy, it is physically absent from the pixels.** Also Roboflow-processed (`.rf.<hash>` in every filename), so images are re-encoded augmented copies. |
| `drishyatomar/glowmix-merged-facial-skincare-dataset` | contents **not inspected** | 4,043,445,809 B; MIT per API | Explicitly not recommended. Given three byte-identical scrape copies already circulating, a 4 GB "merge" is most likely a union of the same proxy-labelled folders — which would leak duplicates across any split. **Contents were not verified either way; do not cite it as a pore source on the strength of its title.** |

**The specific reason it fails.** **There is no facial-pore analogue to FFHQ-Wrinkle's 1,000 masks.
The wrinkle success is not repeatable here because the input that made it possible does not exist.**
The only real ordinal labels anywhere are 200 images, one unnamed annotator, n=1 in the top class —
**usable as a validation probe, never as a training set.**

**Explicitly rejected sub-idea: mining pore statistics out of the wrinkle model's high-res feature
maps.** The wrinkle U-Net++ was supervised on **linear, elongated furrows**; pore texture is
**punctate, isotropic and high-frequency**. The network was trained to treat pore stipple as
background it must suppress. **Mining its decoder for pore signal means reading out precisely what
the objective told it to discard**, with no label to calibrate the readout against — so the output
scale would be invented. That is how `oily_regions` went wrong. A classical band-pass filter is more
transparent, cheaper, has no learned scale to fabricate, and can be explained line by line.

**The one thing the research would consider building here — and it stays out of §3.** A
deterministic band-pass "texture energy" statistic on the crop already computed: CIELAB L\*, a
DoG/Laplacian band tuned in **inter-ocular-normalised** units (pores are a fixed physical size; a
fixed pixel band would measure camera zoom), restricted to a cheek+nose ROI from the anatomy mask,
with **the wrinkle segmentation mask used inversely as an exclusion mask** so furrows do not
contaminate it, specular highlights excluded, reported as a **ratio against broadband edge energy**
for partial focus/JPEG invariance, with a **mandatory abstain path** ("insufficient image
resolution") and a percentile framing against the 1,000 FFHQ-Wrinkle images. **0 GPU-hours, ~0 MB,
~50–100 ms.** It is gated behind a **pre-registered kill criterion**: probe it against killa92's 200
`Open pores (0-5)` labels and **if ρ < 0.35, or if ρ(statistic, sharpness) > ρ(statistic, human
score), do not ship it — publish the negative result instead.**

Its headline risk is that **the statistic measures the camera, not the skin**: focus, sensor
resolution, JPEG quantisation, denoising, beauty filters, makeup (primer and foundation optically
fill pores, so a made-up face scores smooth), and lighting angle (raking light exaggerates texture,
flat frontal flash erases it). And a percentile against FFHQ **imports FFHQ's bias** — it would be a
**second FFHQ-relative scale alongside the wrinkle quartiles, and must be disclosed in the same
breath.** If built, it must **never** be called "pore severity", a "pore grade", or a 0–3/0–5 level;
it is a band-pass texture energy percentile with no learned weights. **No benchmark verified for
facial pore detection.**

### 2.5 A Fitzpatrick / skin-tone classifier — NOT RECOMMENDED

The *area* — tone and fairness — is recommended (§3.3, §3.6). **Training a classifier for it is
not.** Every labelled face-tone source found is a proxy, a lesion dataset, or 2,102 coarse images.

| Slug | label_type | Size / licence | Verdict |
|---|---|---|---|
| `adityakammati/skintone-dataset` | **REAL-human** | 75,060,804 B; exactly 2,102 files = 2,100 jpg + 2 txt; train/ = dark 490 / fair 490 / light 490; **CC BY 4.0** | The only genuinely human-labelled **face** tone dataset found. **3 coarse classes, 1,470 balanced train images**, re-uploaded from a Roboflow Universe project whose annotator qualifications and protocol are undocumented. Coarser than the 6-point Fitzpatrick scale asked for, and coarser than what ITA gives for free. Weak sanity-check set at most; **not a defensible training target.** |
| `vinitasilaparasetty/fitzpatrick-classification-by-ethnicity` | **PROXY-synthetic** | 236,566,461 B; CC BY 4.0 | **REJECT.** The dataset's own description says the labels were made by **mapping the race column onto phototype** ('I&II': White, 'III': East Asian, 'IV': Latino-Hispanic, 'V': Indian/SE Asian/Middle Eastern, 'VI': Black). That is a hand-written race-to-phototype lookup table, **not a skin measurement**. Training on it produces **a race classifier wearing a Fitzpatrick label** — the proxy trap with an ethics failure mode attached. Naming this specific proxy is the point. |
| `jaysmitomukherjee/flickr-faces-hq-skin-tones` | **PROXY-synthetic** | 47,052,740 B (JSON annotations only — **does not contain FFHQ images**); Apache 2.0 | **REJECT as ground truth**, tempting though it is because the wrinkle model already uses FFHQ. Labels are **algorithmic nearest-match scores against a hardcoded 32-entry RGB palette, with no human in the loop.** The sample record shows 19 palette colours scored between 0.0648 and 0.0809 — near-uniform, i.e. the matcher is barely discriminating. No provenance for the palette or the matcher. |
| `mobaswiralfarabi/fitzpatrick-17k-tonewise-splitted` | **REAL-human** | 1,371,956,124 B; Apache 2.0 as re-uploaded — **the original Fitzpatrick17k release is CC-BY-NC, so treat the Apache tag as unreliable and check upstream** | **REJECT: the labels are real but the images are wrong.** Fitzpatrick17k is ~16,577 **clinical** images from dermatology atlases (lesions, arms, torsos, scalps, close-up pathology), not selfies. Labels were assigned by **2–5 non-dermatologist Scale AI annotators**, ~3% left unknown on disagreement (Groh et al., 2021, ISIC workshop / CVPRW). **It does not transfer:** a model trained on lesion close-ups sees a different scale, framing, lighting and skin region than a YuNet face crop, and the tone signal is entangled with pathology-driven erythema and pigment change. Related copies verified to exist: `phanlehieu/fitzpatrick-17k-dataset-3-groups` (1,340,755,294 B), `mobaswiralfarabi/dermnet-fitzpatrick-classified` (1,848,112,572 B). **All are 1.3–1.8 GB — over the entire Space budget on their own.** |
| `vahidkermani/skin-color-in-isic` | **REAL-clinical** | 244,944,173 B; 2,000 imgs, 256×1024 4-panel composites; CC BY 4.0 | **REJECT for faces — cite rather than use.** Methodologically the most interesting item found: a human annotator drew a green rectangle on non-lesional skin to mark true skin colour, and the Monk label comes from a weakly-supervised classifier. Has a real citation (Khalkhali et al., *MST-AI: Skin Color Estimation in Skin Cancer Datasets*, Journal of Imaging, 2025). Images are dermoscopic/clinical lesion crops, **not faces**. |
| `drishyatomar/scinfitz` | REAL-clinical | **37,717,381 B per `get_dataset_info`; the search index reports 7,417,934 for the same dataset — the two API fields disagree**; MIT as tagged, **almost certainly wrong** (the description itself says to follow the originals, typically CC-BY-NC-SA) | Flagged, not recommended. Claims to merge Fitzpatrick17k + Google/Stanford SCIN into "26,000+ images", but **37 MB cannot hold 26k images** — this upload is metadata/CSV only, not imagery. SCIN upstream is genuinely interesting (crowdsourced real-world photos with **self-reported** Fitzpatrick and Monk, better provenance than annotator guesses) but is still skin-condition photos of arbitrary body sites, not selfie face crops. **SCIN's own contents were not verified by tool call.** |

**Verdict.** Training a fourth classifier to output a number **ITA gives for free**, from labels
weaker than the arithmetic, is a **net negative**. Use ITA (§3.6). And **state plainly in the docs
that Fitzpatrick17k was considered and rejected, and why** — a documented rejection is a stronger
artifact than a weak model, and it pre-empts the obvious "why didn't you use Fitzpatrick17k"
question.

---

## 3. Recommended work, prioritised

Ranked by value ÷ effort. **Nothing in this table adds more than 0.4 MB to a Space with ~510 MB
already free.** Memory is not the constraint; latency is — and none of these items are memory-gated.

| # | Item | Value | T4 GPU-h | MB added | Blocked by |
|---|---|---|---|---|---|
| 3.1 | Profile + thread-pin + `inference_mode` | Prerequisite for every latency decision in the project | 0 | 0 | — |
| 3.2 | Fix the dead confidence signals | Ships a safety field that currently cannot fire | 0 | 0 | — |
| 3.3 | Age fairness audit on the UTKFace val split | The one fairness number this project can honestly produce today | ~0.5 | 0 | 3.10 |
| 3.4 | FG-NET external age stress test | First out-of-distribution number, zero annotation cost | ~0 (CPU-viable) | 0 | — |
| 3.5 | killa92 external eval harness | First external labelled test signal for four models | 0 | 0 | — |
| 3.6 | ITA as a descriptor (no model) | Label-free, citable, explainable tone reading | 0 | 0 | anatomy-only skin mask |
| 3.7 | Plumb YuNet's 5 landmarks | Retires a `quality.py` weakness its own docstring flags, for free | 0 | 0 | — |
| 3.8 | `color_cast` 7th quality check | The colour guard the pipeline has never had | 0 | ~0 | 3.7 |
| 3.9 | Confidence calibration (temperature scaling) | Makes every threshold in the product mean something | ~0 | 4 B/ckpt | 3.10 |
| 3.10 | `samples.sort()` + split-reproduction gate | **Unblocks 3.3 and 3.9 — both are garbage without it** | 0 | 0 | — |
| 3.11 | Confound / validity heads on CelebA | Makes the five *existing* metrics more trustworthy | ~1–2 | +0.4 | linear-probe A/B; makeup gated on a confound audit |
| 3.12 | Real-world held-out selfie set (120–150) | Highest portfolio value of anything here | 0 | 0 | 2–3 weeks calendar |
| 3.13 | Square-pad the face crop | Fixes a genuine train/serve skew | 0 | 0 | **3.12 — must not ship unmeasured** |
| 3.14 | Rules-based recommendation engine | Turns raw metrics into the actual product | 0 | <0.1 | quality gate deployed + 3.9 |
| 3.15 | `skin_region` re-badge of `oily_regions` | Gives a demoted model an honest job | 0 | 0 | — |
| — | ONNX export, **wrinkle only** | Conditional | 0 | 0 (replaces `.pt`) | **3.1 must first show the segmenters dominate** |

### 3.0 What the research REFUTED — do not build these

These were plausible proposals. **The repo's own training logs and augmentation policy refute them.**
Stated without softening, because "I checked my own training logs and killed two optimisations before
implementing them" is worth more than either optimisation would have been.

**Multi-task consolidation onto a shared FROZEN backbone — NOT RECOMMENDED, on this project's own
evidence.** `notebooks/03-skin-type-classification-dinov2.ipynb` saves its full training log.
Epochs 1–10 run with the backbone frozen (line 331: `for p in model.backbone.parameters():
p.requires_grad = False`) and **top out at best val acc 0.7968**. Line 344 fires at `epoch == 10`,
the log prints *"Epoch 11: backbone unfrozen with lr=1e-5"*, and the run ends at **0.9095**.
**Fine-tuning the backbone is worth +11.27 points on `skin_type`.** (Correction 2026-12-30: this
val split held copies of training photos, so the gain may be the model memorising photos. Do not
rely on it.) A shared frozen DINOv2 with two
small heads is predicted to cost roughly that — 91% → ~80% — **to buy back 173.2 MB in a budget that
already has ~510 MB free**, while removing one ~23 GFLOP pass from a budget dominated by a
~100–160 GFLOP segmenter. **Bad trade.**
*Caveat, load-bearing:* `notebooks/01-acne-severity-classification-dinov2.ipynb` has **zero saved
cell outputs**, so acne's frozen-phase accuracy is **not verifiable from this repo**. The +11.27
figure is measured for `skin_type` only and must not be generalised to acne.
*The defensible variant, if the narrative is wanted:* **one** backbone fine-tuned **jointly** on both
tasks, two heads, alternating batches (the datasets are disjoint), summed losses — keeping the
fine-tuning that bought the 11 points while sharing the weights. But it means discarding both
existing checkpoints and retraining from stock DINOv2 (~3–4 h on Kaggle T4 ×2), acne is already at
its ceiling (83.45%, a v2 tied exactly), and task interference is real. **Frame it as an experiment
with a pre-registered rollback, never as an upgrade.**

**Horizontal-flip TTA — NOT RECOMMENDED, pre-empted by the project's own augmentation policy.**
**All five notebooks train with `A.HorizontalFlip(p=0.5)`** (nb-01/03/04 `train_tf`; nb-06
`tt=A.Compose([A.Resize(SZ,SZ), A.HorizontalFlip(0.5), ...])`). **Every model was explicitly
regularised to score a face and its mirror identically.** TTA would average two views the model was
trained to agree on — **expected gain near zero, for +100% forward cost.** On wrinkle @1024 that is
+3–7 s (total 10–17 s), flirting with the HF request timeout: absolutely not. Scale/crop TTA is
equally pre-empted (`RandomResizedCrop` 0.7–1.0 is in all three classifier `train_tf`s). If ever
revisited, the only sane form is **conditional** TTA — run it only when the *calibrated* confidence
is below threshold — which requires §3.9 to land first.

**Batching the four 224px models into one pass — NOT RECOMMENDED, category error.** Batching
amortises **one** weight matrix over many inputs. `skin_type` and `acne` are two **distinct** sets of
fine-tuned DINOv2 weights, and `age` is a different architecture entirely (VOLO-d1). **You cannot
batch across different weights.** Total CPU work is unchanged. Threading them on 2 vCPU, where each
already uses both cores, wins ~0.

**Lazy per-request model loading — NOT RECOMMENDED, strictly worse.** 16 GB RAM vs 484 MB of
weights: RAM was never the constraint. It converts a one-time ~60 s cold start into a multi-second
per-request penalty (`torch.load` off disk plus DINOv2 construction via `torch.hub` on every call).
`api.py`'s lifespan hook loading once at startup is already correct.

**int8 dynamic quantisation — conditional at best, and it inverts the usual advice here.**
`torch.ao.quantization.quantize_dynamic` covers `nn.Linear`/`LSTM` **only — it does not quantise
`nn.Conv2d`.** So it helps the two DINOv2 ViTs and VOLO-d1 and **does nothing for the two U-Net++
segmenters, which are the bottleneck.** It would cut each ViT 173.2 → ~87 MB on disk — in a budget
with 510 MB free. It also needs re-validation (int8 activations shift logits; re-run the val splits
and re-fit T). Conv int8 requires **static** quantisation with a calibration pass and per-channel
observers — significant effort, real accuracy risk, fragile through `smp`'s decoder. **Easy to spend
a day quantising, measure nothing, and wrongly conclude quantisation does not work on this hardware.**

### 3.1 Profile, thread-pin, `inference_mode`

**What.** ~20 lines: `time.perf_counter()` around each of the five model blocks in `analyze()`, plus
face-detect and preprocess, returned under a `_timings_ms` key and summarised in `/health`. Then
`ENV OMP_NUM_THREADS=2` in `deploy/Dockerfile`, `torch.set_num_threads(2)` in
`SkinAnalyzer.__init__`, and swap `@torch.no_grad()` → `@torch.inference_mode()`.

**Why.** `serve/analyzer.py` has **no timing instrumentation at all**, so every latency claim —
including every one in this document — is currently unmeasured. And nothing in `serve/` or
`deploy/Dockerfile` sets thread counts (confirmed by grep), so torch reads the **host** core count
inside a 2-vCPU cgroup and oversubscribes.

**Effort.** ~1 hour. **0 T4-hours. 0 MB.** Accuracy cost is **exactly zero** — thread count changes
only reduction order. **Safe, no re-validation.**

**Structural prior it should confirm (not a measurement):** U-Net++ compute scales with pixel count
and 1024² = 4 × 512². The project's own before/after — **4.5 s → 7–10 s when wrinkle moved
512→1024** — implies **wrinkle alone is roughly 3–7 s, the single dominant term.** Confirm it; do not
quote it.

**Risks.** Adding `_timings_ms` to the public `/analyze` response slightly changes the API contract.
If the Flutter client validates response shape, coordinate the change.

**Honesty caveats.** Do not quote a speedup to anyone before this lands. **No benchmark verified**
for ONNX Runtime or int8 speedups on this stack — "expect a speedup" means an expectation to be
measured, not a cited result.

### 3.2 Fix the dead confidence signals

**What.** Three fixes.
(a) Replace the wrinkle `low_confidence` computation — **provably always `False`**
(`analyzer.py:398`; both branches yield conf ≥ 0.5) — with **distance from the coverage value to the
nearest quartile threshold** `[0.003174, 0.005397, 0.008198]`, which are stored in the checkpoint.
(b) Derive a real per-request age uncertainty from the 101-bin softmax the model already produces:
`std = sqrt(Σ pᵢ(i−μ)²)` plus an 80% interval from the CDF, then calibrate that interval on val by
scaling T until it contains the truth 80% of the time. ~8 lines.
(c) Move the hardcoded `mae_years` out of the per-user age payload into a model-metadata block.

**Why.** A user currently cannot tell a confident prediction from a guess on any of the five outputs.
The wrinkle flag is decoration; the age field is a val-split aggregate presented as that person's
error bar. Fix (a) is not cosmetic — **a face at coverage 0.00539 sits on a bucket boundary and is
genuinely a coin flip between grades, and the current code reports high confidence for it.** Per-pixel
logit temperature would be the wrong tool: it would calibrate **pixels against GT masks**, not the
**severity number the API actually returns.** This directly addresses the quartile-bucketing weakness
instead of papering over it.

**Effort.** ~20 lines total. **0 T4-hours, 0 MB.**

**Honesty caveat.** The always-`False` claim is a **proof from the two branches at
`analyzer.py:398`**, not an observation from the running Space. **Confirm with one live request
before writing it up as a fixed bug.**

### 3.3 Age fairness audit — the highest-leverage measurement available today

**What.** Re-derive the age model's exact held-out split, run the deployed
`age_volo_mivolo_final.pt` over it, and report **MAE grouped by the UTKFace race attribute, with n
and a bootstrap 95% CI per group, plus the max−min gap.** Not a pass/fail "fair" verdict.

**Dataset.** `jangedoo/utkface-new` — **REAL-human labels** — 347,342,542 B total, licence string
"Data files © Original Authors" (**note: that is not an actual grant; treat commercial use as
unresolved**). Already the age model's training set and already attached as a Kaggle input.

**Why this is possible at zero data cost.** The API file listing returns real paths of the form
`UTKFace/{age}_{gender}_{race}_{timestamp}.jpg.chip.jpg` — verified examples:
`UTKFace/100_0_0_20170112213500903.jpg.chip.jpg`, `UTKFace/100_1_2_20170105174847679.jpg.chip.jpg`.
The project already documents this format at `docs/04-age-estimation.md:52`. **The fairness attribute
was sitting in the filenames of the training set the whole time and the loader threw it away — it
parses age only.** And the split is exactly reproducible:
`notebooks/04-age-estimation-v2-mivolo.ipynb` line 170 is `random.seed(42)` immediately followed by
`random.shuffle(samples)`, then `n_val = max(50, int(len(samples)*0.15))`, `val_s = samples[:n_val]`
— **a fixed 3,556-image holdout** from 23,708. Nothing to download, nothing to train.

**Approach.** New `notebooks/07-fairness-audit.ipynb` from the nb-04 template. **Add `samples.sort()`
before `random.seed(42)`** (§3.10) — the pre-shuffle order comes from `os.walk` and is only stable on
an identical mount. **Gate the entire audit on reproducing the published overall MAE of 4.23 y before
reading any per-group number. If it does not reproduce, the split is wrong and every group number is
garbage — discard them.**

**Effort.** **~0.5 T4-hours**, most of it session startup — 3,556 forward passes of VOLO-d1 @224 is a
few minutes of compute, and **it will run on Kaggle CPU if T4 quota is tight**. **0 MB added** — the
output is a table in `docs/` and the README.

**Risks.**
- **UTKFace race is not skin tone.** Field 3 is an **annotator-assigned race category**
  (0=White, 1=Black, 2=Asian, 3=Indian, 4=Others). This is a demographic-group audit; calling it a
  per-tone audit would be a fresh proxy-label error.
- **"Others" is internally heterogeneous** and must be reported separately or excluded — **never
  merged into another group.**
- **The provenance of the race labels themselves is not independently verified.** The field was
  confirmed to *exist* in real filenames via the API; **how it was assigned, and its accuracy, were
  not.** Say "the dataset's own race attribute", not "ground truth".
- **Small and imbalanced per-group n** on a 3,556-image split. Bare per-group MAEs will look decisive
  and will not be. **If CIs overlap, say the audit is underpowered for that group rather than
  declaring a gap.**
- **Confounded audit.** UTKFace age labels are themselves noisy and partly estimated, and label noise
  is not guaranteed uniform across groups. **A per-group MAE gap may reflect per-group label noise
  rather than model bias.** State this in the result; do not let a reader discover it.

**Honesty caveats that must ship with it.**
- **Do not claim the models are "fair", "unbiased", or "validated across skin tones".** The strongest
  true statement is: *"age model MAE broken down by the UTKFace race attribute, on UTKFace's own
  held-out split, with n and CI per group."* **Every qualifier is load-bearing.**
- **The other four models cannot be audited for accuracy-by-tone at all.** ACNE04, Oily-Dry-Normal,
  CelebAMask-HQ and FFHQ-Wrinkle carry **no tone or race attribute in any form.**
- Publishing a per-group table invites the reading that fairness is now handled. It has measured
  **one model on one dataset's own val split.** Every weakness in §1.3 still stands.
- **If the audit shows no significant gap, publish that too**, with the CIs that make it a real
  finding rather than a null nobody powered for. **Do not quietly drop it because the answer was
  boring.**

### 3.4 FG-NET external age stress test — the cheapest credible external check

**What.** Run the deployed age checkpoint over `aiolapo/fgnet-dataset` — **REAL-human** (real
chronological ages from documented personal photo archives, encoded in the FG-NET filename
convention), **46,221,945 B, 3,006 files = 1,002 jpg + 1,002 `.pts` + 1,002 `.dat`, licence MIT**,
never used anywhere in this project.

**Why.** It gives the project its **first out-of-distribution number for zero annotation cost.** One
Kaggle notebook; no GPU strictly needed at n=1,002.

**Effort.** ~10 minutes. **~0 T4-hours, 0 MB.**

**Honesty caveats.** **FG-NET is scanned personal photographs, heavily skewed toward children, many
grayscale and low-resolution. The MAE will be substantially worse than 4.23 y and it is NOT the same
measurement.** Label it a **distribution-shift stress test**, never "true accuracy", and **never
place it beside the UTKFace number as though the two were comparable.** **No benchmark verified** for
what MAE to expect on FG-NET with this architecture — do not supply one.

**Also considered, prefer FG-NET:** `abhikjha/appa-real-face-cropped` — REAL-human, but **label
semantics unverified in this mirror** — 239,508,859 B, 7,591 jpg + 1 CSV with **exactly 2 columns**,
licence literally **"Unknown"**. Files are flattened and renumbered
(`final_files/final_files/000000.jpg …`), so **the original APPA-REAL train/val/test split is not
preserved**, and whether the single integer column holds real or apparent age is **unverified** — the
apparent-age rater distribution that makes APPA-REAL scientifically interesting is probably absent.
**Do not put this on a public page without reading the CSV header yourself first.**

### 3.5 killa92 external eval harness — the project's first external labelled test signal

**What.** No training. Run the existing `/analyze` pipeline over the **200 human-graded images** in
`killa92/facial-skin-analysis-and-type-classification` — **REAL-human, single unnamed non-clinical
annotator**, 171,615,143 B, 4,093 jpg + 2 xlsx, **Apache 2.0** — align the outputs to the 0–5 human
scale by rank correlation, and report **Spearman ρ, exact / within-1 agreement, and a reliability
diagram (ECE) per model.**

**Why.** Those 200 images grade acne severity, forehead wrinkles, excessive oil, redness, open pores
**and** dark spots on one 0–5 scale, **from a source none of the five deployed models trained on.**
It is the closest thing to an external test set available for free and it attacks the two loudest
open weaknesses at once (no real-world labelled test set; uncalibrated confidences). *"I stopped
adding models and built the eval set that told me which of mine to trust"* is a stronger senior signal
than a sixth head.

**Effort.** **0 T4-hours** — CPU inference only, no Kaggle quota consumed. ~2–4 hours engineering:
165 MB download, parse two `.xlsx`, YuNet-crop, batch the existing path, compute ρ + within-1 + ECE.
**0 MB added** — artefacts are a notebook and a results table in `docs/`.

**Risks / honesty caveats.**
- **Never describe killa92 as a dark-circle, pore, pigmentation or redness dataset.** It is a
  4,093-image skin-type dataset of which **exactly 200 images carry any severity annotation.**
  Reporting "4,093" would be precisely the inflated-number error this project has committed to not
  repeating.
- **Never call the grader a dermatologist, clinical, or expert.** The dataset's own provenance field
  says "Roboflow & manual labelling". Unnamed, unqualified, no protocol, **no inter-rater agreement
  data.**
- The two workbooks **do not share a schema or a join key** (§2.3) — reconcile them explicitly rather
  than assuming a merge works.
- Images are **stretch-resized to 640×640**, distorting aspect ratio — which matters for a pipeline
  trained on square aligned crops.
- **Report confidence intervals, never bare percentages**, at n=200.
- The labelled subset skews toward the dataset's own `oily_` folder, so it is **not representative of
  the general population.**
- **Exclude `oily_regions` from this evaluation.** Scoring a proxy-labelled model against humans
  produces a number nobody should cite.
- A weak correlation on any model could mean the model is bad **or** the labels are noisy, and at
  n=200 **you cannot separate those.** Report a failed probe as *"did not correlate with a small,
  weakly-provenanced label set"*, not as *"the model does not work"*.

### 3.6 ITA as a descriptor — a measurement, not a model

**What.** Compute the Individual Typology Angle in CIELab over the skin pixels of the existing YuNet
crop: convert to CIELab (`cv2.COLOR_RGB2LAB`, rescale L to 0–100 and a/b to −128…127), mask to skin
using the **anatomy-only region mask `oily_regions` is being reduced to**, drop specular highlights
and shadow (trim the top and bottom deciles of L), take the median L\* and b\*, then
`ITA = arctan((L*−50)/b*) · 180/π`. **Ship continuous degrees.**

**Why.** Every user gets a stable, explainable, label-free tone reading that costs nothing to compute
and can gate downstream advice; and the four non-age models' **predictions** can be stratified by it.
`oily_regions`' demotion becomes its reuse — **it stops making a fake oil claim and starts doing an
honest job.** Reuse is total: the YuNet crop from `serve/analyzer.py::_detect_and_crop_face` supplies
the exact pixels every model sees, and `serve/quality.py`'s existing brightness gate is what should
suppress an ITA reading on a badly-lit upload.

**Source.** Chardon's definition — an angle in the CIELab (L\*, b\*) plane with **origin fixed at
L\* = 50** — is confirmed in the npj Digital Medicine 2025 review *"Beyond Fitzpatrick: automated
AI-based skin tone analysis in dermatological patients"* (`s41746-025-01770-4`). **Literature, not a
dataset.**

**Effort.** **0 GPU-hours** — pure numpy/OpenCV, no model, no training, no labels. Difficulty is
entirely in the skin-pixel masking and highlight/shadow rejection, not the arithmetic. **~5 KB of
code, 0 MB of weights** (Space stays ~483.5 MB of 1,024 MB). **~50–100 ms** against a 7–10 s
`/analyze`.

**Evaluation.** None of the ML kind — it is deterministic arithmetic. The only honest check is
self-consistency: run it over the UTKFace val split and show the ITA distribution separates the race
groups monotonically. **That is a sanity check, not an accuracy claim.**

**Risks.**
- **ITA is measured on the uploaded photograph.** It is confounded by illumination, white balance,
  camera pipeline and makeup. Without a colour reference card it estimates **apparent tone in that
  photograph, not constitutive pigmentation.** Two photos of the same person under different lights
  give different ITA. (§3.8's colour-cast gate is the mitigation.)
- **Scope creep back into a classifier.** The temptation once ITA ships is to distil it for speed.
  **There is no speed problem — it is arithmetic** — and doing so would replace a transparent citable
  computation with an opaque one.

**Honesty caveats.**
- **Never call an ITA output a "Fitzpatrick type".** The npj review is explicit that the two are
  **non-equivalent systems** — Fitzpatrick encodes sun reactivity and burn history (originally a
  questionnaire), ITA encodes measured pigmentation. Ship it as **"estimated skin tone (ITA°),
  uncalibrated, from image"**.
- **Do not invent ITA bin boundaries.** If buckets are used at all, copy the thresholds **verbatim
  from a named cited paper and put that citation in the code comment next to the constants.** The
  specific threshold values were **not verified** in this research. **If no source is at hand, ship
  continuous degrees with no buckets at all.**
- **No benchmark verified** for ITA-vs-dermatologist agreement, ITA-vs-Fitzpatrick concordance, or
  any face-tone classification accuracy. Do not state one.
- **Do not claim any per-tone accuracy for `acne`, `skin_type`, `oily_regions` or `wrinkle`.** Their
  training sets have no tone attribute and **no amount of post-hoc ITA stratification creates one.** A
  prediction-distribution shift by ITA bucket must be reported as *"output distribution varies with
  measured tone — cause unknown, could be model bias or a real population difference"*, **never as an
  accuracy gap.** That would be the wrinkle-v1 / `oily_regions` proxy mistake for a third time.
- **Do not present per-user tone as a reliability guarantee** ("your results are 90% accurate for your
  skin tone"). Any audit here is a dataset-level aggregate on one model; it says nothing about an
  individual upload.
- Use ITA **to detect a gap, never to certify its absence.**

### 3.7 Plumb YuNet's five landmarks (harvested from the dark-circles rejection)

**What.** In `serve/analyzer.py::_detect_and_crop_face`, **keep `f[4:14]` instead of discarding it** —
the code currently does `f = max(faces, ...)` and then reads only `f[0:4]`. Return the 5 landmarks
(right eye, left eye, nose, right/left mouth corner) alongside the crop, rescaled by `1/scale` into
original-image coordinates exactly as the box already is. Then in `serve/quality.py`, replace the
aspect-ratio frontality heuristic with real geometry:
`roll = atan2(leftEye.y − rightEye.y, leftEye.x − rightEye.x)` in degrees, and a yaw proxy
`= |nose.x − eyeMidpoint.x| / inter-ocular distance`. Optionally expose inter-ocular distance as a
proper face-scale / "too far away" check, replacing the box-size proxy.

**Why.** **YuNet already computes these five landmarks on every single `/analyze` call today and the
code throws them away one line later.** This is exactly why `serve/quality.py` documents its own
frontality check as *"APPROXIMATE … we have no landmarks, so there is no eye line and no true angle"*
and notes it *"cannot separate yaw from pitch from roll, it understates real yaw (a 30° turn reads
~23°)"*. Plumbing them through retires a weakness the file itself flags.

**Effort.** ~1–2 hours, CPU only, no Kaggle quota, no training. **Difficulty low — it is deleting a
discard, not adding a capability.** **0 MB** (the ONNX is already in the repo and already loaded).
**0 ms** added latency: the landmarks are already computed inside the existing `detect()` call.
Working pilot implementations (landmark extraction, ROI construction, roll/yaw, ITA, Spearman) exist
at
`C:\Users\LENOVO\AppData\Local\Temp\claude\c--skin-analyser\c214133d-0df1-4a4d-b97d-da97bc4ca67a\scratchpad\pilot3.py`
and can be lifted directly.

**Honesty caveat.** Describe the improvement precisely: **roll becomes exact** (measured from the eye
line), **yaw remains an approximation** (a nose-offset proxy), and **pitch is still not measured.**
**Do not let "we added landmarks" become "we added head-pose estimation."** And do **not** present the
dark-circle ITA/luminance-delta idea as a feature that was descoped — **it was implemented, evaluated
against human labels, and failed. That is the finding** (§2.1).

### 3.8 `color_cast` — a seventh image-quality check (harvested from the redness rejection)

**What.** Estimate the illuminant from the face-crop skin region (gray-world / shades-of-grey),
express deviation from neutral as a scalar, ramp it through `quality.py`'s existing
`_ramp`/`_clamp01`/`_check` helpers so it returns the same `{id, pass, score, value, hint}` shape, and
slot it into `CHECK_IDS` with `MIN_PASSING_CHECKS` raised **4-of-6 → 5-of-7**.

**Why.** `quality.py` runs exactly six checks and **none of them measure colour** — `exposure` is
mean luminance plus a clipped-pixel fraction only. **So the pipeline currently cannot tell a warm
tungsten selfie from a cool daylight one, and every colour-dependent claim the product makes is
unguarded** — including ITA (§3.6). This is the honest engineering artifact of the redness
investigation: *"I tried to build redness, measured that I could not do it responsibly, and shipped
the guardrail instead."*

**Effort.** **0 GPU-hours** — a few dozen lines of numpy against `cv2`/`numpy`, already imported by
`quality.py`. **~0 MB** (Space stays ~483.5 MB). **~2–5 ms** on a 7–10 s `/analyze` — not measurable
next to the 1024px segmenter. Half a day including a threshold-calibration pass over real uploads and
unit tests for the never-raises contract.

**Risks.** Threshold calibration needs real uploads, and this project's standing weakness is that no
real-world set exists. **Set the thresholds deliberately permissive — warn, never hard-fail** — so an
uncalibrated rule cannot start rejecting legitimate photos. That follows `quality.py`'s own stated
philosophy that a checker which breaks the endpoint is worse than no checker.

**Honesty caveats.** Describe it as measuring the **photo**, not the face. **It detects that the
illuminant deviates from neutral. It does not detect skin tone, health, or condition, and must never
be presented as doing so.** And it must not be described as a redness feature in any form — see
§2.3 for what a redness readout would have to disclose, and why it is not being shipped.

### 3.9 Confidence calibration (temperature scaling)

**What.** One scalar T per classifier, fitted on the **existing** val splits. No new data, no
retraining, no GPU beyond one inference pass.

**Approach.**
1. Add a **Cell 7** to nb-01 and nb-03: reload the best checkpoint, run the existing seeded val split,
   dump `(logits, labels, paths)` to a `.npz` (a few hundred KB). **This artefact does not exist
   today — nothing but scalar accuracy survives training.**
2. Apply the §3.10 sort fix, then **re-report the val metric in the same cell and assert it matches
   the published number** (0.9095 / 0.8345 / 4.23 / 0.6319). If it does not match, **stop** — the
   split moved.
3. Fit T by LBFGS on NLL of `softmax(z/T)` — 10–50 iterations, CPU, under a second.
4. Report **ECE and NLL before and after, plus a reliability diagram.**
5. Ship T as a float **inside the checkpoint dict** — exactly the pattern `severity_thresholds`
   already uses at `analyzer.py:219` — and divide logits by it in `_classify`. ~5 lines. That
   checkpoint value is now validated before use (`analyzer.py:378-382` falls back to
   `_DEFAULT_WRINKLE_THRESHOLDS` on a malformed value), so a shipped `T` must follow the same
   validate-then-fallback pattern.
6. Replace the hardcoded `conf < 0.5` — which means different things at 3 classes (chance 0.33) and 4
   classes (chance 0.25) — with a **per-task threshold read off the calibrated reliability curve.**

**Calibration-set sizes.** `skin_type` **n=630** (derived from two independent exact integer ratios in
nb-03's saved log: 0.4857×630 = 306 and 0.9095×630 = 573). `acne` **n≈290 — inferred** by solving
0.83448 for an integer ratio (242/290); **nb-01 saved no outputs, so this is not read from anywhere.**
`wrinkle` **n=200** (documented at `docs/06-wrinkle-segmentation.md:76`, "800 train / 200 val").
`age` **n≈4,700**.

**Effort.** **~0 T4-hours** (one forward pass per val split, minutes; the LBFGS fit is under a second
on CPU). **4 bytes per checkpoint.** ~1 day including reliability diagrams, the wrinkle
boundary-distance confidence (§3.2a) and the age interval (§3.2b).

**Risks.**
- **Calibrating on a contaminated set.** The `os.listdir`-before-seeded-shuffle pattern means the
  regenerated split may not be the one the model was validated on, and **part of it may have been in
  train** — which would fit T on training data and produce **over-confident calibration, worse than
  none, and silently so.** §3.10 is the mitigation and it is mandatory.
- **`acne` n≈290 across 4 classes:** T is one parameter so it fits, but **15-bin ECE on 290 points is
  mostly noise. Use 10 bins and bootstrap a CI. Do not publish an ECE improvement without one.**
- **Exclude `oily_regions` entirely.** Calibrating a model whose labels are an invented geometric rule
  produces a **well-calibrated estimate of fidelity to that rule** — a more convincing-looking version
  of the same proxy-label mistake.

**Honesty caveat.** **Temperature scaling does not make the model more accurate.** Dividing logits by
a positive scalar leaves argmax unchanged — **accuracy is bit-identical before and after, by
construction.** Claim only *"better-calibrated confidence (ECE X → Y)"*. Anyone who reads it as an
accuracy gain has been misled. That invariance is also why this is safe and needs no re-validation of
the headline metrics.

### 3.10 `samples.sort()` and the split-reproduction gate — do this before 3.3 and 3.9

**What.** In `notebooks/01`, `03` and `04`, insert `samples.sort()` **immediately before** the seeded
shuffle, and in the same cell **re-report the val metric and assert it matches the published number.**

**Why.** All of them do `random.seed(42); random.shuffle(samples)` — good — but build `samples` from
**unsorted** `os.listdir` / `os.walk` (nb-03 lines 105/112 `collect_images`; nb-01 the same; nb-04
`os.listdir(utk_root)`). **Directory order is filesystem order and is not contractually stable.**
Without the sort, the "val split" you regenerate may not be the one the model was validated on.

**Effort.** One line per notebook. **0 T4-hours, 0 MB.**

**This is the single highest-leverage line in the roadmap:** it is the precondition for the fairness
audit (§3.3) and the calibration set (§3.9), and **both produce confidently wrong numbers without
it.** Because the fix itself may move the split, the assertion is not optional.

### 3.11 Confound / validity heads over the existing DINOv2 backbone — CONDITIONAL

**What.** Multi-label binary classification over a **frozen, cached** feature set. **Not a new
model.** Ship five heads:

| Head | CelebA attribute(s) | Note |
|---|---|---|
| `glasses` | `Eyeglasses` | occludes the under-eye region where wrinkle coverage concentrates |
| `facial_hair` | `No_Beard` (inverted), `Goatee`, `Mustache`, `Sideburns`, `5_o_Clock_Shadow` | **five labels, not one** — the strongest and least-confounded part of the proposal; train all five as separate logits, expose one derived flag plus the coverage-relevant sub-type |
| `hat` | `Wearing_Hat` | forehead occlusion — the wrinkle model's most informative region |
| `blurry` | `Blurry` | used to **validate and re-threshold `quality.py`'s hand-tuned Laplacian check**, not shown to users |
| `makeup` | `Heavy_Makeup` + `Wearing_Lipstick` | **ships only if it clears the gender-confound audit below** |

**CUT, and state the actual reason — not "deferred for time":** **general occlusion** (hand, hair,
mask, object over skin) has **no verified labelled source anywhere** — the search returned only
COVID face-mask datasets, the wrong occlusion type entirely, and WIDER FACE, which is detection-only.
**Screen-recapture** has exactly one verified source and it does not fit free infrastructure (below).

**Dataset.** `jessicali9530/celeba-dataset` — **REAL-human** (crowd-annotated) — **202,603 files =
202,599 jpg (1,409,859,160 B) + 4 csv (43,072,761 B)**, total 1,452,931,921 B. Licence: the API
returns *"Other (specified in description)"* and the description states the data is **"available for
non-commercial research purposes only"** — **not permissive; fine for a research demo and portfolio,
must be stated on the public Space, and it forecloses commercial use of this head.** Use the dataset's
own split: train 1–162,770 / val 162,771–182,637 / test 182,638–202,599.

**Provenance of the attribute names — read this before writing the notebook.** Kaggle's API does
**not** expose the 40 attribute names (the file-summary endpoint returns column *type* counts only,
and fetching the Kaggle page returned nothing). The names came from the **TensorFlow Datasets catalog
page** (`https://www.tensorflow.org/datasets/catalog/celeb_a`), corroborated by Kaggle's own column
arithmetic — `list_attr` (1 str + 40 int) + `list_bbox` (1 + 4) + `list_eval_partition` (1 + 1) +
`list_landmarks_align` (1 + 10) = **4 String + 55 Integer = 59 columns**, exactly what the API
reports — and by matching example count (202,599) and resolution (218×178). **Re-verify in the
notebook's first cell by printing the header of `list_attr_celeba.csv` and cite that output, not this
document.**

**Architecture — the whole point is that this adds no backbone.** Stage 1: run the **already-served**
`skin_type` DINOv2 ViT-B/14 in eval/no-grad over CelebA at 224 and **cache the 768-d CLS features
once** — 202,599 × 768 fp16 = **311 MB**, saved as a Kaggle dataset output so every later experiment
is free. Stage 2: train an MLP head 768 → 256 → N on the cached features — **198,656 params = 0.40 MB
fp16**. Loss: per-attribute `BCEWithLogitsLoss` with `pos_weight` from the train-split positive rate
(these attributes are heavily imbalanced). Serving: `analyzer.py`'s `DINOv2Classifier.forward` is
literally `self.classifier(self.backbone(x))`, so splitting it into `feats = self.backbone(x)` plus a
second tiny head costs **one extra matmul — zero extra backbone passes, zero extra image decode.**

**The one real technical risk, and how to kill it in 20 minutes.** **The served backbones are
FINE-TUNED, not frozen** — both nb-01 and nb-03 use a two-phase schedule that unfreezes
(`p.requires_grad = True`, `{'params': model.backbone.parameters(), 'lr': 1e-5}`). Fine-tuning on
3-class skin type **may have washed out glasses/beard information**. **Do not assume — measure.** The
first experiment is a **linear probe** (768 → N, no hidden layer) on 20K cached features from the
`skin_type` backbone, head-to-head against the same probe on **vanilla DINOv2** features. Within ~2
AUC points → use it and pay nothing. If it collapsed → fall back to a separate **MobileNetV3-Small or
EfficientNet-B0 @224 (~5–10 MB fp16, +150–300 ms CPU)** rather than adding a third 173 MB ViT.

**MANDATORY gender-confound audit before any makeup head ships.** In CelebA, `Heavy_Makeup` and
`Wearing_Lipstick` are entangled with `Male`, and `No_Beard` is near-deterministic given `Male`. **A
naive head learns "female → makeup" and then reports "heavy makeup detected" on a bare-faced woman
and "no makeup" on a made-up man.** Because `Male` is itself one of the 40 labels, this is measurable
for free from the cached features: (1) report AUC for `Heavy_Makeup` **separately within `Male=+1` and
within `Male=−1`**; (2) report the AUC of a **`Male`-only baseline predictor** on `Heavy_Makeup`.
**If the within-subgroup AUCs are not clearly above the `Male`-only baseline, the head is a gender
classifier wearing a makeup label — do not ship it, and say so in the docs.** Run the same subgroup
check on `facial_hair`; there the entanglement is **causal** rather than spurious, so a lower
within-female AUC is acceptable — **but report it rather than hiding it in a pooled number.** **This
correlation was NOT measured by the research: it is a gate to run, not a finding.**

**Metrics.** Per-attribute ROC-AUC and average precision on CelebA's own test split
(182,638–202,599), balanced accuracy at the deployed threshold, plus the subgroup breakdown.
**Choose thresholds for HIGH PRECISION, not balanced F1** — a false "you are wearing makeup" is more
damaging to trust than a missed one, and the whole feature exists to increase trust. Report
positive-class prevalence next to every number. Also report one number that is not about the head at
all: **agreement between the learned `Blurry` head and `quality.py`'s existing sharpness pass/fail on
the CelebA test split — the first real-labelled evidence for or against a threshold that is currently
pure hand-tuning.**

**Effort.** **~1–2 T4-hours total**, and most of it is not GPU work — JPEG decode of 200K small files
dominates feature extraction (budget 30–60 min wall clock); head training on cached features is
minutes, fast enough that the confound audit, threshold sweep and calibration can all be swept in one
session. **One Kaggle session**, comfortably inside the 9 h limit. **This is the cheapest item on the
roadmap by a wide margin.** **+0.4 MB** to the Space (483.5 → ~484 MB), or +5–10 MB on the
separate-backbone fallback. **~0 ms** serving latency in the reuse path.

**Rejected sources for the cut detectors, so nobody relitigates them.**

| Slug | label_type | Size / licence | Why cut |
|---|---|---|---|
| `attentionlayer241/celeba-spoof-for-face-antispoofing` | REAL-human | **77,246,082,883 B (~77 GB) across 1,123,166 files**; **licence "Unknown"** on CelebA-derived data that is itself non-commercial | The **only** verified source that would support a screen-recapture detector, and **that is why the detector is cut.** 77 GB / 1.12 M files does not fit a free Kaggle notebook (9 h session limit, mount overhead on a million small files) and would consume the entire remaining T4 quota for one detector against a rare failure mode. A near-duplicate `mabdullahsajid/celeba-spoofing` (77,214,634,060 B) is labelled **CC0 — almost certainly wrong for CelebA-derived imagery, a reason to distrust it, not to prefer it.** If recapture ever matters, the cheap honest substitute is a **classical moiré/FFT periodicity check in `quality.py` with no learned model at all.** |
| `trainingdatapro/celeba-spoof-dataset` | REAL-human | 351,315,583 B; 39 files; CC BY-NC-ND 4.0 | **REJECTED.** Looked like a tractable alternative; it is a **19-person teaser** for a commercial dataset, and despite the name its own content description lists only "photo (selfie)" and "video (real video)". **It contains only genuine faces — no spoof positives at all**, so it cannot train a recapture detector even in principle. |
| `tapakah68/makeup-detection-dataset` | REAL-human | 53 files = 52 jpg + 1 csv, 25,844,607 B; CC BY-NC-ND 4.0 | **REJECTED — do not use.** On paper the best find in the whole search: **the same people photographed with and without makeup**, a genuinely paired causal label CelebA cannot give. In reality **52 images (~26 pairs)**, a commercial teaser whose own description says *"This is just an example of the data. Leave a request … to buy the dataset."* 26 pairs cannot train or even validate anything, and the **ND clause** is a live question for training on it. Worth remembering only as the shape of the ideal makeup dataset. |
| `sajkazmi/worlds-first-horrible-faces-images-dataset` | **PROXY-synthetic** | 2,654,776,462 B; CC BY 4.0 per search API — **questionable, since the underlying CelebA imagery is non-commercial-only** | **Explicitly NOT recommended.** It is **synthetic makeup digitally applied to CelebA faces** — precisely the proxy-label pattern that already burned this project twice. A model trained on it learns the **rendering artefacts of the makeup-application pipeline**, not real cosmetics, and would then report high confidence on faces wearing actual foundation. **Given this project's history this is a hard no, not a fallback.** |

**Honesty caveats.**
- **These are CelebA-attribute detectors, not clinical confound assessors.** Say *"this photo appears
  to show eyeglasses"* — **never** *"your wrinkle score has been corrected for eyeglasses."* The head
  detects a confounder's **presence**; it does **not** quantify or remove its effect.
- **The causal claims motivating the feature — that a beard inflates the wrinkle model, that
  foundation suppresses the acne grade — are PLAUSIBLE MECHANISMS, not measured effects.** They were
  **not** measured and no source was verified for them. Either measure the effect (e.g. wrinkle
  severity distribution conditioned on the beard head over held-out faces) before asserting it, or
  **phrase every warning as "may affect" and label it a hypothesis in the docs.**
- **NO BENCHMARK VERIFIED for CelebA attribute classification.** No citable published accuracy or AUC
  was found for `Eyeglasses`, `No_Beard`, `Heavy_Makeup` or any other attribute. **Do not write
  "published results are ~99% on Eyeglasses" or any variant.** Report only this project's own measured
  numbers, with the split boundaries named.
- **CelebA labels are crowd-annotated, not clinical or expert.** They are real human labels — a
  genuine improvement over the wrinkle-v1 and `oily_regions` proxies — **but they are noisy, and no
  citable noise rate exists.** Do not characterise them as clean; do not claim a label-error
  percentage.
- **Domain gap, and it runs the wrong way.** CelebA aligned crops are **218×178 celebrity press photos
  at ~4–11 KB of JPEG** (verified: `000001.jpg` = 11,440 B, `000003.jpg` = 4,253 B) — **below the
  224px model input, so every training image is upsampled**, while real inputs are high-resolution
  phone selfies. Compression artefacts and a red-carpet distribution (professional glam makeup, studio
  lighting) do not match a bathroom-mirror selfie. **Coarse attributes (glasses, hat, beard) should
  transfer; makeup is exactly the attribute most likely not to.**
- **Any makeup head's headline AUC MUST be reported alongside the within-`Male` and within-`Female`
  AUCs and the `Male`-only baseline.** A pooled AUC on this attribute is close to meaningless.
- **CelebA-test AUC is an in-distribution number.** This candidate **does not** fix the "no real-world
  labelled test set" weakness — it adds a sixth model whose only metric is again a dataset's own split.
- **If the head reuses the fine-tuned `skin_type` backbone, the two are statistically coupled.** A
  confounder that shifts the `skin_type` features also shifts the confound head's input. **Do not
  describe the confound head as an "independent" check on `skin_type`.**
- **A confound detector that is itself wrong is worse than none.** A false "makeup detected" teaches
  users to distrust correct results; a missed beard leaves the inflation silently in place. **Suppress
  a warning when the head is near its decision boundary** rather than surfacing every marginal call.

### 3.12 Real-world held-out selfie test set — the highest-portfolio-value item

**What.** A consented, blinded, frozen collection of **120–150 selfies**. `verified:false` and stated
plainly: **this set does not exist and is being proposed, not cited.**

**Why.** Every metric this project publishes is a dataset's own val split. This is the only item that
changes that.

**Size justification, not a round number.** For a top-1-acceptable rate near p=0.8, **n=150 gives a
95% CI of ±6.4 pp** (`1.96·√(0.8·0.2/150)`); **n=120 gives ±7.2 pp.** Enough to separate "works" from
"doesn't". **Not enough to defend a one-point claim — say so.**

**Sourcing.** 25–40 people × 3–4 photos, deliberately varied lighting (window daylight / indoor
tungsten / phone flash), phone front camera at arm's length. **Written consent.** **Store images
OUTSIDE git from the first commit** — 150 real faces in a repo that may later go public is a privacy
and GDPR problem; **commit only the derived CSV.** Log self-reported Fitzpatrick I–VI, age bracket and
sex — **not to train on**, but to report **per-stratum** accuracy. ACNE04 is a Chinese-population
dataset and FFHQ skews light; **a single aggregate number with no skin-tone breakdown is exactly what
gets torn apart in an interview.** Collect the strata even where per-stratum n is too small to be
conclusive, and report the small n.

**Who labels what.**

| Model | Label source | Metric |
|---|---|---|
| `age` | **No annotation needed — self-reported chronological age is free, exact, REAL gold truth.** The only task where truth costs nothing. | MAE + 80%-interval coverage (from §3.2b) |
| `skin_type` | Subject self-report via a short standardised questionnaire (T-zone shine by midday? tightness after washing?), administered **before** they see any result | **"Agreement with self-report", never "accuracy"** — 3-class agreement + confusion matrix. There is no gold standard for oily/dry/normal without sebumetry. |
| `acne` | **2 independent lay annotators**, Hayashi lesion-count bands (the criteria the model was trained on), on the cropped face, blind | **Report Cohen's kappa between the two humans FIRST — if humans do not agree, the model's number is meaningless.** Then model-vs-consensus exact / within-1. |
| `wrinkle` | **Do NOT ask for absolute grades** — the 0–3 scale is FFHQ quartiles, not clinical. Use **pairwise comparisons** ("which of these two faces has more wrinkling?"), ~200 random pairs, ~20 min per annotator. Humans are far more reliable at ranking than absolute grading. | **Spearman ρ / pairwise concordance** between the model's continuous coverage value and the human ranking. This **sidesteps** the quartile problem rather than pretending to solve it. |
| `oily_regions` | **DO NOT EVALUATE.** A proxy-label model already being stripped to anatomy-only; measuring it against humans produces a number nobody should cite. | — |

**Blinding — the "annotator sees model output first" problem.**
1. Build the label set in a **separate pass, in a separate tool, BEFORE any inference is run** — the
   labelling UI must have no model in the loop. Then **git-commit the labels file before the
   predictions file exists.** A commit-hash ordering is cheap, verifiable proof of blinding.
2. Randomise image order per annotator; rename to content hashes so filename ordering carries no
   signal.
3. Annotators should not be the model's author. **If you must self-annotate (likely on a solo
   project), annotate in one sitting well before inference AND STATE IN THE README THAT THE ANNOTATOR
   WAS THE AUTHOR.** That is a limitation you disclose, not one you hide.
4. Include **~10% duplicate images** to measure intra-annotator consistency — a self-agreement number
   for free.
5. **FREEZE the set. The moment you inspect per-image errors and change anything, it is a dev set.
   Say so.** The portfolio value evaporates if that boundary is crossed quietly.

**Effort.** ~1 day for a ~100-line local labelling page (crib from `serve/ui.html`), **~2–3 weeks calendar** to collect photos, ~2 h annotation. **0 T4-hours. 0 MB — the
test set never ships.**

**Honesty caveats.** n=120–150 gives ±~7 pp; it can distinguish "works" from "doesn't" but **cannot
support "accuracy improved by 3 points".** The wrinkle 0–3 scale **remains FFHQ coverage quartiles
after every change proposed here** — pairwise ranking measures whether the model **orders** faces the
way humans do; it does not make the grade absolute or clinical, and the README must keep saying so.

### 3.13 Square-pad the face crop — real fix, must not ship unmeasured

**What.** Reflect-pad the crop to square before resize. ~5 lines in
`_detect_and_crop_face` / `_preprocess`.

**Why.** `_detect_and_crop_face` returns a box `1.5·bw` wide × `1.65·bh` tall
(`analyzer.py:310-311`); for a typical detector box (`bw/bh ≈ 0.8`) that crop is **≈0.73 w/h**. Every
model's `val_tf` is `A.Resize(SZ, SZ)` applied to **square** source images (UTKFace ~200², FFHQ
1024²), and `_preprocess` (`:136`) does a plain `cv2.resize` with no aspect preservation. **The served
face is squashed ~27% horizontally relative to everything the models ever saw.** Potentially worth
more than all the latency work combined.

**Effort.** ~5 lines. **0 T4-hours, 0 MB.**

**Risk, and it is the reason this is item 13 and not item 4.** **It changes every prediction the
service makes.** Shipping it on faith swaps one unvalidated preprocessing choice for another. **It
must be measured on the real-world set (§3.12), or at minimum checked against the val splits with the
same padding applied. NEEDS RE-VALIDATION.**

### 3.14 Deterministic rules-based recommendation engine — CONDITIONAL, and gated

**What.** `serve/recommend.py`: pure Python, zero new dependencies, zero model weights, zero GPU,
microseconds. A **declarative rule table (~40 rows of data, not code)** evaluated against the analyzer
output, behind a **four-stage gate**: (1) **quality gate, hard** — if `image_quality.usable` is false,
return **no routine at all**, only the failed checks and hints; (2) **signal eligibility** — a signal
drives a rule only if its **calibrated** confidence clears that rule's threshold; (3) rules fire
independently and additively; (4) **deterministic conflict resolution** — a BHA rule from acne plus a
retinoid rule from wrinkle must not both land as "use nightly"; a fixed precedence table demotes one
to alternate-nights **with a stated reason**.

**Which signals may drive rules.**

| Signal | Role | Reason |
|---|---|---|
| `skin_type` | **Not used** (since 2026-12-30) | 36.5% on unseen photos, no better than guessing. It was the primary driver when this table was written, on the strength of an inflated 90.95%. The person's own answers to three questions now choose the moisturiser ([docs/03](docs/03-skin-type.md#what-replaced-it-three-questions)). |
| `acne` (83.45% exact / 100% within-1, REAL) | **Primary driver** | **100% within-1 means adjacent-grade errors are the only errors** — so design rules robust across adjacent grades (0/1 → same gentle branch; 2/3 → same active branch), making the routine **invariant to the model's actual error mode.** This is the single most useful piece of engineering in the design. |
| `wrinkle` (Dice 0.632, REAL masks) | **Secondary, coarse only** | Severity is FFHQ quartiles — treat as **binary (present / not notable)**, never as an absolute grade. |
| `age` (MAE 4.23 y) | **DISPLAY ONLY — drives nothing** | **A 4.23-year mean error straddles any age threshold you would write, so a rule keyed on age would flip on measurement noise.** |
| `oily_regions` | **HARD EXCLUDED from the decision path** | Proxy-label partition; its derived verdict disagreed with the skin-type classifier on 3 of 5 test faces; its mIoU 0.932 measures fidelity to an invented rule. Anatomical overlay only. **Enforce with a unit test asserting no rule reads it.** |

**Baseline vs conditional.** The baseline routine — **gentle cleanser, moisturiser, daily
broad-spectrum SPF — requires no model output whatsoever** and is sound for everyone. Emit it
unconditionally. That means a low-confidence or unusable result still returns something honest and
useful, **and it removes all pressure to over-trust a weak signal just to have output.**

**Explainability.** Every emitted item carries a structured `because` array
`{signal, label, value, confidence, rule_id}`. Because the rule table is **data**, the full mapping
can be exposed at a `/rules` endpoint — **the entire decision logic becomes publicly auditable, which
no LLM approach can offer.** Items whose signals failed the confidence gate render greyed with "not
enough signal in this photo".

**Why NOT an LLM narrative — the load-bearing judgment.** (i) **Non-determinism**: same face,
different routine each call; unregression-testable on a health-adjacent surface. (ii)
**Hallucination**: it will invent ingredients, concentrations and contraindications with fluent
confidence — **this repo has already shipped one fabricated claim into interview material; an LLM
writing skincare advice is that same failure mode with a user's face attached.** (iii)
**Unattributable**: you cannot show which signal drove a suggestion once a language model wrote the
sentence, which defeats the explainability requirement outright. (iv) **Infeasible here**: nothing
usable runs in 2 vCPU inside a 1 GB cap, so it means an external API call — a paid dependency plus a
new egress path carrying biometric-derived data to a third party, **reopening every privacy conclusion
in §4.** *Narrow acceptable use, deferred:* an LLM as a pure **rephraser** of already-decided rule
output, forbidden from introducing any ingredient not in the rule result, with the rule output
remaining the source of truth. Not on free infra; not now.

**Non-medical phrasing, enforced by a banned-terms lint test in CI so drift fails the build.**
- Allowed verbs: *"consider"*, *"commonly used for"*, *"many people with X find"*. **Banned:**
  *should*, *treat*, *cure*, *heal*, *diagnose*, *prescribe*, *clinically proven*.
- **Never name a disease.** *"blemish density looks moderate"*, never *"you have moderate acne
  vulgaris"*. Banned nouns: rosacea, eczema, atopic dermatitis, psoriasis, melasma, seborrheic
  dermatitis, fungal acne, hormonal acne.
- **Never state a concentration** — a percentage is a dosing instruction and reads as medical.
  *"Salicylic acid"*, not *"2% salicylic acid"*.
- **Never promise an outcome or a timeline.** **Ingredient classes, never brands or SKUs.**
- **Mandatory paired safety lines:** retinoid → *"use at night, and wear SPF in the morning"*; any new
  active → *"patch-test and introduce one at a time"*.
- **Mandatory pregnancy flag on retinoids:** *"retinoids are generally avoided in pregnancy — check
  with a clinician."* Steering toward a professional is always safe.
- **REGULATORY NOTE — TO VERIFY WITH COUNSEL, not asserted as settled:** in the US, sunscreen and acne
  actives such as benzoyl peroxide and salicylic acid are regulated under **OTC drug monographs**
  rather than as cosmetics. If correct, recommending them is recommending an OTC drug, which pushes
  copy toward *"products containing X are widely available"* rather than *"use X"*. **Flagged, not
  cited. Confirm before launch.**

**Product-data sources — all rejected as shipped dependencies.**

| Slug | label_type | Size / licence | Verdict |
|---|---|---|---|
| `eward96/skincare-products-clean-dataset` | REAL-human (retailer-scraped lists; no clinical validation) | 761,156 B; **licence "Unknown"** | **NOT RECOMMENDED as a shipped dependency.** An unlicensed scrape of a retailer's catalogue is not a redistributable asset, and it is five years stale (last updated 2021-03-13), so prices and formulations are wrong. Useful only as a private reference while hand-authoring your own ~40-row **ingredient-class** table. **Recommend ingredient classes ("a leave-on BHA"), never branded SKUs — which removes the need for any product catalogue and with it the licensing, staleness and affiliate-bias problems.** |
| `ebinvadakkan/celestia-dermatology-skincare-treatment-dataset` | **PROXY-synthetic (authority claim unsubstantiated)** | 252,130 B; CC BY-SA 4.0 | **ACTIVELY DANGEROUS TO THIS PROJECT.** Its **subtitle** claims *"Dermatologist validated skincare ingredients and concentrations"*, but its own **description** only says *"dermatology-inspired"* and *"based on commonly used dermatological actives"*. **No validator named, no credential, no citation, no methodology; single version, one vote.** Adopting it imports an unverifiable authority claim straight into user-facing copy — **the exact failure mode as the fabricated "0.4–0.6 Dice" benchmark, with higher blast radius because it reads as clinical endorsement.** It also ships **concentrations**, which are dosing instructions. **Do not use.** |
| `nadyinky/sephora-products-and-skincare-reviews` | REAL-human (consumer reviews — opinion, not efficacy evidence) | 153,918,601 B; CC BY 4.0 | **NOT RECOMMENDED for the recommendation path**, clean licence notwithstanding. Star ratings measure purchase satisfaction, popularity and marketing spend — **not whether an ingredient suits a given skin signal.** Using it would **silently convert a skin-signal engine into a popularity recommender while retaining the appearance of dermatological reasoning.** If a product layer is ever wanted, keep it strictly downstream of and separate from the ingredient-class rules, and label it *"popular products containing this ingredient"*, **never "recommended for you"**. |

**Effort.** **0 T4-hours.** ~1–2 days of careful engineering. **Under 0.1 MB total** —
`recommend.py` ~15 KB, rule table as JSON ~30 KB, calibration scalars ~1 KB. Latency impact nil (rule
evaluation is microseconds). **Engineering is LOW difficulty; judgment is HIGH** — the value is in
what you refuse to route on (age, `oily_regions`) and refuse to build (§4), plus copy discipline.

**Metrics to report — not accuracy, this layer has no ground truth.** (i) **ECE per model before and
after** temperature scaling; (ii) **rule coverage** — what fraction of a held-out image set yields a
full routine vs baseline-only vs quality-rejected; (iii) a **golden-file snapshot test** pinning the
exact routine for ~20 fixed inputs, so any rule edit shows up as a reviewable diff.

**Honesty caveats.**
- **Do NOT claim the recommendations are "dermatologist-validated", "clinically validated", or
  "personalised".** Nobody clinical has reviewed the rule table, and "personalised" implies an
  individual assessment that a 3-signal rule match does not constitute. The defensible phrasing is
  **"general cosmetic suggestions based on visual signals"**.
- **Do NOT ship this before the quality gate is deployed and confidences are calibrated.** Without the
  gate, off-distribution inputs produce confident numbers **that the rules engine would faithfully
  convert into confident advice.**
- **Do NOT threshold on the current confidences and describe them as probabilities.** They are
  uncalibrated raw softmax / mean sigmoid; the existing `conf < 0.5` is an arbitrary cut. Calibrate
  first, or describe the field as a relative score and say it is uncalibrated.
- **Scope drift is the long-run risk.** The rule table is data, so a future contributor can add a row
  naming a disease, a concentration, or a brand and cross the cosmetic/medical line **without anyone
  noticing it was a regulatory decision.** Mitigate with the CI lint plus a short decision record
  explaining why the LLM narrative and the melanoma model were rejected.

### 3.15 Re-badge `oily_regions`' anatomy output as `skin_region`

**What.** Expose the class 1 + class 2 union as `skin_region` in the `/analyze` contract, documented
as **real CelebAMask-HQ human part annotation**, with the `t_zone` / `general_oily` split documented
as **the geometric convention it is**. Reuse the deployed checkpoint exactly as-is — no retraining, no
new weights, a contract and documentation change only.

**Why.** It gives the model the genuine downstream job it lacked — **a real skin mask that any
region-restricted statistic can use** (ITA in §3.6; the colour-cast ROI in §3.8) — **without attaching
a fabricated score to it.** And it corrects the project's own imprecise self-description (§1.1).

**Effort.** ~half a day for the contract change, the docs correction and the README/GUIDE provenance
fix. **0 T4-hours, 0 MB.**

**Honesty caveat.** Say which half is which, every time (§1.1), and **never quote mIoU 0.932 bare** —
it is inflated by the easy background class and is not evidence that the T-zone rule is right.

---

## 4. Hard boundaries — what this project must never ship

### 4.1 Melanoma / skin-cancer classification — absolute, permanent no

**Four independent blockers. Any one of them is sufficient on its own.**

1. **LICENCE.** `kmader/skin-cancer-mnist-ham10000` — **REAL-clinical** labels (the description states
   >50% histopathology-confirmed; the remainder follow-up, expert consensus or confocal microscopy) —
   **2,903,469,944 B, 10,020 files = 10,015 jpg + 5 csv, licence CC BY-NC-SA 4.0.**
   **Non-commercial. A skincare product cannot lawfully use it at all. This alone ends the
   discussion.**
2. **MODALITY.** These are **dermatoscopic** images — contact dermatoscope, magnified, lesion filling
   the frame. This project's entire pipeline is a **YuNet bounding-box crop of a phone selfie at
   224px**. There is no path from one to the other. A model trained there and served on selfies is a
   guaranteed distribution failure **whose worst mode is a FALSE NEGATIVE on a melanoma — a user who
   does not see a doctor.**
3. **REGULATORY.** A claim that an image indicates or excludes cancer is **diagnostic**. It becomes
   Software as a Medical Device: **FDA clearance (510(k) / De Novo) in the US**, and in the EU it falls
   under **MDR Annex VIII Rule 11** for decision-support software, requiring a **notified body**.
   *This states the framework, not a risk-class number — confirm the exact classification with
   regulatory counsel.*
4. **BASE RATE.** Melanoma prevalence in casual selfies is near zero, so **any operating point is
   either flooded with false positives (mass alarm) or tuned never to fire (useless).**

Additionally, **HAM10000's official test set is not public**, so no honest comparable number is even
reportable if you built it.

**Honesty caveat on this refusal.** Do **not** describe HAM10000, ISIC or HIBA as *"evaluated and
rejected on performance grounds."* **Nothing was trained or run.** They were rejected on licence,
modality, regulatory status and base rate — **argued, not measured.** Say exactly that.

### 4.2 The adjacent temptations, named so nobody has to relitigate them

**Lesion datasets whose only difference is a friendlier licence.**

| Slug | label_type | Size / licence | Why it changes nothing |
|---|---|---|---|
| `hamzabinbutt/isic-challenge-datasets` | REAL-clinical | 360,070,257 B; **Apache 2.0** | **DO NOT USE.** The permissive licence removes the HAM10000 licence blocker and **changes nothing about the two blockers that actually matter**: it is still lesion/dermatoscopic-modality data, and shipping it still converts a cosmetic demo into an unregulated diagnostic device. **A permissive licence is not permission to make a medical claim.** |
| `sani84/hiba-skin-lesion` | REAL-clinical | 531,407,822 B; CC BY 4.0 | **DO NOT USE.** Included because its subtitle — *"Collected in Argentina for the evaluation of AI tools in this population"* — is the honest counter-example worth internalising: **serious lesion work is population-scoped and built for clinical evaluation. That is the standard this project cannot meet on free infrastructure, which is precisely why it should not enter the space.** |

**Named-disease classifiers of any kind — same refusal, lower salience, so easier to drift into:**
rosacea, eczema / atopic dermatitis, psoriasis, melasma, seborrheic dermatitis, fungal acne, and
"hormonal acne" attribution. **Each is a diagnosis.** Note the second-order effect: **inferring health
conditions is what would pull this pipeline into GDPR Art 9 special-category HEALTH data. Declining
disease inference is therefore not only an ethics choice — it is what keeps the privacy posture
simple.**

**Other adjacent temptations to refuse by name:**
- **"Sun damage" / photoaging score** framed as UV tissue damage — that is a medical claim. A neutral
  *texture* framing is fine; **"sun damage" is not.**
- **Anaemia or vitamin-deficiency screening from face pallor** — diagnostic, and the Kaggle dataset
  that surfaced for it is **explicitly synthetic**.
- **Emotion or health inference** of any kind.
- **Gender classification** — UTKFace ships the label and it is one line of code, but it has **real
  misclassification harm, is a biometric attribute, and adds zero product value here.**
- **A Fitzpatrick / skin-tone classifier** (§2.5) — and specifically never train on
  `vinitasilaparasetty/fitzpatrick-classification-by-ethnicity` (**PROXY-synthetic**, race-to-phototype
  lookup table per its own description) or `sajkazmi/worlds-first-horrible-faces-images-dataset`
  (**PROXY-synthetic**, synthetic makeup rendered onto CelebA).
- **`drishyatomar/glowmix-merged-facial-skincare-dataset`** — 4,085,624,658 B, MIT tag over
  Fitzpatrick17k / SCIN / PAD-UFES-20 / **a paid Nexdata sample whose own README says "Commercial
  License"**, which its own description contradicts by telling users to follow the originals. **A legal
  hazard on a public deployed Space, regardless of how good the dark-circle labels inside it are.
  The temptation is the risk.**

### 4.3 BIPA vs GDPR — get this the right way round

**Illinois BIPA is the real legal exposure, not GDPR.**

- **GDPR:** a face image is **Art 9 biometric data when processed FOR THE PURPOSE OF UNIQUELY
  IDENTIFYING** someone. **This project does not identify** — the research confirmed the pipeline
  computes a bounding box and crops, **stores no embedding and performs no matching** — so that trigger
  **arguably does not attach.**
- **BIPA is broader.** It reaches a **"scan of face geometry" regardless of identification purpose**,
  requires **written notice AND written release BEFORE collection**, demands a **published retention /
  destruction schedule**, and carries a **PRIVATE RIGHT OF ACTION with statutory damages.** **That
  combination is what actually bites a small public demo.** **Texas CUBI** and **Washington HB 1493**
  are similar but state-enforced.
- **Mitigation is the posture already nearly in place:** do not identify, do not store, do not infer
  health, and **show notice BEFORE capture** rather than in a footer after the fact.

### 4.4 Retention — what is verified, and the two things that are NOT

**Verified zero retention in application code.** `serve/api.py` reads the upload into `io.BytesIO`,
PIL-decodes to a numpy array, calls `analyze()`, returns JSON. **No disk write, no database, no object
store, no logging config and no `BackgroundTask`.** The only middleware is `CORSMiddleware`
(`serve/api.py:24, 48-54`, `allow_origins=["*"]`, `allow_credentials=False`), which does not persist
anything; there is no `StaticFiles` mount and no logging middleware. **`deploy/Dockerfile` declares no
`VOLUME` and no persistent mount.** The claim "not stored" is accurate as written.

**Two retention caveats that could NOT be verified — flag them as unverified and do not overclaim.**

- **(a) UNVERIFIED — Starlette temp-file spooling.** Starlette's `UploadFile` uses a
  `SpooledTemporaryFile` that **spills to the OS temp directory above an in-memory threshold.
  Starlette was not installed in the research environment, so the threshold could NOT be verified**,
  and typical phone selfies (2–5 MB) **plausibly exceed it**. This makes *"your image never touches
  disk"* an **overclaim**. **Remove the question entirely** by reading the body with an explicit size
  cap instead of relying on `UploadFile` spooling, or by explicitly closing/unlinking.
- **(b) UNVERIFIED — Hugging Face Spaces platform logging.** Platform-level request logging is
  **outside application control and cannot be asserted either way from this repo.**

**Therefore the correct phrasing is "analysed in memory and not retained by this service" — NOT "we do
not store your photo and it never touches disk."** The current live footer's *"Images are analysed
in-request and are not stored"* should be softened accordingly, pending (a).

### 4.5 The unauthenticated, un-rate-limited endpoint

`/analyze` accepts uploads from anyone with **no authentication and no rate limiting**, and **`/docs`
(Swagger UI) is enabled by default.** A **12 MB request cap and a 50 MP pixel guard are already in
place** (`serve/api.py:32-33, 94-106`) — note they run *after* `await file.read()`, so they cap the
request but do not close the Starlette spooling question in §4.4(a). This is **not** a retention
problem — nothing is kept — but it is a **real abuse and cost surface**, and it means **the
pre-capture consent notice can be trivially bypassed by calling the API directly, so that notice is a
UI-layer control only.** **Add rate limiting.**

### 4.6 The wrinkle scale will be read as absolute — say otherwise, every time

The 0–3 buckets are **FFHQ ground-truth coverage quartiles**, so *"severity 2"* means **"third
quartile of the FFHQ annotated set"**, not "moderate wrinkles" in any clinical or population sense.
**Copy that says "moderate wrinkles" is a false claim about the user.** Show coverage percent **with
the reference population named**, or use explicitly comparative wording.

### 4.7 Required disclaimer text — four placements

The mole/spot sentence in (1) and (2) is the most important line here: **having refused to detect
cancer, you owe the user a pointer to someone who can. That turns a refusal into a safety feature.**

**Consistency note:** the retention wording below is deliberately narrower than "we never store it /
it never touches disk" — see §4.4(a). Do not restore the stronger phrasing until the Starlette
spooling path is closed by reading the body with an explicit cap rather than relying on `UploadFile`.

**(1) PRE-CAPTURE — must be acknowledged before the camera or file picker opens, because BIPA-style
notice must precede collection:**

> **Before you upload a photo** — This is a research demo, not a medical service. Your photo is sent
> to our server, analysed in memory, and **not retained by this service**: we do not keep a copy, we
> do not use it to identify you, and we do not use it to train models. Results are estimates from
> models trained on public face datasets whose skin-tone and demographic coverage is uneven, so they
> are often wrong. Nothing here is a diagnosis or a treatment recommendation. If you have a concern
> about your skin — including any mole or spot that is new, changing, itching, or bleeding — please
> see a doctor or pharmacist.
> **[I understand — continue]**

**(2) PERSISTENT RESULTS FOOTER:**

> Not a medical device. These are cosmetic, research-grade estimates — not a diagnosis, not medical
> advice, and not a substitute for a dermatologist. This tool does not detect skin cancer or any
> disease and cannot tell you whether a mole or spot is dangerous. Accuracy varies by skin tone, age,
> lighting and camera. Photos are analysed in memory and are not retained by this service.

**(3) ON EVERY ROUTINE CARD — this is the line doing the regulatory work, so it must sit with the
advice, not in a footer:**

> General cosmetic suggestions based on the visual signals above. Not personalised medical advice.
> Patch-test new products, introduce one at a time, and check with a pharmacist or doctor first if you
> are pregnant, breastfeeding, or using prescription skin treatments.

**(4) QUALITY-FAIL / LOW-CONFIDENCE STATE — replacing the routine entirely:**

> We could not analyse this photo reliably. *[failed checks and hints]*. No suggestions are shown,
> because a poor-quality photo still produces confident-looking numbers that are not meaningful.

**Gaps in the current live footer, against the above:** it does not appear **before** capture; it does
not say the tool **cannot assess moles or detect cancer**; and its retention wording needs softening
per §4.4. Also fix the **stale public `deploy/README.md`** (§1.4) — a public doc misstating which
model is running is a small but real integrity defect in a project whose selling point is honesty.

---

## 5. Execution order

Sequenced so that **nothing that produces a number runs before the thing that makes the number
trustworthy.** Every phase below is free of T4 quota except where stated.

### Phase 0 — this week. Zero cost, unblocks everything.

| Step | Item | Unblocks |
|---|---|---|
| 0.1 | **§3.10 `samples.sort()` + assert the published val metric reproduces** (nb-01/03/04) | **§3.3 and §3.9 — both produce confidently wrong numbers without it.** This is the single highest-leverage line in the roadmap. |
| 0.2 | **§3.1 profile + thread-pin + `inference_mode`** | Every latency decision, and the **go/no-go on ONNX**. Nothing about latency may be claimed before this. |
| 0.3 | **§3.2 fix the dead confidence signals** (wrinkle boundary distance, age interval, move `mae_years` out of the per-user payload) | §3.14's eligibility gate; makes `low_confidence` a signal the UI can act on |
| 0.4 | **§4.5 rate limiting (size cap already shipped); §1.4 fix stale `deploy/README.md`** | Closes the abuse surface and the public-doc integrity defect |
| 0.5 | Confirm the quality gate is **deployed**, not just committed (HEAD `8673712` wires it; the live Space state is unverified from here) | §3.8, §3.11 and §3.14 all attach to `quality.py` |

### Phase 1 — measurement, before anything new is built.

| Step | Item | Depends on | Note |
|---|---|---|---|
| 1.1 | **§3.4 FG-NET stress test** (`aiolapo/fgnet-dataset`, REAL-human, MIT) | — | ~10 min. First out-of-distribution number in the project's history. |
| 1.2 | **§3.3 age fairness audit** (`jangedoo/utkface-new`, REAL-human) | 0.1 | ~0.5 T4-h. **Gate on reproducing MAE 4.23 y before reading any per-group number.** |
| 1.3 | **§3.9 temperature scaling** on `skin_type`, `acne`; interval calibration on `age`; boundary confidence on `wrinkle` | 0.1, 0.3 | Excludes `oily_regions`. |
| 1.4 | **§3.5 killa92 external eval harness** (REAL-human, Apache 2.0, **200 graded images**) | — | Can run in parallel; excludes `oily_regions`. |
| 1.5 | **§3.12 START collecting the real-world set** | — | 2–3 weeks calendar — **start it now so it is ready when Phase 3 needs it.** Labels committed **before** predictions exist. |

### Phase 2 — honest additions. Nothing here trains a model on a proxy label.

| Step | Item | Depends on | Note |
|---|---|---|---|
| 2.1 | **§3.7 plumb YuNet's 5 landmarks**; replace the frontality heuristic with real roll + a yaw proxy | 0.5 | Roll exact, yaw approximate, **pitch still not measured.** |
| 2.2 | **§3.15 re-badge the anatomy mask as `skin_region`** | — | Provides the skin-pixel selector 2.3 and 2.4 need. |
| 2.3 | **§3.6 ITA descriptor** | 2.2 | Continuous degrees; **no invented bucket thresholds.** |
| 2.4 | **§3.8 `color_cast` 7th check**, `MIN_PASSING_CHECKS` 4-of-6 → 5-of-7 | 2.1, 2.2 | Warn, never hard-fail. **Also the guard that should suppress a bad-light ITA reading (2.3).** |
| 2.5 | **§3.11 confound heads — linear-probe A/B FIRST** (vanilla DINOv2 vs the fine-tuned `skin_type` backbone on 20K cached features) | 0.5 | **Do not write serving code until the A/B answers.** ≤~2 AUC points → free reuse; collapse → 5–10 MB MobileNetV3 fallback. |
| 2.6 | §3.11 train the heads; **run the `Male`-subgroup confound audit** | 2.5 | **`glasses` / `facial_hair` / `hat` / `blurry` may ship. `makeup` ships ONLY if within-subgroup AUC clearly beats the `Male`-only baseline.** |
| 2.7 | Cross-check the learned `Blurry` head against `quality.py`'s Laplacian threshold | 2.6 | First real-labelled evidence for a threshold that is currently hand-tuned. |

### Phase 3 — validation-gated. Nothing here ships before the set that measures it exists.

| Step | Item | Depends on | Note |
|---|---|---|---|
| 3.1 | **§3.12 freeze the real-world set**; annotate blind (labels committed before predictions exist) | 1.5 | Age truth is free and exact; wrinkle by **pairwise ranking only**; `oily_regions` **not evaluated**. |
| 3.2 | **§3.13 square-pad the face crop, measured against 3.1** | 3.1 | **It changes every prediction — it must not merge on faith.** |
| 3.3 | **§3.14 rules engine** | 0.3, 0.5, 1.3 | Requires the quality gate deployed **and** calibrated confidences. Age drives nothing; `oily_regions` hard-excluded with a unit test. |
| 3.4 | §4.7 ship the four disclaimer placements, pre-capture notice first | 3.3 | The routine card's line does the regulatory work. |

### Phase 4 — conditional, and only on evidence.

- **ONNX export for `wrinkle` alone** — **only if 0.2's profile shows the segmenters dominate.** It is
  the only lever that touches Conv. Budget 1–2 days including numerical-parity assertions
  (`max|onnx − torch| < 1e-3` over the whole val split, then re-run every headline metric). **0 MB
  repo impact** — it replaces the `.pt` files, and the `onnxruntime` wheel lands in the Docker image,
  which does not count against the 1 GB repo cap. **No benchmark verified for the expected speedup.**

### Never — do not revisit without new evidence

Melanoma / skin-cancer and every named-disease classifier (§4.1, §4.2) · a dark-circle score (§2.1) ·
a pigmentation / dark-spot segmenter or classifier (§2.2) · a redness or rosacea score (§2.3) · a pore
severity model (§2.4) · a Fitzpatrick / skin-tone classifier (§2.5) · shared **frozen** multi-task
consolidation (§3.0, −11.27 points measured on `skin_type`) · h-flip or scale TTA (§3.0, every model
already trained flip-invariant) · batching across different weights (§3.0) · lazy per-request loading
(§3.0).

---

## Standing rules for anyone editing this document

1. **Every dataset gets its verified slug and its label type.** If the research marked it
   `verified: false`, either omit it or carry the word **unverified** with it.
2. **Never state an external benchmark, published SOTA, dataset size or accuracy figure you cannot
   point to a source for.** "No benchmark verified" is an acceptable and expected answer.
3. **Distinguish REAL human labels from PROXY/synthetic labels every single time** — including inside
   this project's own models (§1.1).
4. **Preserve the verdicts.** A `not-recommended` does not become a "maybe" because the engineering
   turned out to be cheap. In §2.2 the engineering *is* cheap — that is why the missing labels have to
   be the deciding factor.
5. **Internal pilot numbers are always attributed as such** — the ρ values in §2.1 and §2.3 are this
   research session's own measurements on 196 and 200 images, never literature values.
