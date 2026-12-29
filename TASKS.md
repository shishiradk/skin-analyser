# TASKS — open work, written for a coding agent

Each task is self-contained: why it exists, exactly what to change, how to prove it is done.
Work them in order within a priority band. Do not start a task whose **Blocked on** line names
something a human has not done yet — do the agent-side half and stop.

Last reconciled: 2026-09-16. T1-T7, T9, T12 done; age served as a v3+v3b ensemble (4.07); skin_type served the whole frame (nb10). Update 2026-12-30: skin_type switched off, its 90.95% is withdrawn, and the routine asks the person three questions instead (docs/03-skin-type.md). The acne model misses mild acne on ordinary photos (docs/01-acne-severity.md). Next step for acne, redness, dark circles, dark spots and pores: 100-150 of our own graded photos (docs/NEW-CONCERNS.md). Open: T8 (needs H6), T10 (needs the go), T11, T13.

---

## How to work in this repo (read once)

```
python -m pytest tests/ -q -p no:cacheprovider     # must stay green; ~5 s, no weights needed
python -m uvicorn serve.api:app --port 8001         # real stack, needs checkpoints/ (see GUIDE.md §1)
```

- **The checkpoint is the source of truth.** Thresholds, crop regime, MAE, per-decade MAE all
  come from the `.pt` file (`serve/analyzer.py::_load_all`). Never hard-code one in Python.
- **Every metric states its own limits in-band** (see how `_segment`, `_wrinkle_from_seg`,
  `schema.MODEL_CARD` do it). Never assert an external benchmark without a citation you can
  open. "No benchmark verified" is a correct answer.
- **Pre-register before measuring.** A notebook that decides something writes its decision rule
  in Cell 1 before any number is computed (see nb-09 `MIN_IMPROVEMENT`). A gate that reproduces
  a published number must pass before anything downstream is trusted.
- **Never commit**: weights (`*.pt`), photos (`eval/images/`), `deploy/.env`, `.tmp.*` files.
- **Kaggle**: push with `kaggle kernels push -p <dir>` and a `kernel-metadata.json` (examples
  under the scratchpad pattern in git history: `nb09push/`). **A GPU is UI-only** — a pushed
  kernel never gets a T4 by itself. Write, push, then stop and say "run this with T4".
- Two agents already burned credibility here once each: one asserted a Dice benchmark with no
  source; one sorted a list before a seeded shuffle and swapped 85% of a val set with training
  data. Re-read `eval/PROTOCOL.md` §0 if tempted to declare something works.

---

## Waiting on a human (an agent cannot do these)

| # | What | Why it matters |
|---|---|---|
| H1 | **Redeploy the Space**: `python -c "from huggingface_hub import login; login()"` then `python serve/deploy_hf.py` | The Space still serves **v2 age on the bad crop** (MAE 4.97 in production). Everything since `dcaf1c7` (auth, queue, delete, v3) is local only |
| H2 | Space → Settings → Secrets → `API_KEYS` (before H1) | Or the redeploy goes up open |
| H5 | UptimeRobot on `/health`, 5-min, keyword `"status":"ok"` | Store reviewer's first tap must not hit a sleeping Space |
| H6 | Put ~10 real face photos in `eval/images/` (gitignored) | Unblocks T8. Two visibly wrinkled, three young-and-clear |

---

## P0 — before demo day

### ~~T1 · Tests for the crop-regime path~~  `DONE 2026-09-15`

**Why.** Commit `867a06b` made the crop per-model and checkpoint-driven — the single biggest
accuracy fix in the project (+0.82 y). `tests/test_api.py` has zero coverage of it. A regression
here would silently put age back on the crop that scores like no face detection.

**Do.** New file `tests/test_analyzer_crops.py`. No model weights: construct `SkinAnalyzer.__new__`
or monkeypatch `_load_all` to a no-op and test the pure functions.

1. Every entry in `serve.analyzer._CROP_REGIMES` on a synthetic 800×600 image with a box at
   (240,150,320,300) and 5 fake landmarks: returns a crop, never raises, and returns the same
   with `lm=None` (aligned regimes must degrade to the square, not crash).
2. `sq1.0` crop is square with side `max(w,h)`; `box` crop equals the raw box; `serve` crop
   equals `x[-0.25w,+1.25w] y[-0.45h,+1.20h]` clipped to the frame.
3. `_clip_crop` returns `None` below 24 px in either dimension.
4. `_crop_for(key, img, box, lm)`: uses `self.crop_regime[key]` when set, `DEFAULT_CROP_REGIME`
   when not, and returns the **whole image** when `box is None` or the crop is `None`.
5. `_load_all` behaviour with a fake checkpoint dict (write a tiny `.pt` to `tmp_path` with a
   valid `AgeModel` state dict? — too heavy; instead factor the metadata-reading block into
   `_read_age_meta(ckpt) -> (mae, by_decade, regime)` and test that): `crop_regime` known →
   stored; unknown string → warning + not stored; `mae`/`mae_by_decade` read when present, int
   keys coerced.
6. `schema._age_uncertainty(25, {20: 2.81}, 4.15)` → uncertainty 3, basis mentions 2.81 and
   4.15; with `by_decade=None` falls back to the module table.

**Done when.** `pytest tests/ -q` green with ≥ 8 new tests; `_read_age_meta` exists and
`_load_all` calls it.

### ~~T2 · Re-run the fairness audit on v3 under the serving crop~~  `DONE 2026-09-15`

**Why.** `schema.MODEL_CARD["age"]["fairness"]` still describes **v2**. The card says so ("not
yet re-audited for v3"), which is honest but temporary. v3 changed the data (APPA-REAL) and the
crop; the demographic gap may have moved either way.

**Do.** Copy `notebooks/08-age-fairness-audit.ipynb` → `notebooks/08b-age-fairness-audit-v3.ipynb`
and change only:
- Cell 4 checkpoint pick: prefer `age_volo_v3_sq1.0_final.pt`, else `age_volo_v3_final.pt`
  (kernel source `shishiradhikari11/age-estimation-v3-serving-crop`).
- Cell 5 data: **do not** score jangedoo aligned crops. Load `age_v3_per_image.csv` from the
  same kernel output — it already holds `true_age`, `pred_v3` for the 3,402 serving-cropped val
  faces, and `name` maps back to the jangedoo filename (`name + '.chip.jpg'`) for the
  gender/race codes in `age_fairness_per_image.csv` (kernel `age-fairness-audit`). Join on that.
  No image loading, no forward passes: this is a stats-only rerun on stored predictions.
- Gate: reproduce the checkpoint's own `mae` (4.146 for the serve-crop run) to ±0.01 from the
  csv before computing any group table.
- Keep every other cell (bootstrap, standardisation, figures) verbatim.
- `kernel-metadata.json`: `kernel_sources` = `age-estimation-v3-serving-crop`, `age-fairness-audit`;
  no dataset needed. Push as `age-fairness-audit-v3`. Stop; H4.

**Then, when the human pastes the log:** update `MODEL_CARD["age"]["fairness"]` with the v3
numbers, keep the v2 paragraph as history, commit `reports/age_fairness_audit_v3.json`.

**Outcome.** Did not need Kaggle: both CSVs were already local, so nb-08's statistics were
ported to `eval/fairness_audit.py` (replicates the v2 numbers to 6e-5) and run on v3's own
serving-crop predictions. v3 improved every group EXCEPT Black faces (4.72 -> 4.77, signed error
-0.72 -> -1.54); race gap 1.53 y persists; gender gap narrowed to 0.30 and straddles zero. Card
updated; `reports/age_fairness_audit_v3.json`. Re-run for any future checkpoint in seconds.

### ~~T3 · Crop audit for the other four models~~  `DONE 2026-09-16`

**Why.** nb-09 proved the age model was served a crop that scored **the same as no face
detection at all**. The other four models were validated on *their* datasets' crops and are
served the identical `serve` crop; nobody has measured what that costs. The wrinkle model
(FFHQ-Wrinkle: aligned 1024 px faces) is the prime suspect — it is the same class of skew, and
"wrinkle is the worst model" was the very first complaint in this project.

**Do.** `notebooks/10-serving-crop-audit-all.ipynb`, modelled on nb-09 exactly (gate → regimes →
paired bootstrap → pre-registered decision), one section per model:

| model | held-out set to re-crop | ground truth | metric | baseline to reproduce |
|---|---|---|---|---|
| wrinkle | FFHQ-Wrinkle val masks (nb-06 split; kernel `wrinkle-segmentation-1024`) | mask | Dice + severity-bucket agreement | Dice 0.63 |
| acne | ACNE04 val (nb-01-v2 split) | grade | exact / within-1 | 83.45% |
| skin_type | nb-03 val split | label | accuracy | 90.95% (inflated by copies, withdrawn 2026-12-30) |
| oily_seg | CelebAMask-HQ val (nb-02) | derived mask | mIoU | 0.932 |

Complications you must handle, not skip:
- These datasets' images are **already cropped**. For the audit you need the *loose* source
  (whole photo) to re-crop through YuNet. FFHQ originals exist (the in-the-wild set); ACNE04
  images are already face-level — YuNet on them yields a box near the frame, and `serve`
  expansion will clip on every side. **Measure that anyway**: the question is "what does the
  deployed crop do to this model on its own val set", and clipping *is* what production does.
- For segmentation models the mask must be cropped with the same geometry as the image.
- Reproduce each model's val split by re-running the split code from its notebook verbatim
  (see nb-08's ordering-sensitivity check for why "just sort and reshuffle" is wrong).
- Pre-register per model: adopt a regime only if it beats `serve` by a stated margin with a
  paired CI excluding 0. State the margins in Cell 1.

One kernel, sections gated so a failure in one model does not lose the others' results. Push
as `serving-crop-audit-all` with the four kernel outputs + datasets attached. Stop; H4.

**Then:** for any model where a regime wins, add `"crop_regime": "<name>"` to its checkpoint
(write a tiny script `serve/stamp_crop_regime.py <ckpt> <regime>` that adds the key and
re-saves — the analyzer already honours it; **no analyzer change**). fp16 it, redeploy (H1).

**Outcome.** Ran on T4; all three gates reproduced their published numbers exactly.
**skin_type: `full` 90.95% vs `serve` 85.56%** (gap CI [+3.3, +7.6] pp; every tighter crop worse) ->
ADOPT `full`, stamped into `classifier_dinov2_final.pt`, `full` regime added to the analyzer.
acne: `serve` 84.83% beats the training frame 83.45% -> keep. wrinkle: `serve` costs 0.012 Dice,
under the 0.02 bar -> keep. Cards updated with served-condition numbers. `reports/serving-crop-audit/`.

**Done when.** Decision per model recorded in `reports/serving-crop-audit/`; any winning regime
stamped into its checkpoint and reflected in `/v2/metrics` `models.*.limits`.

### ~~T4 · Swap in v3b if it wins~~  `DONE 2026-09-15`

**Do.** `kaggle kernels output shishiradhikari11/age-estimation-v3-serving-crop -p <tmp>`.
Read `age_v3_report.json`: if `crop_regime == "sq1.0"` and `mae < 4.146`, copy
`age_volo_v3_sq1.0_final.pt` to `checkpoints/`, add it **first** in `_SPEC["age"]`, run
`python serve/shrink_checkpoints_fp16.py`, verify `checkpoints_fp16/` total < 950 MB, update
`MODEL_CARD["age"]["validation"]` with the new MAE and crop, commit `reports/age-v3/` json.
If it does **not** beat 4.146, record that in `reports/age-v3/README.md` and do nothing else —
a worse model does not ship because it was more recent.

**Outcome.** v3b ran: 4.188 vs v3's 4.146, paired CI [−0.04, +0.12] — indistinguishable. Not
deployed per the rule. The finding: crop *mismatch* was the whole 0.63 y, crop *size* is not.
`reports/age-v3/README.md`. (OpenCode's first write-up had the reason backwards; corrected.)

---

## P1 — before store submission

### ~~T5 · Docs drift~~  `DONE 2026-09-15`

- `docs/04-age-estimation.md`: add a **v3** section — why (nb-09 finding, with the table:
  serve 4.945 / full 4.941 / sq1.0 4.315 / aligned 4.275), what changed (serving-pipeline crops,
  APPA-REAL, init from v2), result (4.967 → 4.146 paired), per-decade table, and the
  checkpoint-carries-crop design. Mark the v2 section as superseded, keep it.
- `docs/API.md` age metric: add `crop_regime` field; note `uncertainty` now comes from the
  loaded checkpoint's own decade table.
- `GUIDE.md §1`: checkpoint list must name `age_volo_v3_final.pt` (and v3b once T4 lands).
- `README.md`: the model table's age row.

**Done when.** `grep -c v3 docs/04-age-estimation.md` > 0; no doc names `age_vitb16` or
`wrinkle_best` as current.

### ~~T6 · Delete `app.py` and its dependency~~  `DONE 2026-09-15`

**Why.** Root-level Streamlit demo from June. It lists `age_vitb16_final.pt`,
`wrinkle_efficientv2l_final.pt`, `wrinkle_best.pt` — three retired checkpoints — and duplicates
what `serve/ui.html` does properly. It will mislead the next reader.

**Do.** `git rm app.py`; remove `streamlit` from `requirements.txt` and the comment block that
mentions it; grep `GUIDE.md`/`README.md` for `streamlit`/`app.py` and remove those lines.

**Done when.** `grep -rn "streamlit\|app\.py" --include=*.md --include=*.txt .` returns nothing.

### ~~T7 · Scorer for the real-world labelled set~~  `DONE 2026-09-15 · data blocked on H6`

**Why.** `eval/PROTOCOL.md` defines how to collect 60 selfies with birth years; nothing scores
them yet. Build the tool now so the day the CSV exists the number is one command away.

**Do.** `eval/score_labelled.py --images eval/images --labels eval/labels.csv --api <url>|--local`.
CSV columns (define and document in PROTOCOL §8): `file, birth_year, photo_year, fitzpatrick,
lighting, wrinkle_rank (optional), acne_present (optional)`. Outputs `reports/real_world_eval.json`
with: age MAE + bootstrap CI + by-decade + by-Fitzpatrick; wrinkle false-positive rate on
under-25s (**the known bug — this is the eval's validation, PROTOCOL §0**); acne
category-vs-`acne_present` confusion; face-detect rate; quality-gate pass rate. Pre-registered
thresholds from PROTOCOL §5 in a constant block; print PASS/FAIL per line. Reuse
`eval/invariants.py`'s `LocalBackend`/`ApiBackend`.

**Outcome.** `eval/score_labelled.py` + PROTOCOL §9 (CSV schema). Ran end-to-end on a synthetic set
with `--local` (real models); every line NOT RUN with a reason, verdict refuses to self-validate.
`tests/test_score_labelled.py` (6 tests, stub backend) plants a young face graded 'severe' and
asserts the known-bug line FAILs the run - PROTOCOL §0 is now enforced by CI. Waiting on H6 for photos.

### T8 · Run the falsification harness on real faces  `[agent · blocked on H6]`

**Do.** `python -m eval.invariants --images eval/images --local` (needs `checkpoints/`), then
read `reports/invariants.json`. For every `INVARIANCE` or `DIRECTIONAL` finding: open the
per-image detail, reproduce on one image with the analyzer directly, and write it up in
`reports/invariants-findings.md` with the transform, the delta, and a hypothesis. **Do not
change model code in this task** — findings only. If the blur ladder reports `NOT RUN`, say so:
it means no photo had wrinkle signal, and that is a data request back to the human.

**Done when.** `reports/invariants.json` + findings note committed; a one-line verdict at the
top ("N of M images passed every invariant").

### ~~T9 · Show the crop on the test page~~  `DONE 2026-09-15`

`serve/ui.html` age card: print `m.crop_regime` next to "±N yrs" as a tiny mono tag, and the
`_crop_regime` map in the footer where "5 of 5 models loaded" is. Zero logic change. Verify
with `node --check` on the extracted script (see how commit `17c353b` did it) and one v2 poll
replay.

---

## P2 — when the human says "VPS"

### T10 · Wire the VPS deploy  `[agent · blocked on the human's go]`

`deploy/Dockerfile.vps`, `docker-compose.yml`, `Caddyfile`, `.env.example` are scaffolded and
committed (`a7a37d3`) but untested. When told: build the image locally with `checkpoints/`
populated, `docker compose up`, hit `/health` through Caddy on a real domain, confirm
`storage_is_ephemeral: false` and that `DELETE /v2/subjects/x` survives a container restart.
Add a `deploy/README-vps.md` with the 10-line runbook. Add `.github/workflows/build-cpu.yml`
that builds `Dockerfile.vps` to GHCR (copy `build-and-push.yml`, swap the Dockerfile and tag).

### T11 · Unblock the confound heads  `[agent · low value · H4 runs]`

`notebooks/07-confound-detectors-celeba.ipynb` was trained on **Haar** crops (yunet.onnx was
not attached) and would be served YuNet crops. Fix in the notebook: add the detector backend
to the feature-cache key and `TRANSFORM_TAG` (else a rerun silently reuses the Haar features),
download yunet.onnx from the Space like nb-09 does, re-extract. Then serve only `glasses`,
`hat`, `facial_hair` (never the makeup flag — `ship_makeup=False` is in the checkpoint and
`reports/nb07-audit.md` says why). Wire as "this photo appears to show X" context, not a
correction. **Low priority**: nice for the demo, irrelevant to marks.

---

## P3 — only if there is time

### ~~T12 · Fast mode for crowds~~  `CLOSED 2026-09-16 - do not ship`

Measured: wrinkle at 512 px scores Dice **0.434** vs 0.620 at 1024 (-0.186, CI [-0.20, -0.17]),
far below the 0.55 floor. The structures a wrinkle is do not survive the downscale. No fast mode;
the queue's position + ETA is the crowd strategy. Stated in the wrinkle model card. Report it in
`/health.config` so the demo operator can see which mode is on.

### T13 · Promote winning Kaggle outputs to datasets  `[agent]`

`age-estimation-v3-serving-crop` (and v3b), `wrinkle-segmentation-1024`, `age-fairness-audit`
outputs live only in kernel output storage. Promote each to a dataset (`kaggle datasets create`)
so a notebook can attach by name and the weights survive a kernel being edited. Record the
dataset refs in `GUIDE.md §1`.

---

## Done (do not redo)

`eval/invariants.py` harness · queue with position/ETA · API keys, rate limit, delete/export,
retention · store-readiness docs · GitHub CI + keep-alive · age v3 serving-crop fix ·
"mild acne" display fix · fp16 metadata-loss fix · sharpness hint fix · `queue.py` rename ·
crop-regime tests (55) · v3b evaluated · **age ensemble v3+v3b, 4.146 → 4.071** · docs/04 v3 section · app.py removed · crop tag on test page ·
fairness audit ported to eval/fairness_audit.py and run on v3 · nb10 run: skin_type -> `full` (+5.4 pp), fast mode
closed (Dice 0.43) · stamp_crop_regime.py ·
eval/score_labelled.py with its own tests.
