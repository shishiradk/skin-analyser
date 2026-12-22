# Model-improvement data and labeling plan

Status: proposed implementation plan, not an enabled collection feature. The current release does not retain submitted photos for training. Existing privacy copy remains accurate until the opt-in contribution flow is implemented and the notice is updated.

## 1. Product decision

Keep three purposes separate:

| Purpose | Proposed storage | User control |
| --- | --- | --- |
| Run this scan | Temporary processing and short-lived results | Existing analysis consent; no training permission implied |
| Personal dashboard/history | Account-owned scores and explicitly chosen saved photos | Separate history controls, export and deletion; future dashboard phase |
| Improve models | Private, consented research contributions and documented labels | Separate optional training contribution, withdrawal and contribution management |

A person can use the scan or future dashboard without donating photos. No preselected training box, bundled marketing consent, public face dataset, or silent retention of every camera frame. Initial collection should be limited to adult volunteers, with an explicit 18+ self-attestation and permission to contribute their own photo; this is not identity verification.

Consent-based research and deployed processing should be distinguished, and consent must be an informed affirmative choice that can be withdrawn. The applicable lawful basis and any additional requirements for health/biometric processing depend on jurisdiction and actual use; a face photo is not made anonymous by cropping or removing the name. Operator identity, jurisdiction, hosting region and the withdrawal policy must be decided before public collection. [ICO: lawfulness in AI](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/artificial-intelligence/guidance-on-ai-and-data-protection/how-do-we-ensure-lawfulness-in-ai/), [European Commission: freely given consent](https://commission.europa.eu/law/law-topic/data-protection/information-business-and-organisations/legal-grounds-processing-data_en).

## 2. Visitor flow

After the report, offer an optional **Help improve future scans** action, separate from analysis and dashboard saving:

1. Explain the specific purpose: internal development/evaluation of these facial analysis models, who can review the photo, whether commercial models are included, the proposed retention period, and how to withdraw. Do not promise that the visitor personally benefits from donating.
2. Show exactly which photo and fields will be contributed. Offer independent optional choices for questionnaire answers and demographic information; permit skipping them.
3. Require an affirmative training-contribution choice and the adult/self-photo attestation. Keep marketing, external dataset sharing and publication permission separate; do not enable external sharing in the first release.
4. Issue a versioned consent receipt and a private contribution identifier. Account users manage contributions in dashboard settings. An accountless flow needs a high-entropy recovery/withdrawal secret displayed once and stored hashed on the server; do not expose withdrawal through a predictable scan ID.
5. Upload the chosen photo to the dedicated contribution endpoint only after the receipt is issued. Confirm what was saved and provide **Withdraw contribution** immediately.

Suggested plain copy, subject to the actual policy: “Optional: contribute this photo and the answers you select to improve our facial analysis models. Authorized reviewers may examine the photo. This is separate from running your scan. You can withdraw your contribution in [control/link].” Supply the real retention/reviewer details alongside the choice; this is not final legal wording.

### Important constraint in this repository

`serve/api.py` currently decodes an upload and queues an array; `serve/store.py` keeps temporary results, not a recoverable image library. A `scan_id` cannot recover the original photo. The contribution flow must re-upload the still-selected browser file (`state.file`) or ask the visitor to choose it again. Do not change `/analyze` or `/v2/scans` to silently retain everybody's images.

Bind the contribution to a server-computed image digest and model/preprocessing version. Never trust a client-supplied score or model-version field as the original prediction. If the original job expired, run a separately recorded baseline on the contributed image rather than fabricating the original result.

## 3. What to collect

**Core contribution:** one selected photo; consent receipt; random participant/contribution identifiers; capture timestamp; server-computed hash; decoded dimensions; crop/normalization version; image-quality checks; capture source (camera/upload); and the baseline model/build versions and predictions in a separate record.

**Optional contextual answers:** filters/makeup, recent shiny products, glasses/occlusion, lighting setup, reported camera category, and a short skin-experience questionnaire. Record these as user reports, not verified facts. For age research, ask age in completed years at capture, not full birth date or identity documents. Do not collect contact books, GPS/EXIF locations, background identifiers, government IDs, face-recognition embeddings, or device fingerprints for this purpose.

**Optional representation audit:** coarse age band and a carefully explained self-reported skin-tone reference, if justified for evaluation. Do not infer ethnicity from a face or equate skin tone with ethnicity. Fitzpatrick sun-response categories must not be treated as a skin-colour label inferred from a selfie. Keep demographic answers access-controlled and separate from annotator views unless needed by the protocol.

Re-encode accepted images to strip EXIF/GPS and reject unsupported/oversized content. Preserve a short-lived encrypted raw capture only when explicitly covered and needed to reproduce the serving crop; prepare versioned face crops for review/training. Crops are still identifiable personal data. Record provenance, transformations, label origins and constraints in the dataset manifest. [NIST: measurement and data provenance](https://airc.nist.gov/airmf-resources/playbook/measure/).

## 4. Where labels come from

The main bottleneck is trustworthy labels, not the number of selfies.

| Target | Useful low-cost signal | Higher-trust reference | Training rule |
| --- | --- | --- | --- |
| Acne appearance/severity | User flags a suspected mismatch; optional symptom/context answers | Qualified reviewers independently grade assessable photos using one documented rubric; adjudicate disagreements | User feedback is a review request, not the severity label. Record unassessable views. Do not invent clinical grades from a single prediction. |
| Skin type | Structured questionnaire about oiliness, dryness and repeat experience | Defined assessment protocol, ideally repeated/partner-supervised and, where appropriate, paired objective measurements | Self-report remains a weak label. A selfie alone cannot establish an objective skin type or hydration measurement. |
| Wrinkles | User flags a doubtful result | Trained annotators mark visible wrinkle regions under a written protocol; qualified review for ordinal severity; neutral-expression capture | Store masks and severity separately, with uncertainty. Do not confuse hair, creases from expression, shadows and wrinkles. |
| Shine/oily regions | User reports shine or product application | Expert masks for **visible shine**; paired calibrated sebum measurements if the target is actual surface oil | Image shine, geometric T-zone proxies and physical oil are different targets. Keep their names and labels separate. |
| Age | Optional self-reported age in years | Consented partner-attested chronological age without importing full DOB/identity documents | Self-report is not verified age. Reviewer guesses are **perceived age**, a different target that must never be mixed silently. |

### Fix taxonomy mismatch before collecting labels

The current acne output has four legacy labels (`mild`, `moderate`, `severe`, `very_severe`), not a five-point clear-to-severe clinical scale. A reviewer protocol may use a scale such as IGA only after an appropriate expert defines it. Store the canonical rubric/version independently, retain `clear`, `uncertain` and `not_assessable` states where appropriate, and document any justified mapping. Do not map “clear” into “mild” just to fit the existing model. A new class scheme may require a new model head and API schema version. The FDA acne guidance discusses IGA in a drug-evaluation context; it does not validate this product. [FDA acne guidance](https://www.fda.gov/files/drugs/published/Acne-Vulgaris---Establishing-Effectiveness-of-Drugs-Intended-for-Treatment.pdf).

Likewise, questionnaire answers such as combination skin must not be forced into the current three-class oily/dry/normal classifier. Preserve the original answer and decide whether it is usable for that model, excluded, or part of a future expanded taxonomy. Sensitivity is a separate reported attribute, not automatically a skin-type class.

## 5. Annotation workflow

- **Gold:** documented reference protocol, independent qualified review, and adjudication; instrument-backed labels where the target requires a physical measurement. “Gold” does not mean every target is clinically established from a photo.
- **Silver:** structured self-report or a single trained reviewer; retain source and uncertainty, and use only in experiments appropriate to that trust level.
- **Bronze:** existing model predictions, pseudo-labels and machine-assisted proposals. Keep them separate; they are not ground truth and cannot be used to prove the model improved.

For the pilot, use two independent raters on a calibration set and difficult cases, with a designated adjudicator. Keep initial gold raters blind to model predictions. Measure agreement before scaling: weighted agreement for ordinal grades, per-class confusion, and mask agreement for segmentation. Include repeat labeling and independently labeled control examples to detect drift. Record who labeled what, protocol version, image view, uncertainty, disagreement and adjudication history.

Do not ask “Was the predicted acne grade correct?” and promote the tap directly into a training label. Collect “What seems wrong?” as feedback, then route the case for review. If expert budget is unavailable, start with consented capture and weak-label research; do not present weak labels as clinical truth or rush an automatic retraining loop.

## 6. Proposed private architecture

```text
Scan/result UI
  ├─ service processing → short-lived scan result
  └─ explicit contribution choice → consent receipt + short-lived upload authorization
       → private quarantine object store
       → decode/safety/EXIF removal + digest binding + quality triage
       → accepted private photo/crop store
       → blinded annotation queue → reviewed/adjudicated labels
       → versioned dataset manifest + participant-level split
       → training run → frozen evaluation → human release decision
```

Use private S3-compatible object storage for images/masks and PostgreSQL for consent, labels, assignments and manifests. Use TLS, managed encryption keys, least-privilege service roles, authenticated annotation sessions, short-lived signed reads, an access audit trail and separate keys/roles for collection, annotation and training. No public bucket, image URLs in logs, public Hugging Face training-photo repo, or unrestricted annotator access. Third-party annotation/AI services require an explicit reviewed processor arrangement and accurate disclosure before any transfer.

Apply authentication or contribution-recovery authorization to every read/withdrawal operation. Never enable the existing subject-history endpoints as a substitute for per-user authorization. Gate uploads by quota, purpose-specific receipt, file size/type, digest and ingestion status. Detect duplicates and suspicious submissions; human review must occur before data can enter an approved training manifest. Treat user text, client metadata and labels as untrusted data.

### Proposed tables (not yet implemented)

| Table | Essential fields |
| --- | --- |
| `participants` | random ID, account/recovery binding, enrollment source, adult attestation |
| `consent_events` | participant ID, exact purpose, notice/text hash and version, event timestamp, granted/withdrawn state, retention statement, receipt ID |
| `contributions` | participant/receipt IDs, image digest, private object keys, capture/context metadata, consent eligibility, triage/review state |
| `assets` | contribution ID, raw/crop/mask role, transform version, checksum, creation/expiry/deletion timestamps |
| `baseline_predictions` | contribution ID, server model/checkpoint/build version, preprocess/crop version, output snapshot; never a gold label |
| `annotation_tasks` | assignment, required reviewer role, blinded status, protocol/version, timestamps |
| `labels` | target/taxonomy/version, value/units/mask reference, label source and trust level, annotator, uncertainty, assessability and adjudication |
| `dataset_versions` / `dataset_members` | immutable manifest checksum, eligible contribution and label snapshots, participant split, sampling policy, revocation status |
| `training_runs` / `model_releases` | dataset version, code/weights/preprocess hashes, configuration, evaluation report, approval and rollback target |
| `deletion_jobs` | receipt/contribution IDs, derivative references, dataset/model dependencies, primary/backup completion evidence |

Consent history is append-only with minimal proof retained where justified; withdrawal changes current eligibility immediately. A task or dataset entry cannot rely on a stale copied `training_allowed=true` boolean.

Before enabling contributions, update the homepage, Privacy page, capture notice and consent wording together. Replace blanket non-retention statements with the accurate distinction: ordinary scans are not retained for training; separately contributed photos have an explicit purpose and retention period. Do not advertise optional donation before the backend and withdrawal flow actually work.

## 7. Quality, sampling and data-poisoning controls

Put poor captures in a quality-failure cohort, not in severity training with fabricated labels. Collect a rejected photo only if the visitor separately chooses to contribute that specific image for quality research; never retain all live frames. Label blur, too-small face, lighting, occlusion and not-assessable states.

Within the consented pool, prioritize uncertain and disagreeing predictions for review, but keep a representative random sample too. Otherwise active learning produces a biased dataset of failures and cannot estimate typical performance. Track sampling policy and provenance. Recruitment should cover supported cameras, lighting, ages and voluntarily reported skin-tone groups; do not infer fairness from total photo count.

Use enrollment/participant identifiers to keep repeat captures together. Exact/perceptual duplicate checks can help find copied images without building a face-identification system. Do not claim that live capture proves identity, liveness or authenticity. Review synthetic/reused/poisoned samples, annotator consistency and suspicious feedback before training eligibility.

## 8. Retention and withdrawal — proposed defaults to review

Propose a 30-day maximum quarantine/raw-recapture window and a 12-month maximum for accepted contribution photos/labels, with earlier deletion on withdrawal and no silent indefinite renewal. These are design proposals, not current published commitments or statements of legal sufficiency.

Withdrawal should immediately block new annotation, exports, dataset snapshots and training use. Aim to erase primary photos and derivatives within 7 days operationally; define an applicable legal response process and a bounded backup-expiry window, proposed at 30 days. Store deletion tombstones so restoring a backup cannot resurrect withdrawn data. Keep only appropriately justified minimal receipt/audit evidence, not the image itself.

Dataset versions and model releases must record dependencies so a withdrawn contribution can be traced. **Do not promise that deleting a file automatically removes its influence from trained weights.** Define a legally and technically reviewed model-retirement/retraining/unlearning process before collection, including what happens if a released model contains recoverable personal data. If withdrawal cannot be honored under the chosen consent design, change that design before collecting; do not hide the limitation in small print. [ICO: valid consent and withdrawal](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/lawful-basis/consent/what-is-valid-consent/).

## 9. Training and evaluation rules

Split by **participant**, not photo; group repeat sessions/near-duplicates and prevent overlap with existing evaluation sources. A proposed initial split is 70/15/15 by participant, stratified where sample sizes permit. Lock validation/test sets before experiments, restrict test access and use a separately recruited external cohort before broad performance claims. Small cohorts cannot establish demographic fairness.

Use the exact serving crop, colour handling and image-quality rules during training/evaluation; record the existing model crop-regime metadata. Inspect licences and reuse rights for all existing/public datasets before commercial reuse; public download availability is not a licence or contributor-consent check.

Track task-appropriate metrics: macro-F1/per-class recall and calibration for skin type; ordinal error/weighted agreement and severe under-calls for acne; Dice/IoU and boundary/ordinal performance for wrinkle or visible-shine masks; MAE and age-band errors for chronological age. Physical oil claims require the paired physical target, not only mask overlap.

Evaluate camera **false accepts and false rejects**, including lighting/skin-tone groups, as well as downstream model errors. Report sample sizes and uncertainty per subgroup. Choose non-inferiority/improvement gates in advance; do not repeatedly tune on the test set. Release only when the agreed aggregate, per-task and subgroup gates pass, with a rollback image and accurate model card. [NIST: measurement and evaluation](https://airc.nist.gov/airmf-resources/playbook/measure/), [NIST: sequestered evaluation data](https://pages.nist.gov/ai-technology-evaluation/).

## 10. Implementation sequence

1. **Define the programme:** target taxonomy, reviewer protocol, purposes, operator/jurisdictions, eligible adults, retention/withdrawal, processors and a realistic reviewer budget. Audit existing dataset rights. Do not collect new training photos before this is ready.
2. **Build contribution infrastructure:** separate consent receipt and upload APIs, private storage, triage, contribution settings and working withdrawal/deletion. Add failure-path/security tests before enabling the feature.
3. **Pilot labeling:** recruit approximately 100–200 adult volunteers with 1–3 chosen captures each. This is a pipeline/annotation pilot, not a claim of sufficient data for all five models or fairness validation. Double-label a calibration subset and revise ambiguous instructions.
4. **Build the annotation console and dataset registry:** blinded review, adjudication, label provenance, participant splits, eligibility checks and reproducible manifests. Start with the best-supported target rather than retraining all models from weak labels.
5. **Train a candidate and evaluate:** compare against the current pinned baseline using independent labels, holdout groups, calibration and quality-gate error rates. Document failure modes and stop criteria.
6. **Controlled release:** approved candidate, monitored small rollout, rollback and updated privacy/model documentation. Keep training contribution optional. Connect the later dashboard to contribution management without conflating it with personal saved history.

Suggested ownership: product/operator for purposes and notices; privacy/legal review for the applicable collection and withdrawal basis; security/backend for private ingestion and access; qualified annotation lead for protocols and label QA; ML for sampling/training/evaluation; QA for consent, erasure, leakage, poisoning and release regression tests.

## 11. Launch gate for this feature

Before the contribution button is enabled, demonstrate: an unconsented image cannot enter storage; receipt/version and image digest are bound; private URLs expire; unauthorized reviewers cannot read images; a withdrawal blocks in-flight annotation/training and removes derivatives; restored backups do not reintroduce deleted material; participant splits prevent leakage; and no pseudo-label can enter a gold evaluation set.

The immediate output of this task is this plan. Training-photo collection, consent changes, annotation tooling and automatic retraining have **not** been activated.
