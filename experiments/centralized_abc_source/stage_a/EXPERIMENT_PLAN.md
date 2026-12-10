# Full experiment plan: centralized classification, Smart Notes and selective clarification

Status: proposed research protocol and implementation specification. No experiments
were executed during preparation. All settings below are recommendations, not
established optimal parameters or promises of improvement.

## 1. Dataset decision and research scope
Use laramee26openBankTransactionData.xlsx for Stage A. Do not replace it merely
because another research report recommends a different dataset. A replacement or
additional dataset must address a documented need: genuine notes, trustworthy
reference labels, real participant identifiers or external validation.

The preceding conversation reported 6,567 records, 6,543 labelled records, 24 missing
labels, 30 raw category strings and 29 after trimming whitespace, and 908 distinct
bank descriptions. These are prior reported observations, not newly recomputed
statistics in this package. WorkBuddy must recompute and save all counts.

The workbook has transaction number, date, type, description, debit, credit,
balance, category and location fields. It has no identified genuine-note field or
real user identifier. Confirm the actual schema before implementation.

The Gemini report's inability to read a workbook is not proof that the workbook is
corrupt. Audit this original file directly. Do not substitute an imagined schema.

Dates have mixed representations and unresolved interpretation questions. Preserve
raw values and type information. Do not silently swap day/month to make a plausible
sequence. Do not use dates as primary features or publish chronological results
until provenance and conversion are checked. Begin with description-group splits.

Keep three stages separate:
A. Centralized metadata and existing-bank-description comparisons.
B. Genuine user-note benefit, including a frozen same-model comparison.
C. Post-response gating and pre-response query selection.
Federated learning is a separate later extension. Do not pool original thesis,
PocketIQ deployment, historical V1/V1.1/V1.2 and new results.

## 2. Inputs and feature whitelist
Define M as basic structured metadata:
- Transaction Type;
- Debit Amount and Credit Amount;
- amount-missing indicators;
- debit/credit direction.

Predefine numeric handling, including a suitable log1p transformation for nonnegative
amounts. Audit negative values before applying any transformation; preserve and
report them rather than forcing them to zero. Fit imputation/scaling on training
only. Distinguish missing amounts from genuine zero amounts.

Define D as Transaction Description: existing bank context.
Define N as an independently collected user purpose note: not present in this workbook.

Exclude Category from predictors: it is the target. Exclude Transaction Number:
use it only for traceability. Balance and location are separate sensitivity analyses,
not initial inputs. Audit whether location was available at prediction time or
added later. Exclude date until the date audit is resolved.

For genuine notes, the pre-note baseline X must include M + D. Do not hide the bank
description and then claim its reintroduction is a genuine Smart Note benefit.

## 3. Stage A model matrix
Use multiclass Logistic Regression as the initial common classifier.
A0: training-majority class reference.
A1: M only.
A2: D with word TF-IDF.
A3: M + D with word TF-IDF.
A4: D with word + character TF-IDF.
A5: M + D with word + character TF-IDF.

Primary contrasts:
- A3 minus A1: system-level benefit of adding existing bank descriptions.
- A4 minus A2: representation benefit for description-only prediction.
- A5 minus A3: representation benefit for the same complete input set.

These separately trained models compare prediction systems. They do not isolate
instantaneous information gain within a fixed model.

If historical word-level source/configuration is available, reproduce it accurately
as a separate reference. If unavailable, implement a clearly labelled NEW word
baseline. Do not infer that an observed vocabulary size of 37 was a configured cap.

Suggested initial text configuration:
- Word TF-IDF: ngram_range=(1,2).
- Character TF-IDF: analyzer=char_wb, ngram_range=(3,5).
- Sparse feature combination; avoid accidental densification.

Add two distinct comparisons:
1. Matched total text-feature budget for word versus mixed representation.
2. Equal tuning opportunity for each method's practical best configuration.
Record the actual vocabulary size, feature budget and branch weights. Set budget
values before test evaluation after checking local memory; do not invent an optimal
budget or silently give one method a larger tuning search.

Do not add SVD, a 105-dimensional restriction, logit adjustment, neural networks,
gating or benefit selection to the initial matrix. Each is a later isolated change.

## 4. Data preparation and provenance
Keep data/raw immutable. Save SHA-256, sheet names, row counts, schema, dtypes,
missingness, amount anomalies, raw/trimmed label counts and exclusion reasons.
Create a stable record_id from source row provenance. Never use it as a predictor.

Trim category whitespace. Do not merge semantically different categories without
an explicitly documented new task definition. Keep missing-label records separately;
exclude them from supervised training and labelled evaluation, not from the raw file.
Do not delete difficult classes. Do not automatically reclassify Amazon or split
compound labels such as Services/Home Improvement. The initial target is the
workbook's original category system, not a universal purpose taxonomy.

Report rare classes and unsupported test classes. Do not repeatedly search seeds
until rare classes land in training. Do not silently exclude unseen test classes.
Audit exact duplicates and describe their treatment. Similar descriptions are not
necessarily duplicate transactions. Never deduplicate based on test performance.

## 5. Splits and leakage control
Primary evaluation: description-template-group-disjoint splits.
Build group IDs without target labels:
- lowercase;
- collapse whitespace;
- predeclared punctuation normalization;
- fixed normalization of clearly variable transaction identifiers;
- preserve raw, normalized and grouped descriptions for review.

Inspect group samples for over-merging and under-merging before scoring models.
Freeze the rule. Describe the result as template-disjoint, not necessarily merchant-
disjoint: a text rule cannot establish true merchant identity by itself.

Target train/validation/test proportions: 70/15/15 by groups. Record actual row and
group proportions. Use fixed seeds 42,52,62,72,82. Save manifests once and reuse them
for every method. Each description group must appear in one partition per split.
Different seeded test sets may overlap; they are not independent new datasets.

Secondary random-row evaluation is supplementary, not the headline result.
Chronological evaluation starts only after the date audit passes. Do not combine
these different evaluation environments into one aggregate score.

Fit TF-IDF, imputation, scaling, feature selection, class weights, resampling and
any later dimensionality reduction on training only. Use validation for tuning.
Use test labels only for final scoring. Keep labels out of feature builders and
selection functions. Use pipelines where practical.

## 6. Stage A implementation and tuning sequence
Implement an audit first, then a smoke test, then full A0-A5 runs.
Smoke test checks reading, feature whitelist, no label leakage, group integrity,
record/prediction alignment, probability-column order, sparse matrices and output
persistence. It is a pipeline check, not performance evidence.

Suggested small common grid:
C in [0.1,1,10]; class_weight in [None,balanced].
Select by validation Macro-F1; use accuracy as secondary. Predefine tie handling,
convergence settings and equal tuning budgets. Log convergence warnings rather
than ignoring them. Save all attempted configurations and validation scores.

For each split, train on its training partition and choose settings on its validation
partition. Preserve this boundary for all five splits. Freeze each selected model
before scoring its test partition. Do not tune on averaged test performance.

Save best_config.json, split_manifest.csv, label_mapping.json, environment.txt,
model artifacts and logs. Record dependency versions, operating system, hardware,
source revision and random states. Measure actual runtime; do not promise seconds.

If test results prompt a design change, create a new version and mark the previous
test evidence as inspected/exploratory. Independent confirmation requires new
unseen evidence or a defensible predeclared outer evaluation, not a new random seed
on the same already inspected records.

## 7. Stage B genuine-note collection
Stage B is blocked until independent genuine notes and suitable reference labels
exist. WorkBuddy must not fabricate them.

Use transactions that participants can genuinely explain, under applicable approval,
consent and data-protection requirements. A third party guessing the purpose of a
public transaction supplies inferred annotation, not genuine owner clarification.
For genuine clarification, prefer independently collected participant transactions.

Suggested question:
What was this transaction mainly used for? Please describe the goods, service,
or purpose briefly. You may skip if you do not remember.

Do not show reference categories, model predictions, confidence or answer hints.
Record record_id, participant_id, note_text, note_status, question_type,
response_time and collection_timestamp. Distinguish answered, skipped, unknown,
unconfirmed and no response. Do not infer response time from note length.

Begin with a pilot; plan confirmatory sample size using observed discordance,
clustering and the intended effect. A fixed count such as 300 or 500 is not an
automatic statistical guarantee. Split by participant when assessing new-user
generalization. If studying future transactions of known users, use a separate
validated temporal design and state the different question.

Establish reference labels using a predeclared taxonomy and an assessment process
blind to model predictions. Retain original and adjudicated labels. Flag disputed
or mixed-purpose records and report exclusions. Do not relabel to improve scores.
Direct category confirmation is a separate user-correction intervention, not free
purpose-note evidence. No labels or category definitions may generate note text.

## 8. Frozen same-model note experiment
Retain separately trained X and X+N systems as system-level comparisons.
The primary immediate-note comparison uses one model f(X,note) supporting missing
notes. Train with note missingness, initially proposing 50% note dropout; choose
any changes using training/validation only. Hide notes, not bank descriptions.

Fit note vectorizers on training notes only. Use empty note plus missing indicator.
If duplicating each training row into note-present/note-absent variants, adjust
weights so duplication does not unintentionally double a transaction's influence.
Keep all variants of a transaction in the same partition.

At test time:
before = f(X, empty_note)
after = f(X, actual_note)
Freeze classifier, vectorizers, scalers and label mapping. No fit, partial_fit,
calibration update, vocabulary update or label-dependent adaptation between them.
Save before/after fingerprints and prove equality.

Report three references:
- dedicated X-only model;
- unified model without notes;
- unified model with notes.
A weak unified no-note model can exaggerate its own apparent gain. Do not hide a
loss relative to the dedicated baseline. This is a fixed-model input intervention,
not by itself a randomized estimate of human interaction effectiveness.

## 9. Metrics, pairing and uncertainty
Primary classification endpoints: Macro-F1 and Accuracy. Also save per-class
precision/recall/F1/support, confusion matrices, predicted class coverage, unseen
training-class counts, log loss, training/inference time and artifact size.

Fix the label universe. Report Macro-F1 over all predefined labels with explicit
zero-division handling; optionally add a separately labelled training-supported
class metric. Do not compute each model's macro score over only its predictions.

For notes, save transitions:
Wrong->Correct; Correct->Wrong; Correct->Correct; Wrong->Wrong.
Net correction = (Wrong->Correct - Correct->Wrong)/evaluated records.
Report all-test, answered-only and queried-only denominators, harm rate and net
corrections per query. For skipped/no-response cases retain the original prediction
in system-level evaluation. Do not remove them to inflate benefit.

Accuracy 70% to 75% is +5 percentage points, not an unspecified 5% improvement.
A 5-10 percentage-point target is aspirational, never a required result.

Use paired predictions on the same records and splits. For template-group results,
bootstrap description groups; for genuine-note results, prioritize participant-
cluster bootstrap. Save resampling settings and 95% intervals. Report every seed,
mean and standard deviation. Do not pool overlapping seeded tests as independent
records. Predeclare primary contrasts; mark other comparisons exploratory.

## 10. Stage C gating and benefit selection
Start only after Stage B is implemented, verified and interpretable. If benefit is
uncertain or negative, report it and investigate without claiming success.

Gating G is AFTER a response: whether to use an available note.
Compare G0 never use, G1 always use, G2 simple rule, then G3 learned gate.
Candidate features: missingness, redundancy, new purpose information, prediction
conflict and validated probability changes. Longer or more confident is not
necessarily better. Choose thresholds on validation only. Gates do not guarantee
zero harmful changes.

Benefit selector B is BEFORE a response: whether to ask.
Compare no query, random, entropy, margin, original ACTM if reproducible, and learned
net-benefit selection. Suggested maximum budgets: 5%,10%,20%,30%. Match budgets,
record actual queries and retain no-response outcomes. Define tie handling and
random seeds. Do not use unrevealed note content, length, response or reference
label as selector inputs. ACTM without recoverable original settings must be
labelled a reimplementation.

Learn benefit targets from out-of-fold predictions INSIDE training data:
+1 Wrong->Correct; -1 Correct->Wrong; 0 other.
The classifier producing a record's target must not have trained on that record
or its grouped/participant equivalents. Keep outer test data completely separate.
Document selector training, calibration and tuning boundaries. In-sample fitted
utility is not evidence of generalizable query benefit.

Pre-collected notes may support hidden-note offline acquisition replay. Call it
OFFLINE REPLAY, not an actual live interaction trial. Live interaction additionally
requires measured reply rate, skips, time and burden. Do not fabricate cost values.

## 11. Stress tests and later federated work
Separate stress tests: missing, redundant, irrelevant, misleading, long-uninformative
and short-informative notes. Artificial notes must be labelled synthetic stress
inputs and excluded from genuine-user effectiveness estimates. Never generate
helpful notes from target labels and report them as real clarification.

Federated entry criteria: stable labels/data, no unexplained prediction collapse,
reproducible centralized performance, auditable note benefit, separated immediate
and training effects, and independently evaluated gating/selection.

Later compare FedAvg, validated notes, selector, original weighting and new weighting
one main change at a time. Match clients, initialization, rounds, samples and budgets.
Report global and client help/harm. Artificial workbook partitions are simulated
clients, not real-user federation. Immediate note utility does not establish that a
client update benefits other users. Keep deployment and research models distinct.

## 12. Responsibilities and implementation entrypoints
Shannell: field/provenance/date/label checks; group review; approved note collection;
methodological decisions; interpretation of positive, negative and uncertain findings.
WorkBuddy: code, fixed splits, baseline execution, logging, paired statistics,
frozen-model checks, later G/B implementation and draft reports.
WorkBuddy must not fabricate genuine notes, labels, identities or guaranteed gains.

Suggested scripts to IMPLEMENT, not included as working code:
audit_data.py; prepare_data.py; make_splits.py; run_baselines.py;
run_same_model_notes.py; run_gating.py; run_selectors.py;
evaluate_results.py; verify_results.py.

Create an independent verifier that reloads predictions, recomputes metrics,
checks split/group integrity, validates probability alignment and frozen fingerprints,
and fails loudly on discrepancies. Do not remove checks to make a run pass.

## 13. Deliverables and interpretation
Deliver audit JSON, cleaning log, label map, split manifests, group audit, baseline
metrics, per-class metrics, per-record predictions, note transitions, selector-budget
results, configs, model artifacts, source, tests, logs, environment and report.
Use templates as schemas only: blank rows are not completed evidence.

Prediction records include run_id, seed, split_id, record_id, description_group_id,
true_label, predicted_label and class probabilities. Notes add note_status,
selected_for_query, gate_decision, prediction_before, prediction_after and transition.
Save probability label order explicitly, not just unlabeled arrays.

The report must answer:
1. Does bank description add value?
2. Does word+character improve over word features?
3. Does improvement survive template-disjoint evaluation?
4. How much do genuine notes help and harm?
5. Does the unified no-note model lose performance?
6. Does gating reduce harm?
7. Does selection beat random at equal budgets?
8. Which findings remain proxy, exploratory or unverified?

Keep failures and negative results. Distinguish implemented, executed, independently
verified, blocked and proposed work. No publication-readiness certification or
accuracy promise follows from merely completing this package.

## Source pointers
These support background and leakage boundaries, not claims of new experimental gains:
- [Dataset source](https://data.mendeley.com/datasets/dnxtg6n4rv)
- [Scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html)
- [GroupShuffleSplit documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
