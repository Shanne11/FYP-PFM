# Stage B Current — v2.1

This cleaned folder contains the frozen same-model B0/B1/B2 implementation, corrected probability-label mapping, schemas, validators, collection materials and synthetic engineering fixtures.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests collection_preparation\stage_b_phase2_v1\tests -q
.\.venv\Scripts\python.exe run_same_model_notes.py --preflight-only
```

## Current confirmed pilot update

`REAL_PILOT_31_CONFIRMED` is now the active exploratory Stage B/C dataset and
result package. It contains 31 owner-written Smart Notes and 31 category labels
separately confirmed by the transaction owners without model predictions. The
historical `REAL_PILOT_31` draft-label run is retained only for traceability and
must not be used for new analysis.

Exploratory pilot status: `COMPLETED AND INDEPENDENTLY VERIFIED`.

Formal empirical generalisation remains blocked by the small six-participant
sample, five-category coverage, failure of the combined participant-and-
description-template-disjoint split, and missing response-time/original
collection-timestamp evidence. Synthetic fixtures remain software tests only.

## Preserved v2.1 documentation

## Stage B v2.1 correction

This copy corrects multiclass log loss for explicit, potentially non-alphabetical probability-label order and extends the Stage B verifier to recompute log loss, ECE, Brier score and confidence changes. Historical Stage A outputs and the Stage B v2 project are not recalculated or overwritten.

This directory implements the supervisor's A–B–C protocol as a new experiment. It does not alter the historical BudgetWise, MoneyData, Section 16, federated-learning or PocketIQ evidence.

## Status

| Stage | Implemented | Tested | Executed | Independently verified | Empirical status |
|---|---|---|---|---|---|
| A — centralized A0–A5 | Yes | Yes | Yes, five seeds | Yes, 50 runs | Completed |
| B — genuine-note same-model comparison | Yes, complete runner | Yes with synthetic engineering fixtures | Preflight only | Fixture runner/verifier tested | Blocked: no approved genuine notes/reference-label process |
| C — gating and query selection | Yes | Yes with synthetic engineering fixtures | Preflight only | Leakage and budget logic tested | Blocked: no verified Stage B genuine-note evidence |

Synthetic fixtures test code paths only. They are not empirical Smart Note results.

## Source data

The immutable source workbook is expected at:

`..\data\raw\laramee26openBankTransactionData.xlsx`

Expected SHA-256:

`716eaf9ad4a3cf60dc9c9c8a20ed9a917c545a1b5f139f40ed91d2104faa3ff7`

The ZIP package excludes the workbook and background references. Obtain them through the controlled source package.

## Windows setup

From this directory:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

If `py` is unavailable, pass a Python 3.11/3.12 executable:

```powershell
.\scripts\setup_windows.ps1 -Python "C:\path\to\python.exe"
```

## Reproduction

Engineering smoke test:

```powershell
.\scripts\run_smoke_windows.ps1
```

### Test-environment dependencies

Two retained Stage A integration tests require controlled sibling inputs:

- `tests/test_data_and_splits.py::test_source_hash_and_stable_record_ids` requires `..\data\raw\laramee26openBankTransactionData.xlsx` with the frozen SHA-256.
- `tests/test_data_and_splits.py::test_frozen_manifests_are_group_disjoint` requires that workbook and the historical sibling `..\abc_experiment\outputs\splits\` manifests.

These tests are intentionally retained. If either dependency is absent, their failures are environmental dependency failures, not Stage B implementation failures. The Stage B-only suite can be run independently with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_notes_gating_selectors.py tests\test_stage_b_runner.py
```

Full Stage A, including independent verification:

```powershell
.\scripts\run_stage_a_windows.ps1
```

Direct commands:

```powershell
.\.venv\Scripts\python.exe audit_data.py
.\.venv\Scripts\python.exe make_splits.py
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe run_baselines.py --seeds 42 52 62 72 82
.\.venv\Scripts\python.exe evaluate_results.py
.\.venv\Scripts\python.exe verify_results.py
```

Stage B preflight requires a CSV conforming to `schemas\genuine_notes_schema.json`:

```powershell
.\scripts\run_stage_b_preflight_windows.ps1 `
  -Transactions "C:\controlled\stage_b_transactions.csv" `
  -Notes "C:\controlled\genuine_notes.csv" `
  -CollectionMetadata "C:\controlled\stage_b_collection_metadata.json"
```

After approved inputs pass preflight, the separate full launcher runs B0/B1/B2 and the independent verifier:

```powershell
.\scripts\run_stage_b_full_windows.ps1 `
  -Transactions "C:\controlled\stage_b_transactions.csv" `
  -Notes "C:\controlled\genuine_notes.csv" `
  -CollectionMetadata "C:\controlled\stage_b_collection_metadata.json"
```

The full runner additionally requires the explicit `--approved-empirical-run` gate. Templates are under `templates\`; collection controls are in `reports\STAGE_B_DATA_COLLECTION_PROTOCOL.md`. Controlled participant records must not be committed or placed in public result packages.

Rebuild only the v2.1 blocked-readiness package after tests, preflight and verification pass:

```powershell
.\.venv\Scripts\python.exe .\package_stage_b_v2_1.py
```

Stage C engineering preflight:

```powershell
.\scripts\run_stage_c_preflight_windows.ps1
```

## Stage A design

- Fixed seeds: 42, 52, 62, 72, 82.
- Template-disjoint 70/15/15 splits, assigned without labels.
- Fixed 29-category label universe after whitespace-only category normalization.
- A0 training-majority reference.
- A1 metadata; A2 word descriptions; A3 metadata+word descriptions; A4 word+character descriptions; A5 metadata+word+character descriptions.
- Logistic Regression grid: `C ∈ {0.1, 1, 10}` and `class_weight ∈ {None, balanced}`.
- Selection: validation Macro F1, validation accuracy, smaller C, then unweighted before balanced.
- The test set is evaluated only after validation selection.
- Matched budget: 1,000 total configured text features.
- Equal tuning: six classifier attempts for each method, with practical word/mixed text caps recorded in `configs\stage_a.json`.

The transaction description is bank context, not a genuine Smart Note. Stage A is centralized, not federated.

## Key outputs

- Audit: `outputs\audit\`
- Frozen splits: `outputs\splits\`
- Per-run models/predictions/configurations: `outputs\stage_a\stage_a_*`
- Aggregate results: `outputs\stage_a\AGGREGATE_RESULTS.csv`
- All tuning attempts: `outputs\stage_a\ALL_TUNING_ATTEMPTS.csv`
- Per-class results: `outputs\stage_a\ALL_TEST_PER_CLASS_METRICS.csv`
- Independent verification: `verification\VERIFICATION.txt`
- Consolidated interpretation: `reports\CONSOLIDATED_REPORT.md`
- Stage B readiness: `reports\STAGE_B_READINESS_AUDIT.md`
- Stage B collection protocol: `reports\STAGE_B_DATA_COLLECTION_PROTOCOL.md`
- Stage B independent verifier: `verify_stage_b_results.py`

Failed pre-freeze and runtime attempts are retained under `logs\failed_runs\`.

