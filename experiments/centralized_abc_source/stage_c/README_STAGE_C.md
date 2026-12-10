# Stage C v1 — reliability gating and clarification query selection

Stage C extends the verified Stage B v2.1 frozen unified model. It implements post-response gating and pre-response query selection without altering historical Stage A or Stage B projects.

## Implemented workflow

```text
metadata + original bank description
  -> frozen no-note prediction
  -> pre-response query selection
  -> reveal a pre-collected genuine note only when selected and available
  -> same frozen model with the revealed note
  -> post-response gate
  -> final prediction
```

The empirical evaluation label is `OFFLINE PRE-COLLECTED-NOTE REPLAY`. It is not a live participant trial.

## Methods

- G0: retain the no-note prediction.
- G1: use the note-enhanced prediction only when a selected response is available.
- G2: validation-tuned transparent rule using note availability, lexical novelty and nonnegative confidence change.
- G3: learned post-response gate trained from leakage-safe outer-training OOF cases; implemented and engineering-tested, but not empirically claimed.
- Query selectors: no-query, seeded random, entropy, top-two margin and grouped-OOF learned benefit.
- Maximum budgets: 5%, 10%, 20% and 30%, with deterministic tie handling.

## Empirical status

`BLOCKED — GENUINE USER NOTES AND/OR INDEPENDENT REFERENCE LABELS UNAVAILABLE`

Synthetic fixtures test code mechanics only. They are never written as empirical accuracy results.

## Quick checks

```powershell
$Python = "C:\Users\thepr\anaconda3\python.exe"
& $Python -m pytest -q .\tests\test_stage_c_pipeline.py
& $Python .\run_stage_c_offline_replay.py --preflight-only
& $Python .\verify_stage_c_results.py
```

See `reports/STAGE_C_REPRODUCTION.md` for approved-data commands.
