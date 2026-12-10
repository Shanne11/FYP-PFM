# Centralised ABC Experiment Source

This folder contains source code for the separate centralised A–B–C transaction-categorisation workflow. It is not the repository's Tier A federated-learning implementation and does not replace it.

## Included

- Stage A: audit, grouped splitting, baselines, evaluation and independent verification source.
- Stage B: frozen unified-model runner, schema, metrics, and independent verifier source.
- Stage C: gating, query selectors, offline replay, and independent verifier source.
- Relevant configs, tests, and documentation needed to understand the implementation.

## Excluded

Raw workbooks, real participant rows, Smart Notes, consent records, participant-level predictions, checkpoints, generated results, temporary logs, virtual environments and ZIP archives are excluded. To reproduce empirical results, obtain the authorized dataset separately and follow each stage's documented data-readiness checks.

Stage B/C empirical findings remain tied to the frozen source and prediction artifacts in the private research workspace. This source publication alone does not redistribute participant evidence or create a new empirical run.
