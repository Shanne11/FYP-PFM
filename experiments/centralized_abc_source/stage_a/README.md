# Stage A Final Evidence

This folder preserves the completed centralized A0–A5 experiment and its template-disjoint five-seed evidence. No model was retrained during cleanup.

- Run preserved-results verification: `python verify_results.py`
- Run engineering tests: `python -m pytest tests -q`
- Final outputs: `outputs/stage_a/`
- Frozen splits: `outputs/splits/`
- Audit: `outputs/audit/`
- A0, A3/A5 and weak-category follow-up evidence: `outputs/followup_diagnostics/` and `reports/followup/`

The six follow-up CSVs originate from the V2 diagnostic analysis; their report files are byte-identical to the reports retained in verified V4. Original integrated manifests remain under `verification/original/`.

