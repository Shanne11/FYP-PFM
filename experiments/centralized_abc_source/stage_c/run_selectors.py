from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    output = ROOT / "outputs" / "stage_c"
    output.mkdir(parents=True, exist_ok=True)
    status = """# Stage C query-selection status

**Empirical status: BLOCKED — VERIFIED STAGE B GENUINE-NOTE EVIDENCE UNAVAILABLE**

No-query, random, entropy, top-two margin and grouped out-of-fold learned-benefit selection are implemented for matched maximum budgets of 5%, 10%, 20% and 30%. The selector feature boundary excludes unrevealed notes, future responses and reference labels. Automated tests use explicitly synthetic engineering fixtures only.

The original ACTM is not included because its exact historical implementation and settings are not present in this new package. No new selector is labelled as the original ACTM.
"""
    (output / "SELECTOR_STATUS.md").write_text(status, encoding="utf-8")
    print("Stage C selector empirical evaluation: BLOCKED")


if __name__ == "__main__":
    main()

