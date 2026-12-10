from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.audit import run_audit
from smartnote_abc.constants import RAW_WORKBOOK


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=RAW_WORKBOOK)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "audit")
    args = parser.parse_args()
    audit = run_audit(args.workbook.resolve(), args.output.resolve())
    print(f"Audit complete: {audit['records']['total']} rows; SHA-256 verified")


if __name__ == "__main__":
    main()

