from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.constants import RAW_WORKBOOK
from smartnote_abc.data import labelled_records, load_transactions
from smartnote_abc.splitting import create_split_manifests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=RAW_WORKBOOK)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "splits")
    args = parser.parse_args()
    frame = labelled_records(load_transactions(args.workbook.resolve()))
    summary = create_split_manifests(frame, args.output.resolve())
    print(f"Created {len(summary['summaries'])} template-disjoint manifests")


if __name__ == "__main__":
    main()

