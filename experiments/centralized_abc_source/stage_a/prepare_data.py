from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.constants import RAW_WORKBOOK
from smartnote_abc.data import labelled_records, load_transactions


def main() -> None:
    output = ROOT / "outputs" / "audit" / "prepared_labelled_records.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    labelled_records(load_transactions(RAW_WORKBOOK)).to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()

