from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.baselines import run_stage_a
from smartnote_abc.constants import RAW_WORKBOOK, SEEDS
from smartnote_abc.data import labelled_records, load_transactions
from smartnote_abc.io_utils import environment_snapshot, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stage_a")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "stage_a.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    frame = labelled_records(load_transactions(RAW_WORKBOOK))
    labels = sorted(frame["category_normalized"].astype(str).unique().tolist())
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "label_mapping.json", {str(index): label for index, label in enumerate(labels)})
    write_json(args.output / "environment.json", environment_snapshot())
    write_json(args.output / "frozen_stage_a_config.json", config)
    summary = run_stage_a(
        frame,
        ROOT / "outputs" / "splits",
        labels,
        config,
        args.output,
        args.seeds,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

