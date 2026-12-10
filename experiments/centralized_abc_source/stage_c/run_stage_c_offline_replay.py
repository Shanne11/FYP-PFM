from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from run_same_model_notes import readiness_audit
from smartnote_abc.io_utils import sha256_file, write_json
from smartnote_abc.stage_c import run_stage_c_offline_replay


BLOCKED = "BLOCKED — GENUINE USER NOTES AND/OR INDEPENDENT REFERENCE LABELS UNAVAILABLE"


def write_blocked_status(audit: dict[str, object]) -> None:
    output = ROOT / "outputs" / "stage_c"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "STAGE_C_READINESS_AUDIT.json", audit)
    errors = "\n".join(f"- {item}" for item in audit.get("errors", []))
    (output / "STAGE_C_STATUS.md").write_text(
        "# Stage C status\n\n"
        f"**Empirical status: {BLOCKED}**\n\n"
        "The offline-replay implementation is available, but no genuine-note replay was executed. "
        "Engineering fixtures are software tests only.\n\n"
        "## Current blockers\n\n"
        f"{errors}\n\n"
        "Evaluation mode, when approved data exist: `OFFLINE PRE-COLLECTED-NOTE REPLAY`.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C offline pre-collected-note replay")
    parser.add_argument("--transactions", type=Path, default=ROOT / "data" / "stage_b_transactions.csv")
    parser.add_argument("--notes", type=Path, default=ROOT / "data" / "genuine_notes.csv")
    parser.add_argument("--collection-metadata", type=Path, default=ROOT / "data" / "stage_b_collection_metadata.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stage_c" / "empirical_v1")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82])
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--approved-empirical-run", action="store_true")
    args = parser.parse_args()

    audit = readiness_audit(
        args.transactions,
        args.notes,
        args.collection_metadata,
        empirical=True,
    )
    if not audit["ready"]:
        write_blocked_status(audit)
        print(BLOCKED)
        return
    print("Stage C genuine-note data preflight: PASS")
    if args.preflight_only:
        return
    if not args.approved_empirical_run:
        raise SystemExit(
            "Preflight passed, but offline replay requires --approved-empirical-run after documented approval review"
        )

    transactions = pd.read_csv(args.transactions)
    notes = pd.read_csv(args.notes)
    metadata = json.loads(args.collection_metadata.read_text(encoding="utf-8"))
    input_hashes = {
        "transactions_sha256": sha256_file(args.transactions),
        "notes_sha256": sha256_file(args.notes),
        "collection_metadata_sha256": sha256_file(args.collection_metadata),
    }
    configuration = run_stage_c_offline_replay(
        transactions,
        notes,
        metadata,
        args.output,
        seeds=args.seeds,
        empirical=True,
        input_hashes=input_hashes,
    )
    status_root = ROOT / "outputs" / "stage_c"
    status_root.mkdir(parents=True, exist_ok=True)
    (status_root / "STAGE_C_STATUS.md").write_text(
        "# Stage C status\n\n"
        "**Empirical status: COMPLETED — independent verification required before interpretation**\n\n"
        "Evaluation mode: `OFFLINE PRE-COLLECTED-NOTE REPLAY`\n\n"
        f"Output: `{args.output}`\n",
        encoding="utf-8",
    )
    print(json.dumps(configuration, indent=2))


if __name__ == "__main__":
    main()
