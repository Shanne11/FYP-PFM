from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .constants import SEEDS, TARGET_PROPORTIONS
from .grouping import assert_group_disjoint, assign_group_disjoint_partitions, overlap_count
from .io_utils import write_json


def create_split_manifests(
    labelled: pd.DataFrame,
    output_dir: Path,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    total_rows = len(labelled)
    total_groups = labelled["description_group_id"].nunique()
    for seed in seeds:
        manifest = labelled.loc[
            :,
            [
                "record_id",
                "source_excel_row",
                "Transaction Number",
                "description_group_id",
                "category_normalized",
            ],
        ].copy()
        manifest = manifest.rename(columns={"category_normalized": "true_label"})
        manifest["seed"] = seed
        manifest["split_id"] = f"template_disjoint_seed_{seed}"
        manifest["partition"] = assign_group_disjoint_partitions(labelled, seed, TARGET_PROPORTIONS)
        assert_group_disjoint(manifest)
        if manifest["record_id"].duplicated().any():
            raise AssertionError("Duplicate record IDs in split manifest")

        split_path = output_dir / f"split_seed_{seed}.csv"
        manifest.to_csv(split_path, index=False)
        counts = manifest.groupby("partition").agg(records=("record_id", "size"), groups=("description_group_id", "nunique"))
        labels_by_partition = {
            partition: sorted(manifest.loc[manifest["partition"] == partition, "true_label"].unique().tolist())
            for partition in TARGET_PROPORTIONS
        }
        overlap = {
            "train_validation": overlap_count(
                manifest.loc[manifest["partition"] == "train", "description_group_id"],
                manifest.loc[manifest["partition"] == "validation", "description_group_id"],
            ),
            "train_test": overlap_count(
                manifest.loc[manifest["partition"] == "train", "description_group_id"],
                manifest.loc[manifest["partition"] == "test", "description_group_id"],
            ),
            "validation_test": overlap_count(
                manifest.loc[manifest["partition"] == "validation", "description_group_id"],
                manifest.loc[manifest["partition"] == "test", "description_group_id"],
            ),
        }
        summary = {
            "seed": seed,
            "split_id": f"template_disjoint_seed_{seed}",
            "records": {
                partition: {
                    "count": int(counts.loc[partition, "records"]),
                    "fraction": float(counts.loc[partition, "records"] / total_rows),
                }
                for partition in TARGET_PROPORTIONS
            },
            "groups": {
                partition: {
                    "count": int(counts.loc[partition, "groups"]),
                    "fraction": float(counts.loc[partition, "groups"] / total_groups),
                }
                for partition in TARGET_PROPORTIONS
            },
            "description_group_overlap": overlap,
            "labels_by_partition": labels_by_partition,
            "unsupported_validation_labels": sorted(set(labels_by_partition["validation"]) - set(labels_by_partition["train"])),
            "unsupported_test_labels": sorted(set(labels_by_partition["test"]) - set(labels_by_partition["train"])),
        }
        write_json(output_dir / f"split_seed_{seed}_summary.json", summary)
        summaries.append(summary)

    overall = {
        "split_type": "description-template-group-disjoint",
        "group_rule_uses_labels": False,
        "target_proportions": TARGET_PROPORTIONS,
        "seeds": list(seeds),
        "summaries": summaries,
    }
    write_json(output_dir / "split_summary.json", overall)
    return overall

