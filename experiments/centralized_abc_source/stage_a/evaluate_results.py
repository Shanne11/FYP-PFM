from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.baselines import default_run_specs
from smartnote_abc.constants import SEEDS


BOOTSTRAP_REPLICATES = 500


def _load_run_rows() -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        for spec in default_run_specs():
            run_id = f"stage_a_{spec.model_id}_{spec.track}_seed_{seed}"
            run_dir = ROOT / "outputs" / "stage_a" / run_id
            validation = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
            test = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
            selected = json.loads((run_dir / "selected_config.json").read_text(encoding="utf-8"))
            feature = json.loads((run_dir / "feature_metadata.json").read_text(encoding="utf-8"))
            rows.append(
                {
                    "run_id": run_id,
                    "seed": seed,
                    "model_id": spec.model_id,
                    "comparison_track": spec.track,
                    "validation_accuracy": validation["accuracy"],
                    "validation_macro_f1": validation["macro_f1"],
                    "test_accuracy": test["accuracy"],
                    "test_macro_f1": test["macro_f1"],
                    "test_weighted_f1": test["weighted_f1"],
                    "test_log_loss": test["log_loss"],
                    "test_predicted_categories": test["predicted_category_count"],
                    "test_records": test["evaluated_records"],
                    "unsupported_test_labels": " | ".join(test["unsupported_labels"]),
                    "model_artifact_bytes": test["model_artifact_bytes"],
                    "training_seconds": test["training_seconds_selected_configuration"],
                    "inference_seconds": test["inference_seconds_validation_and_test"],
                    "selected_C": selected.get("C"),
                    "selected_class_weight": selected.get("class_weight"),
                    "actual_total_features": feature["actual_total_features"],
                    "word_vocabulary_size": feature.get("word_vocabulary_size", 0),
                    "char_vocabulary_size": feature.get("char_vocabulary_size", 0),
                }
            )
    return pd.DataFrame(rows)


def _aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "test_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "test_log_loss",
        "test_predicted_categories",
        "training_seconds",
        "inference_seconds",
        "model_artifact_bytes",
    ]
    records = []
    for keys, group in summary.groupby(["model_id", "comparison_track"], sort=True):
        row = {"model_id": keys[0], "comparison_track": keys[1], "seeds": len(group)}
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sample_std"] = group[metric].std(ddof=1)
        records.append(row)
    return pd.DataFrame(records)


def _model_predictions(model_id: str, track: str, seed: int) -> pd.DataFrame:
    run_id = f"stage_a_{model_id}_{track}_seed_{seed}"
    return pd.read_csv(ROOT / "outputs" / "stage_a" / run_id / "test_predictions.csv")


def _paired_contrasts(summary: pd.DataFrame) -> pd.DataFrame:
    definitions = [
        ("A3-A1", "A3", "A1"),
        ("A4-A2", "A4", "A2"),
        ("A5-A3", "A5", "A3"),
    ]
    rows = []
    for track in ("matched_budget", "equal_tuning"):
        for seed in SEEDS:
            for name, newer, reference in definitions:
                new_row = summary.query(
                    "seed == @seed and model_id == @newer and comparison_track == @track"
                ).iloc[0]
                reference_track = "common" if reference == "A1" else track
                old_row = summary.query(
                    "seed == @seed and model_id == @reference and comparison_track == @reference_track"
                ).iloc[0]
                rows.append(
                    {
                        "contrast": name,
                        "comparison_track": track,
                        "seed": seed,
                        "accuracy_difference": new_row["test_accuracy"] - old_row["test_accuracy"],
                        "macro_f1_difference": new_row["test_macro_f1"] - old_row["test_macro_f1"],
                        "weighted_f1_difference": new_row["test_weighted_f1"] - old_row["test_weighted_f1"],
                        "predicted_category_difference": new_row["test_predicted_categories"]
                        - old_row["test_predicted_categories"],
                    }
                )
    return pd.DataFrame(rows)


def _group_bootstrap(labels: list[str]) -> pd.DataFrame:
    definitions = [
        ("A3-A1", "A3", "A1"),
        ("A4-A2", "A4", "A2"),
        ("A5-A3", "A5", "A3"),
    ]
    rows = []
    for track_index, track in enumerate(("matched_budget", "equal_tuning")):
        for seed in SEEDS:
            for contrast_index, (name, newer, reference) in enumerate(definitions):
                reference_track = "common" if reference == "A1" else track
                new = _model_predictions(newer, track, seed)
                old = _model_predictions(reference, reference_track, seed)
                if set(new["record_id"]) != set(old["record_id"]):
                    raise AssertionError(f"Unpaired test records for {name}, seed {seed}, {track}")
                merged = new[["record_id", "description_group_id", "true_label", "predicted_label"]].merge(
                    old[["record_id", "predicted_label"]],
                    on="record_id",
                    suffixes=("_new", "_old"),
                    validate="one_to_one",
                )
                groups = merged["description_group_id"].unique()
                rng = np.random.default_rng(100000 + seed * 10 + track_index * 3 + contrast_index)
                accuracy_differences = []
                macro_differences = []
                grouped_indices = {
                    group: merged.index[merged["description_group_id"] == group].to_numpy()
                    for group in groups
                }
                for _ in range(BOOTSTRAP_REPLICATES):
                    sampled_groups = rng.choice(groups, size=len(groups), replace=True)
                    indices = np.concatenate([grouped_indices[group] for group in sampled_groups])
                    sample = merged.loc[indices]
                    accuracy_differences.append(
                        accuracy_score(sample["true_label"], sample["predicted_label_new"])
                        - accuracy_score(sample["true_label"], sample["predicted_label_old"])
                    )
                    macro_differences.append(
                        f1_score(
                            sample["true_label"],
                            sample["predicted_label_new"],
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        )
                        - f1_score(
                            sample["true_label"],
                            sample["predicted_label_old"],
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        )
                    )
                rows.append(
                    {
                        "contrast": name,
                        "comparison_track": track,
                        "seed": seed,
                        "resampling_unit": "description_group_id",
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "accuracy_difference_ci_low": float(np.quantile(accuracy_differences, 0.025)),
                        "accuracy_difference_ci_high": float(np.quantile(accuracy_differences, 0.975)),
                        "macro_f1_difference_ci_low": float(np.quantile(macro_differences, 0.025)),
                        "macro_f1_difference_ci_high": float(np.quantile(macro_differences, 0.975)),
                    }
                )
    return pd.DataFrame(rows)


def _combined_tuning() -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        for spec in default_run_specs():
            run_id = f"stage_a_{spec.model_id}_{spec.track}_seed_{seed}"
            frame = pd.read_csv(ROOT / "outputs" / "stage_a" / run_id / "tuning_attempts.csv")
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _combined_per_class() -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        for spec in default_run_specs():
            run_id = f"stage_a_{spec.model_id}_{spec.track}_seed_{seed}"
            frame = pd.read_csv(ROOT / "outputs" / "stage_a" / run_id / "test_per_class.csv")
            frame.insert(0, "run_id", run_id)
            frame.insert(1, "seed", seed)
            frame.insert(2, "model_id", spec.model_id)
            frame.insert(3, "comparison_track", spec.track)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _format_metric(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def main() -> None:
    output = ROOT / "outputs" / "stage_a"
    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    labels = list(json.loads((output / "label_mapping.json").read_text(encoding="utf-8")).values())
    summary = _load_run_rows()
    aggregate = _aggregate(summary)
    contrasts = _paired_contrasts(summary)
    bootstrap = _group_bootstrap(labels)
    tuning = _combined_tuning()
    per_class = _combined_per_class()
    summary.to_csv(output / "SEED_RESULTS.csv", index=False)
    aggregate.to_csv(output / "AGGREGATE_RESULTS.csv", index=False)
    contrasts.to_csv(output / "PAIRED_CONTRASTS.csv", index=False)
    bootstrap.to_csv(output / "GROUP_BOOTSTRAP_INTERVALS.csv", index=False)
    tuning.to_csv(output / "ALL_TUNING_ATTEMPTS.csv", index=False)
    per_class.to_csv(output / "ALL_TEST_PER_CLASS_METRICS.csv", index=False)

    table_rows = []
    for row in aggregate.sort_values(["comparison_track", "model_id"]).itertuples(index=False):
        table_rows.append(
            f"| {row.model_id} | {row.comparison_track} | "
            f"{_format_metric(row.test_accuracy_mean, row.test_accuracy_sample_std)} | "
            f"{_format_metric(row.test_macro_f1_mean, row.test_macro_f1_sample_std)} | "
            f"{_format_metric(row.test_weighted_f1_mean, row.test_weighted_f1_sample_std)} | "
            f"{row.test_predicted_categories_mean:.2f} |"
        )
    contrast_summary = (
        contrasts.groupby(["contrast", "comparison_track"])[["accuracy_difference", "macro_f1_difference"]]
        .agg(["mean", "std"])
    )
    contrast_lines = []
    for (contrast, track), row in contrast_summary.iterrows():
        contrast_lines.append(
            f"- **{contrast}, {track}:** accuracy {row[('accuracy_difference', 'mean')]:+.4f} "
            f"± {row[('accuracy_difference', 'std')]:.4f}; Macro F1 "
            f"{row[('macro_f1_difference', 'mean')]:+.4f} ± {row[('macro_f1_difference', 'std')]:.4f}."
        )
    stage_a_report = f"""# Stage A centralized template-disjoint results

## Scope

These are new centralized Logistic Regression baselines on the supplied workbook. They do not reproduce an unavailable historical implementation and are not federated-learning results. All five predefined seeds use fixed description-template-group-disjoint train/validation/test manifests. Hyperparameters were selected on validation Macro F1 before test scoring.

## Held-out test results across five seeds

| Model | Track | Accuracy (mean ± sample SD) | Macro F1 | Weighted F1 | Predicted categories |
|---|---|---:|---:|---:|---:|
{chr(10).join(table_rows)}

The fixed label universe contains 29 whitespace-normalized non-empty workbook categories. Several categories have only one or two records and are absent from some training splits; their test performance is retained as zero rather than removed from Macro F1.

## Predeclared paired contrasts

{chr(10).join(contrast_lines)}

The matched-budget track caps both word-only and mixed text representations at 1,000 total text features. The equal-tuning track gives every representation the same six Logistic Regression tuning attempts while using practical text caps (word up to 4,000; mixed word up to 4,000 plus character up to 12,000). Actual fitted vocabulary sizes are recorded per run.

## Interpretation

- **Existing bank-description value:** A3 is compared with A1 on identical split records. The description is existing bank context, not a genuine Smart Note.
- **Word and character representation:** A4−A2 and A5−A3 distinguish description representation changes from adding the description itself. Results differ by seed and feature-budget track; negative differences are retained.
- **Template-disjoint generalization:** every reported test record belongs to a description group absent from that seed's train and validation partitions.
- **Uncertainty:** `GROUP_BOOTSTRAP_INTERVALS.csv` contains 500-replicate 95% intervals using description groups as resampling units for each seed and contrast. Overlapping seeded test partitions are not treated as independent datasets, and five seeds are not a proof of statistical significance.

## Boundaries

Stage A does not evaluate genuine Smart Notes, interaction, gating, query selection, federated learning or PocketIQ. Test partitions were inspected only after each validation-selected configuration was frozen; these results are therefore held-out within this new protocol, but any future design change motivated by them must be labelled exploratory.
"""
    (report_dir / "STAGE_A_RESULTS.md").write_text(stage_a_report, encoding="utf-8")
    print(aggregate[["model_id", "comparison_track", "test_accuracy_mean", "test_macro_f1_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()

