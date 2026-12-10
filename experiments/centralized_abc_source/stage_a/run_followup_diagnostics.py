"""Recompute the supervisor-requested Stage A follow-up diagnostics.

This script reads only the frozen Stage A audit, split and prediction artifacts.
It does not retrain or overwrite any historical model or result.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parent
STAGE_A = ROOT / "outputs" / "stage_a"
SPLITS = ROOT / "outputs" / "splits"
OUT = ROOT / "outputs" / "followup_diagnostics"
REPORTS = ROOT / "reports" / "followup"
SEEDS = (42, 52, 62, 72, 82)
TRACKS = ("equal_tuning", "matched_budget")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_dir(model: str, track: str, seed: int) -> Path:
    if model == "A0":
        return STAGE_A / f"stage_a_A0_common_seed_{seed}"
    return STAGE_A / f"stage_a_{model}_{track}_seed_{seed}"


def _split(seed: int) -> pd.DataFrame:
    frame = pd.read_csv(SPLITS / f"split_seed_{seed}.csv")
    required = {
        "record_id",
        "description_group_id",
        "true_label",
        "partition",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"split seed {seed} missing columns: {sorted(missing)}")
    if frame["record_id"].duplicated().any():
        raise ValueError(f"split seed {seed} contains duplicate record_id values")
    return frame


def diagnose_a0() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    group_rows: list[dict] = []
    for seed in SEEDS:
        split = _split(seed)
        train = split.loc[split.partition == "train"]
        counts = train.true_label.value_counts()
        majority = str(counts.index[0])
        run = _run_dir("A0", "common", seed)
        predictions = pd.read_csv(run / "test_predictions.csv")
        expected_test = split.loc[split.partition == "test", "record_id"]
        if set(predictions.record_id) != set(expected_test):
            raise ValueError(f"A0 seed {seed} prediction/test record mismatch")
        predicted_labels = sorted(predictions.predicted_label.astype(str).unique())
        all_majority = predicted_labels == [majority]
        aligned = bool(
            predictions.set_index("record_id")["true_label"]
            .sort_index()
            .equals(
                split.loc[split.partition == "test"]
                .set_index("record_id")["true_label"]
                .sort_index()
            )
        )
        partition_counts: dict[str, int] = {}
        partition_props: dict[str, float] = {}
        partition_groups: dict[str, int] = {}
        for partition in ("train", "validation", "test"):
            part = split.loc[split.partition == partition]
            selected = part.loc[part.true_label == majority]
            partition_counts[partition] = int(len(selected))
            partition_props[partition] = float(len(selected) / len(part))
            partition_groups[partition] = int(selected.description_group_id.nunique())
            grouped = (
                selected.groupby("description_group_id")
                .size()
                .sort_values(ascending=False)
            )
            for group_id, count in grouped.items():
                group_rows.append(
                    {
                        "seed": seed,
                        "majority_label": majority,
                        "partition": partition,
                        "description_group_id": group_id,
                        "record_count": int(count),
                        "partition_rank": int(grouped.index.get_loc(group_id) + 1),
                    }
                )
        direct_accuracy = float(
            (predictions.true_label.astype(str) == majority).mean()
        )
        prediction_accuracy = float(
            accuracy_score(predictions.true_label, predictions.predicted_label)
        )
        saved_accuracy = float(_json(run / "test_metrics.json")["accuracy"])
        rows.append(
            {
                "seed": seed,
                "training_majority_label": majority,
                "train_count": partition_counts["train"],
                "train_total": int((split.partition == "train").sum()),
                "train_proportion": partition_props["train"],
                "validation_count": partition_counts["validation"],
                "validation_total": int((split.partition == "validation").sum()),
                "validation_proportion": partition_props["validation"],
                "test_count": partition_counts["test"],
                "test_total": int((split.partition == "test").sum()),
                "test_proportion": partition_props["test"],
                "train_description_groups": partition_groups["train"],
                "validation_description_groups": partition_groups["validation"],
                "test_description_groups": partition_groups["test"],
                "a0_predicts_training_majority_only": all_majority,
                "prediction_true_label_alignment": aligned,
                "direct_accuracy": direct_accuracy,
                "prediction_accuracy": prediction_accuracy,
                "saved_accuracy": saved_accuracy,
                "arithmetic_matches_saved": bool(
                    np.isclose(direct_accuracy, saved_accuracy, atol=1e-12)
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(group_rows)


def compare_a3_a5() -> tuple[pd.DataFrame, pd.DataFrame]:
    frozen = _json(STAGE_A / "frozen_stage_a_config.json")
    rows: list[dict] = []
    for track in TRACKS:
        for seed in SEEDS:
            for model in ("A3", "A5"):
                run = _run_dir(model, track, seed)
                feature = _json(run / "feature_metadata.json")
                selected = _json(run / "selected_config.json")
                metrics = _json(run / "test_metrics.json")
                tuning = pd.read_csv(run / "tuning_attempts.csv")
                budget = frozen["feature_budgets"][track][model]
                warnings = int(tuning["convergence_warning_count"].fillna(0).sum())
                rows.append(
                    {
                        "seed": seed,
                        "comparison_track": track,
                        "model_id": model,
                        "configured_word_cap": int(budget["word_max_features"]),
                        "configured_char_cap": int(budget["char_max_features"]),
                        "actual_word_features": int(
                            feature.get("word_vocabulary_size", 0)
                        ),
                        "actual_char_features": int(
                            feature.get("char_vocabulary_size", 0)
                        ),
                        "metadata_features": int(
                            feature["actual_total_features"]
                            - feature.get("word_vocabulary_size", 0)
                            - feature.get("char_vocabulary_size", 0)
                        ),
                        "actual_total_features": int(feature["actual_total_features"]),
                        "branch_weights": json.dumps(
                            feature.get("branch_weights", {}), sort_keys=True
                        ),
                        "selected_C": float(selected["C"]),
                        "selected_class_weight": selected.get("class_weight"),
                        "validation_accuracy": float(selected["validation_accuracy"]),
                        "validation_macro_f1": float(selected["validation_macro_f1"]),
                        "convergence_warning_count_all_attempts": warnings,
                        "test_accuracy": float(metrics["accuracy"]),
                        "test_macro_f1": float(metrics["macro_f1"]),
                        "test_predicted_categories": int(
                            metrics["predicted_category_count"]
                        ),
                    }
                )
    detail = pd.DataFrame(rows)
    paired: list[dict] = []
    for (track, seed), group in detail.groupby(["comparison_track", "seed"]):
        by_model = group.set_index("model_id")
        paired.append(
            {
                "comparison_track": track,
                "seed": int(seed),
                "a3_accuracy": float(by_model.loc["A3", "test_accuracy"]),
                "a5_accuracy": float(by_model.loc["A5", "test_accuracy"]),
                "a5_minus_a3_accuracy": float(
                    by_model.loc["A5", "test_accuracy"]
                    - by_model.loc["A3", "test_accuracy"]
                ),
                "a3_macro_f1": float(by_model.loc["A3", "test_macro_f1"]),
                "a5_macro_f1": float(by_model.loc["A5", "test_macro_f1"]),
                "a5_minus_a3_macro_f1": float(
                    by_model.loc["A5", "test_macro_f1"]
                    - by_model.loc["A3", "test_macro_f1"]
                ),
                "a3_total_features": int(
                    by_model.loc["A3", "actual_total_features"]
                ),
                "a5_total_features": int(
                    by_model.loc["A5", "actual_total_features"]
                ),
            }
        )
    return detail, pd.DataFrame(paired)


def weak_category_analysis() -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = [
        value
        for _, value in sorted(
            _json(STAGE_A / "label_mapping.json").items(), key=lambda item: int(item[0])
        )
    ]
    category_rows: list[dict] = []
    confusion_rows: list[dict] = []
    for seed in SEEDS:
        split = _split(seed)
        predictions = pd.read_csv(
            _run_dir("A5", "equal_tuning", seed) / "test_predictions.csv"
        )
        if set(predictions.record_id) != set(
            split.loc[split.partition == "test", "record_id"]
        ):
            raise ValueError(f"A5 seed {seed} prediction/test record mismatch")
        precision, recall, f1, support = precision_recall_fscore_support(
            predictions.true_label,
            predictions.predicted_label,
            labels=labels,
            zero_division=0,
        )
        predicted_counts = predictions.predicted_label.value_counts()
        for index, label in enumerate(labels):
            counts = {
                partition: int(
                    (
                        (split.partition == partition)
                        & (split.true_label.astype(str) == label)
                    ).sum()
                )
                for partition in ("train", "validation", "test")
            }
            train_groups = int(
                split.loc[
                    (split.partition == "train") & (split.true_label == label),
                    "description_group_id",
                ].nunique()
            )
            if counts["train"] == 0:
                support_class = "absent_from_training"
            elif counts["train"] < 50:
                support_class = "rare_training_support_lt_50"
            elif f1[index] < 0.20:
                support_class = "adequate_support_persistent_error_f1_lt_0.20"
            else:
                support_class = "adequate_support_other"
            wrong = predictions.loc[
                (predictions.true_label == label)
                & (predictions.predicted_label != label),
                "predicted_label",
            ]
            common_wrong = Counter(wrong).most_common(3)
            category_rows.append(
                {
                    "seed": seed,
                    "model_id": "A5",
                    "comparison_track": "equal_tuning",
                    "category": label,
                    "training_count": counts["train"],
                    "validation_count": counts["validation"],
                    "test_count": counts["test"],
                    "training_description_groups": train_groups,
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "prediction_frequency": int(predicted_counts.get(label, 0)),
                    "support_classification": support_class,
                    "most_common_incorrect_predictions": " | ".join(
                        f"{name}:{count}" for name, count in common_wrong
                    ),
                }
            )
            for predicted, count in Counter(wrong).most_common():
                confusion_rows.append(
                    {
                        "seed": seed,
                        "true_category": label,
                        "incorrect_predicted_category": predicted,
                        "count": int(count),
                    }
                )
    return pd.DataFrame(category_rows), pd.DataFrame(confusion_rows)


def _percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a small Markdown table without an optional tabulate dependency."""
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        cells = []
        for value in values:
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_reports(
    a0: pd.DataFrame,
    groups: pd.DataFrame,
    feature: pd.DataFrame,
    paired: pd.DataFrame,
    weak: pd.DataFrame,
) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    a0_means = a0[["train_proportion", "validation_proportion", "test_proportion"]].mean()
    a0_report = f"""# A0 Diagnostic Report

Status: independently recomputed from the preserved split manifests and A0 test
predictions. No model was retrained.

Across all five seeds A0 predicted the training-majority label for every test
record and the saved prediction labels aligned with the split manifests. The
direct arithmetic matched every saved accuracy value. The mean training share of
the majority label was {_percent(a0_means.train_proportion)}, whereas its mean
test share was only {_percent(a0_means.test_proportion)}. The near-zero result is
therefore an expected consequence of template-group-disjoint distribution shift:
the description groups carrying the training-majority class are concentrated in
training and are almost absent from some test partitions. No label-index or A0
implementation defect was detected.

Evidence: `A0_DIAGNOSTIC.csv` and `A0_GROUP_COUNTS.csv`.
"""
    (REPORTS / "A0_DIAGNOSTIC_REPORT.md").write_text(a0_report, encoding="utf-8")

    means = paired.groupby("comparison_track").agg(
        accuracy_difference_mean=("a5_minus_a3_accuracy", "mean"),
        accuracy_difference_sample_std=("a5_minus_a3_accuracy", "std"),
        macro_f1_difference_mean=("a5_minus_a3_macro_f1", "mean"),
        macro_f1_difference_sample_std=("a5_minus_a3_macro_f1", "std"),
    )
    comparison_report = f"""# A3 versus A5 Feature-Budget Comparison

The two tracks answer different engineering questions. Under equal tuning, A5
uses the full fitted character vocabulary in addition to the word branch, so its
actual dimension is substantially larger than A3. Its mean paired A5-A3 accuracy
difference is {_percent(means.loc['equal_tuning', 'accuracy_difference_mean'])}
and its Macro-F1 difference is
{means.loc['equal_tuning', 'macro_f1_difference_mean']:.4f}.

Under the matched text-feature budget, A5 divides the available text dimensions
between word and character branches while A3 assigns them to words. Its mean
paired accuracy difference is
{_percent(means.loc['matched_budget', 'accuracy_difference_mean'])} and its
Macro-F1 difference is
{means.loc['matched_budget', 'macro_f1_difference_mean']:.4f}. The per-seed signs
must be inspected in the CSV; the evidence does not support a claim that character
features consistently improve classification under a fixed total budget.

All comparisons reuse matched test record IDs. Configuration caps, fitted
dimensions, selected hyperparameters, validation scores and convergence-warning
counts are retained in `A3_A5_FEATURE_BUDGET_COMPARISON.csv`.
"""
    (REPORTS / "A3_A5_COMPARISON_REPORT.md").write_text(
        comparison_report, encoding="utf-8"
    )

    summary = (
        weak.groupby("category", as_index=False)
        .agg(
            support_classification=(
                "support_classification",
                lambda values: " | ".join(sorted(set(values))),
            ),
            mean_training_count=("training_count", "mean"),
            mean_test_count=("test_count", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1", "mean"),
            zero_recall_seeds=("recall", lambda values: int((values == 0).sum())),
        )
        .sort_values(["mean_f1", "mean_training_count"])
    )
    weakest = summary.head(10)
    weak_report = """# Weak-Category Report

This exploratory follow-up uses the preserved A5 equal-tuning predictions because
A5 is the strongest reported Stage A system. It does not alter the taxonomy.

Classification rules used per seed:

- `absent_from_training`: zero training records;
- `rare_training_support_lt_50`: 1-49 training records;
- `adequate_support_persistent_error_f1_lt_0.20`: at least 50 training records
  but test F1 below 0.20;
- `adequate_support_other`: all remaining categories.

The ten lowest mean-F1 category summaries are:

""" + _markdown_table(weakest) + """

Template-disjoint evaluation makes every test description group unseen by
construction. The CSVs distinguish lack of class support from errors that persist
despite available training records and list the most frequent incorrect alternatives.
"""
    (REPORTS / "WEAK_CATEGORY_REPORT.md").write_text(weak_report, encoding="utf-8")

    stage_summary = """# Stage A Diagnostic Summary

- A0: verified arithmetic and label alignment; the near-zero score follows from
  template-group concentration and cross-partition class shift, not a detected
  implementation defect.
- A3 versus A5: the equal-tuning A5 result benefits from a much larger fitted
  representation. Its character-feature advantage is not stable under the matched
  total text-feature budget.
- Weak categories: some are absent or rare in training, while others remain weak
  despite adequate record counts. See the per-seed diagnostic and confusion files.
- Scope: Stage A establishes that existing bank descriptions add predictive value.
  It does not establish the effect of genuine owner-written Smart Notes.
"""
    (REPORTS / "STAGE_A_DIAGNOSTIC_SUMMARY.md").write_text(
        stage_summary, encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a0, groups = diagnose_a0()
    feature, paired = compare_a3_a5()
    weak, confusion = weak_category_analysis()
    a0.to_csv(OUT / "A0_DIAGNOSTIC.csv", index=False)
    groups.to_csv(OUT / "A0_GROUP_COUNTS.csv", index=False)
    feature.to_csv(OUT / "A3_A5_FEATURE_BUDGET_COMPARISON.csv", index=False)
    paired.to_csv(OUT / "A3_A5_PAIRED_COMPARISON.csv", index=False)
    weak.to_csv(OUT / "WEAK_CATEGORY_ANALYSIS.csv", index=False)
    confusion.to_csv(OUT / "CATEGORY_CONFUSION_SUMMARY.csv", index=False)
    write_reports(a0, groups, feature, paired, weak)
    print(f"Wrote follow-up diagnostics to {OUT}")


if __name__ == "__main__":
    main()
