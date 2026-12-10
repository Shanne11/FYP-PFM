from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .features import ensure_sparse, make_feature_transformer
from .io_utils import sha256_file, write_json
from .metrics import aligned_probabilities, classification_outputs, probability_column


MODEL_DESCRIPTIONS = {
    "A0": "Training-majority-class reference",
    "A1": "Structured metadata only",
    "A2": "Bank description with word TF-IDF",
    "A3": "Metadata and bank description with word TF-IDF",
    "A4": "Bank description with word and character TF-IDF",
    "A5": "Metadata and bank description with word and character TF-IDF",
}


@dataclass(frozen=True)
class RunSpec:
    model_id: str
    track: str


def default_run_specs() -> list[RunSpec]:
    specs = [RunSpec("A0", "common"), RunSpec("A1", "common")]
    for track in ("matched_budget", "equal_tuning"):
        specs.extend(RunSpec(model_id, track) for model_id in ("A2", "A3", "A4", "A5"))
    return specs


def _frame_for_partition(frame: pd.DataFrame, manifest: pd.DataFrame, partition: str) -> pd.DataFrame:
    identifiers = manifest.loc[manifest["partition"] == partition, "record_id"]
    order = pd.Index(identifiers)
    selected = frame.set_index("record_id").loc[order].reset_index()
    if not selected["record_id"].equals(identifiers.reset_index(drop=True)):
        raise AssertionError("Record order differs from the split manifest")
    return selected


def _probability_records(
    data: pd.DataFrame,
    probabilities: np.ndarray,
    predicted: np.ndarray,
    labels: list[str],
    run_id: str,
    seed: int,
    split_id: str,
    partition: str,
    model_id: str,
    track: str,
) -> pd.DataFrame:
    output = data.loc[:, ["record_id", "description_group_id", "category_normalized"]].copy()
    output = output.rename(columns={"category_normalized": "true_label"})
    output.insert(0, "run_id", run_id)
    output.insert(1, "seed", seed)
    output.insert(2, "split_id", split_id)
    output.insert(3, "partition", partition)
    output.insert(4, "model_id", model_id)
    output.insert(5, "comparison_track", track)
    output["predicted_label"] = predicted
    for index in range(len(labels)):
        output[probability_column(index)] = probabilities[:, index]
    return output


def _feature_metadata(preprocessor: object, matrix: object) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "actual_total_features": int(matrix.shape[1]),
        "matrix_is_sparse": bool(sparse.issparse(matrix)),
    }
    if hasattr(preprocessor, "named_transformers_"):
        for name in ("word", "char"):
            transformer = getattr(preprocessor, "named_transformers_", {}).get(name)
            if transformer is not None and hasattr(transformer, "vocabulary_"):
                metadata[f"{name}_vocabulary_size"] = int(len(transformer.vocabulary_))
        metadata["branch_weights"] = {
            str(key): float(value) for key, value in (preprocessor.transformer_weights or {}).items()
        }
    else:
        metadata["metadata_feature_count"] = int(matrix.shape[1])
    return metadata


def _fit_logistic(
    x_train: object,
    y_train: pd.Series,
    seed: int,
    c_value: float,
    class_weight: str | None,
) -> tuple[LogisticRegression, float, list[str]]:
    model = LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=500,
        tol=1e-4,
        random_state=seed,
    )
    started = time.perf_counter()
    captured: list[str] = []
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, y_train)
        captured = [str(record.message) for record in records if issubclass(record.category, ConvergenceWarning)]
    return model, time.perf_counter() - started, captured


def run_one(
    frame: pd.DataFrame,
    manifest: pd.DataFrame,
    label_universe: list[str],
    seed: int,
    spec: RunSpec,
    config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    split_id = f"template_disjoint_seed_{seed}"
    run_id = f"stage_a_{spec.model_id}_{spec.track}_seed_{seed}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    train = _frame_for_partition(frame, manifest, "train")
    validation = _frame_for_partition(frame, manifest, "validation")
    test = _frame_for_partition(frame, manifest, "test")
    y_train = train["category_normalized"].astype(str)
    y_validation = validation["category_normalized"].astype(str)
    y_test = test["category_normalized"].astype(str)

    if spec.model_id == "A0":
        majority_counts = y_train.value_counts()
        majority_count = majority_counts.max()
        majority_label = sorted(majority_counts[majority_counts == majority_count].index.tolist())[0]
        selected = {"majority_label": majority_label, "tie_rule": "lexicographically first among equal counts"}
        feature_info = {"actual_total_features": 0, "matrix_is_sparse": False}
        tuning = pd.DataFrame(
            [
                {
                    "run_id": run_id,
                    "model_id": spec.model_id,
                    "comparison_track": spec.track,
                    "seed": seed,
                    "configuration_index": 0,
                    "C": np.nan,
                    "class_weight": "not_applicable",
                    "validation_macro_f1": np.nan,
                    "validation_accuracy": np.nan,
                    "training_seconds": 0.0,
                    "convergence_warning_count": 0,
                    "convergence_warnings": "",
                }
            ]
        )
        validation_pred = np.repeat(majority_label, len(validation))
        test_pred = np.repeat(majority_label, len(test))
        validation_prob = np.zeros((len(validation), len(label_universe)), dtype=float)
        test_prob = np.zeros((len(test), len(label_universe)), dtype=float)
        majority_position = label_universe.index(majority_label)
        validation_prob[:, majority_position] = 1.0
        test_prob[:, majority_position] = 1.0
        inference_seconds = 0.0
        artifact = {"kind": "majority_reference", **selected, "labels": label_universe}
        model_path = run_dir / "model.joblib"
        joblib.dump(artifact, model_path)
    else:
        preprocessor = make_feature_transformer(spec.model_id, spec.track, config["feature_budgets"])
        preprocessing_started = time.perf_counter()
        x_train = preprocessor.fit_transform(train, y_train)
        x_validation = preprocessor.transform(validation)
        x_test = preprocessor.transform(test)
        preprocessing_seconds = time.perf_counter() - preprocessing_started
        if spec.model_id in {"A2", "A3", "A4", "A5"}:
            x_train = ensure_sparse(x_train)
            x_validation = ensure_sparse(x_validation)
            x_test = ensure_sparse(x_test)
        feature_info = _feature_metadata(preprocessor, x_train)
        feature_info["preprocessing_seconds"] = preprocessing_seconds

        attempts: list[dict[str, Any]] = []
        fitted: dict[tuple[float, str | None], LogisticRegression] = {}
        for index, combination in enumerate(config["logistic_grid"]):
            c_value = float(combination["C"])
            class_weight = combination["class_weight"]
            model, training_seconds, convergence = _fit_logistic(
                x_train, y_train, seed, c_value, class_weight
            )
            fitted[(c_value, class_weight)] = model
            raw_prob = model.predict_proba(x_validation)
            probability = aligned_probabilities(raw_prob, model.classes_, label_universe)
            prediction = model.predict(x_validation)
            validation_metrics, _, _ = classification_outputs(
                y_validation, prediction, probability, label_universe
            )
            attempts.append(
                {
                    "run_id": run_id,
                    "model_id": spec.model_id,
                    "comparison_track": spec.track,
                    "seed": seed,
                    "configuration_index": index,
                    "C": c_value,
                    "class_weight": "None" if class_weight is None else class_weight,
                    "validation_macro_f1": validation_metrics["macro_f1"],
                    "validation_accuracy": validation_metrics["accuracy"],
                    "validation_weighted_f1": validation_metrics["weighted_f1"],
                    "validation_predicted_categories": validation_metrics["predicted_category_count"],
                    "training_seconds": training_seconds,
                    "convergence_warning_count": len(convergence),
                    "convergence_warnings": " | ".join(convergence),
                }
            )
        tuning = pd.DataFrame(attempts)
        tuning["class_weight_tiebreak"] = tuning["class_weight"].map({"None": 0, "balanced": 1})
        selected_row = tuning.sort_values(
            ["validation_macro_f1", "validation_accuracy", "C", "class_weight_tiebreak"],
            ascending=[False, False, True, True],
            kind="mergesort",
        ).iloc[0]
        selected_weight = None if selected_row["class_weight"] == "None" else str(selected_row["class_weight"])
        model = fitted[(float(selected_row["C"]), selected_weight)]
        selected = {
            "C": float(selected_row["C"]),
            "class_weight": selected_weight,
            "selection_primary": "validation_macro_f1",
            "selection_secondary": "validation_accuracy",
            "tie_handling": "smaller C, then None before balanced",
            "validation_macro_f1": float(selected_row["validation_macro_f1"]),
            "validation_accuracy": float(selected_row["validation_accuracy"]),
        }
        inference_started = time.perf_counter()
        validation_pred = model.predict(x_validation)
        test_pred = model.predict(x_test)
        validation_prob = aligned_probabilities(model.predict_proba(x_validation), model.classes_, label_universe)
        test_prob = aligned_probabilities(model.predict_proba(x_test), model.classes_, label_universe)
        inference_seconds = time.perf_counter() - inference_started
        model_path = run_dir / "model.joblib"
        joblib.dump(
            {
                "preprocessor": preprocessor,
                "classifier": model,
                "label_universe": label_universe,
                "selected_config": selected,
                "model_id": spec.model_id,
                "track": spec.track,
            },
            model_path,
            compress=3,
        )

    validation_metrics, validation_per_class, validation_confusion = classification_outputs(
        y_validation, validation_pred, validation_prob, label_universe
    )
    test_metrics, test_per_class, test_confusion = classification_outputs(
        y_test, test_pred, test_prob, label_universe
    )
    training_labels = set(y_train)
    validation_metrics["unsupported_labels"] = sorted(set(y_validation) - training_labels)
    test_metrics["unsupported_labels"] = sorted(set(y_test) - training_labels)
    test_metrics["training_seconds_selected_configuration"] = float(
        tuning.loc[
            (tuning["C"].fillna(-1) == selected.get("C", -1))
            & (tuning["class_weight"] == ("None" if selected.get("class_weight") is None else selected.get("class_weight"))),
            "training_seconds",
        ].iloc[0]
        if spec.model_id != "A0"
        else 0.0
    )
    test_metrics["inference_seconds_validation_and_test"] = inference_seconds
    test_metrics["model_artifact_bytes"] = model_path.stat().st_size
    test_metrics["model_artifact_sha256"] = sha256_file(model_path)

    validation_records = _probability_records(
        validation, validation_prob, validation_pred, label_universe, run_id, seed, split_id,
        "validation", spec.model_id, spec.track
    )
    test_records = _probability_records(
        test, test_prob, test_pred, label_universe, run_id, seed, split_id,
        "test", spec.model_id, spec.track
    )
    validation_records.to_csv(run_dir / "validation_predictions.csv", index=False)
    test_records.to_csv(run_dir / "test_predictions.csv", index=False)
    tuning.drop(columns=["class_weight_tiebreak"], errors="ignore").to_csv(run_dir / "tuning_attempts.csv", index=False)
    validation_per_class.assign(partition="validation").to_csv(run_dir / "validation_per_class.csv", index=False)
    test_per_class.assign(partition="test").to_csv(run_dir / "test_per_class.csv", index=False)
    validation_confusion.to_csv(run_dir / "validation_confusion_matrix.csv", index=False)
    test_confusion.to_csv(run_dir / "test_confusion_matrix.csv", index=False)
    write_json(run_dir / "selected_config.json", selected)
    write_json(run_dir / "feature_metadata.json", feature_info)
    write_json(run_dir / "validation_metrics.json", validation_metrics)
    write_json(run_dir / "test_metrics.json", test_metrics)
    write_json(
        run_dir / "probability_mapping.json",
        {probability_column(index): label for index, label in enumerate(label_universe)},
    )
    write_json(
        run_dir / "run_config.json",
        {
            "run_id": run_id,
            "seed": seed,
            "split_id": split_id,
            "model_id": spec.model_id,
            "description": MODEL_DESCRIPTIONS[spec.model_id],
            "comparison_track": spec.track,
            "test_inspected_only_after_validation_selection": True,
            "selected_config": selected,
            "feature_metadata": feature_info,
        },
    )
    return {
        "run_id": run_id,
        "seed": seed,
        "model_id": spec.model_id,
        "comparison_track": spec.track,
        "validation_accuracy": validation_metrics["accuracy"],
        "validation_macro_f1": validation_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "test_predicted_categories": test_metrics["predicted_category_count"],
        "test_records": test_metrics["evaluated_records"],
        "model_artifact_bytes": test_metrics["model_artifact_bytes"],
    }


def run_stage_a(
    frame: pd.DataFrame,
    split_dir: Path,
    label_universe: list[str],
    config: dict[str, Any],
    output_root: Path,
    seeds: list[int],
) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        manifest = pd.read_csv(split_dir / f"split_seed_{seed}.csv")
        for spec in default_run_specs():
            print(f"Running seed={seed} model={spec.model_id} track={spec.track}", flush=True)
            rows.append(run_one(frame, manifest, label_universe, seed, spec, config, output_root))
    summary = pd.DataFrame(rows)
    summary.to_csv(output_root / "stage_a_run_summary.csv", index=False)
    return summary

