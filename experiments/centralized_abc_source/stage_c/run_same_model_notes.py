from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.io_utils import sha256_file
from smartnote_abc.metrics import aligned_probabilities, classification_outputs, probability_column
from smartnote_abc.notes import (
    NEUTRAL_QUESTION,
    PRIMARY_REFERENCE_STATUSES,
    DedicatedXModel,
    UnifiedOptionalNoteModel,
    build_note_training_variants,
    make_participant_group_split,
    merge_stage_b_inputs,
    transition_labels,
    validate_collection_metadata,
    validate_genuine_note_schema,
)


BLOCKED_HEADING = "BLOCKED — GENUINE USER NOTES AND/OR INDEPENDENT REFERENCE LABELS UNAVAILABLE"


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1"})


def readiness_audit(
    transactions_path: Path | None,
    notes_path: Path | None,
    metadata_path: Path | None,
    *,
    empirical: bool,
) -> dict[str, Any]:
    paths = {"transactions": transactions_path, "notes": notes_path, "collection_metadata": metadata_path}
    report: dict[str, Any] = {
        "empirical_requested": empirical,
        "files": {},
        "errors": [],
        "warnings": [],
        "ready": False,
    }
    for name, path in paths.items():
        exists = path is not None and path.exists()
        report["files"][name] = {
            "path": str(path) if path else None,
            "exists": exists,
            "sha256": sha256_file(path) if exists else None,
        }
        if not exists:
            report["errors"].append(f"Missing {name} input")
    if report["errors"]:
        return report
    try:
        transactions = pd.read_csv(transactions_path)
        notes = pd.read_csv(notes_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        report["errors"].append(f"Input parsing failed: {type(exc).__name__}: {exc}")
        return report
    report["rows"] = {"transactions": len(transactions), "notes": len(notes)}
    report["errors"].extend(validate_collection_metadata(metadata, empirical=empirical))
    report["errors"].extend(validate_genuine_note_schema(notes, require_empirical_labels=empirical))
    try:
        merged = merge_stage_b_inputs(transactions, notes)
    except Exception as exc:
        report["errors"].append(str(exc))
        return report
    labels = set(merged.loc[merged["reference_label_status"].isin(PRIMARY_REFERENCE_STATUSES), "reference_label"].dropna().astype(str))
    declared = set(map(str, metadata.get("label_universe", [])))
    unknown = sorted(labels - declared)
    if unknown:
        report["errors"].append(f"Reference labels outside the predeclared label universe: {unknown}")
    report["answered_records"] = int(merged["note_status"].eq("answered").sum())
    report["participants"] = int(merged["participant_id"].nunique())
    report["primary_reference_records"] = int(merged["reference_label_status"].isin(PRIMARY_REFERENCE_STATUSES).sum())
    if report["answered_records"] == 0:
        report["errors"].append("No answered genuine-note records are available")
    if report["participants"] < 3:
        report["errors"].append("At least three independent participants/components are required")
    report["ready"] = not report["errors"]
    return report


def _ece(true: np.ndarray, pred: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    correct = (pred == true).astype(float)
    result = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if index == 0:
            mask |= confidence == 0
        if mask.any():
            result += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(result)


def _brier(true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> float:
    label_index = {label: index for index, label in enumerate(labels)}
    one_hot = np.zeros_like(probabilities)
    for row, label in enumerate(true):
        one_hot[row, label_index[str(label)]] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def _evaluate(true: Iterable[str], pred: Iterable[str], probabilities: np.ndarray, labels: list[str]) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    true_array, pred_array = np.asarray(list(true), dtype=str), np.asarray(list(pred), dtype=str)
    metrics, per_class, confusion = classification_outputs(true_array, pred_array, probabilities, labels)
    metrics["ece_10_bin"] = _ece(true_array, pred_array, probabilities)
    metrics["multiclass_brier"] = _brier(true_array, probabilities, labels)
    metrics["mean_confidence"] = float(probabilities.max(axis=1).mean())
    return metrics, per_class, confusion


def _selection_key(row: dict[str, Any], primary: str, secondary: str) -> tuple[Any, ...]:
    return (-row[primary], -row[secondary], row["C"], 0 if row["class_weight"] is None else 1)


def _tune_dedicated(train: pd.DataFrame, validation: pd.DataFrame, labels: list[str], seed: int, c_grid: list[float], class_weights: list[str | None]) -> tuple[DedicatedXModel, list[dict[str, Any]], dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    for c_value in c_grid:
        for class_weight in class_weights:
            started = time.perf_counter()
            model = DedicatedXModel(c_value, class_weight, seed)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(train)
            probabilities = aligned_probabilities(model.predict_proba(validation), model.classes_, labels)
            pred = np.asarray(labels)[np.argmax(probabilities, axis=1)]
            attempts.append({
                "model": "B0", "C": c_value, "class_weight": class_weight,
                "validation_macro_f1": float(f1_score(validation["reference_label"], pred, labels=labels, average="macro", zero_division=0)),
                "validation_accuracy": float(accuracy_score(validation["reference_label"], pred)),
                "convergence_warnings": sum(issubclass(item.category, ConvergenceWarning) for item in captured),
                "seconds": time.perf_counter() - started,
            })
    selected = sorted(attempts, key=lambda row: _selection_key(row, "validation_macro_f1", "validation_accuracy"))[0]
    return DedicatedXModel(selected["C"], selected["class_weight"], seed).fit(train), attempts, selected


def _tune_unified(train: pd.DataFrame, validation: pd.DataFrame, labels: list[str], seed: int, c_grid: list[float], class_weights: list[str | None], note_dropout: float) -> tuple[UnifiedOptionalNoteModel, list[dict[str, Any]], dict[str, Any]]:
    variants = build_note_training_variants(train, note_dropout=note_dropout, seed=seed)
    attempts: list[dict[str, Any]] = []
    for c_value in c_grid:
        for class_weight in class_weights:
            started = time.perf_counter()
            model = UnifiedOptionalNoteModel(c_value, class_weight, seed)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(variants)
            pair = model.predict_pair(validation)
            before_prob = aligned_probabilities(pair.before_probabilities, model.classes_, labels)
            after_prob = aligned_probabilities(pair.after_probabilities, model.classes_, labels)
            before_pred = np.asarray(labels)[np.argmax(before_prob, axis=1)]
            after_pred = np.asarray(labels)[np.argmax(after_prob, axis=1)]
            attempts.append({
                "model": "B1_B2_unified", "C": c_value, "class_weight": class_weight,
                "validation_after_macro_f1": float(f1_score(validation["reference_label"], after_pred, labels=labels, average="macro", zero_division=0)),
                "validation_before_macro_f1": float(f1_score(validation["reference_label"], before_pred, labels=labels, average="macro", zero_division=0)),
                "validation_after_accuracy": float(accuracy_score(validation["reference_label"], after_pred)),
                "validation_before_accuracy": float(accuracy_score(validation["reference_label"], before_pred)),
                "convergence_warnings": sum(issubclass(item.category, ConvergenceWarning) for item in captured),
                "seconds": time.perf_counter() - started,
            })
    selected = sorted(
        attempts,
        key=lambda row: (-row["validation_after_macro_f1"], -row["validation_before_macro_f1"], -row["validation_after_accuracy"], row["C"], 0 if row["class_weight"] is None else 1),
    )[0]
    return UnifiedOptionalNoteModel(selected["C"], selected["class_weight"], seed).fit(variants), attempts, selected


def _cluster_bootstrap(predictions: pd.DataFrame, labels: list[str], seed: int, resamples: int) -> pd.DataFrame:
    participants = predictions["participant_id"].unique()
    rng = np.random.default_rng(seed + 5000)
    rows: list[dict[str, float]] = []
    for index in range(resamples):
        sampled = rng.choice(participants, len(participants), replace=True)
        chunks = [predictions.loc[predictions["participant_id"].eq(participant)] for participant in sampled]
        sample = pd.concat(chunks, ignore_index=True)
        before_correct = sample["prediction_before"].eq(sample["true_label"])
        after_correct = sample["prediction_after"].eq(sample["true_label"])
        rows.append({
            "resample": index,
            "accuracy_delta": float(after_correct.mean() - before_correct.mean()),
            "macro_f1_delta": float(
                f1_score(sample["true_label"], sample["prediction_after"], labels=labels, average="macro", zero_division=0)
                - f1_score(sample["true_label"], sample["prediction_before"], labels=labels, average="macro", zero_division=0)
            ),
            "net_correction_rate": float(((~before_correct & after_correct).sum() - (before_correct & ~after_correct).sum()) / len(sample)),
        })
    return pd.DataFrame(rows)


def _artifact_manifest(directory: Path) -> dict[str, Any]:
    files = sorted(path for path in directory.rglob("*") if path.is_file() and path.name != "artifact_manifest.json")
    entries = [{"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in files]
    manifest = {"artifact_count": len(entries), "artifacts": entries}
    _json_write(directory / "artifact_manifest.json", manifest)
    return manifest


def _vocabulary_hash(vocabulary: dict[str, int]) -> str:
    serializable = sorted((str(token), int(index)) for token, index in vocabulary.items())
    return hashlib.sha256(json.dumps(serializable).encode("utf-8")).hexdigest()


def run_stage_b(
    transactions: pd.DataFrame,
    notes: pd.DataFrame,
    collection_metadata: dict[str, Any],
    output_dir: Path,
    *,
    seeds: list[int],
    empirical: bool,
    note_dropout: float = 0.5,
    c_grid: list[float] | None = None,
    class_weights: list[str | None] | None = None,
    bootstrap_resamples: int = 500,
) -> dict[str, Any]:
    errors = validate_collection_metadata(collection_metadata, empirical=empirical)
    errors.extend(validate_genuine_note_schema(notes, require_empirical_labels=empirical))
    if errors:
        raise ValueError("; ".join(errors))
    frame = merge_stage_b_inputs(transactions, notes)
    frame["selected_for_query"] = _bool_series(frame["selected_for_query"])
    frame = frame.loc[frame["reference_label_status"].isin(PRIMARY_REFERENCE_STATUSES)].copy()
    labels = list(map(str, collection_metadata["label_universe"]))
    unknown = sorted(set(frame["reference_label"].astype(str)) - set(labels))
    if unknown:
        raise ValueError(f"Reference labels outside the predeclared label universe: {unknown}")
    c_grid = c_grid or [0.1, 1.0, 10.0]
    class_weights = class_weights or [None, "balanced"]
    output_dir.mkdir(parents=True, exist_ok=False)
    seed_summaries: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir()
        partition = make_participant_group_split(frame, seed)
        split_manifest = frame[["record_id", "participant_id", "description_group_id"]].copy()
        split_manifest["partition"] = partition
        split_manifest.to_csv(seed_dir / "split_manifest.csv", index=False)
        train = frame.loc[partition.eq("train")].copy()
        validation = frame.loc[partition.eq("validation")].copy()
        test = frame.loc[partition.eq("test")].copy()
        if train["reference_label"].nunique() < 2:
            raise ValueError(f"Seed {seed} training partition has fewer than two classes")
        b0, b0_attempts, b0_selected = _tune_dedicated(train, validation, labels, seed, c_grid, class_weights)
        unified, unified_attempts, unified_selected = _tune_unified(train, validation, labels, seed, c_grid, class_weights, note_dropout)
        pd.DataFrame(b0_attempts + unified_attempts).to_csv(seed_dir / "tuning_attempts.csv", index=False)
        _json_write(seed_dir / "selected_config.json", {"B0": b0_selected, "unified": unified_selected})
        joblib.dump(b0, seed_dir / "B0_dedicated_X_model.joblib")
        joblib.dump(unified, seed_dir / "B1_B2_unified_frozen_model.joblib")
        _json_write(seed_dir / "training_provenance.json", {
            "fit_partition": "train_only",
            "training_record_ids": sorted(train["record_id"].astype(str).tolist()),
            "validation_record_ids": sorted(validation["record_id"].astype(str).tolist()),
            "test_record_ids": sorted(test["record_id"].astype(str).tolist()),
            "B0_description_vocabulary_sha256": _vocabulary_hash(b0.description_vectorizer.vocabulary_),
            "unified_description_vocabulary_sha256": _vocabulary_hash(unified.description_vectorizer.vocabulary_),
            "unified_note_vocabulary_sha256": _vocabulary_hash(unified.note_vectorizer.vocabulary_),
        })
        pair = unified.predict_pair(test)
        if pair.fingerprint_before != pair.fingerprint_after:
            raise AssertionError("Unified fingerprint changed during frozen comparison")
        b0_prob = aligned_probabilities(b0.predict_proba(test), b0.classes_, labels)
        before_prob = aligned_probabilities(pair.before_probabilities, unified.classes_, labels)
        after_prob = aligned_probabilities(pair.after_probabilities, unified.classes_, labels)
        b0_pred = np.asarray(labels)[np.argmax(b0_prob, axis=1)]
        before_pred = np.asarray(labels)[np.argmax(before_prob, axis=1)]
        after_pred = np.asarray(labels)[np.argmax(after_prob, axis=1)]
        truth = test["reference_label"].astype(str).to_numpy()
        predictions = test[["record_id", "participant_id", "description_group_id", "note_status", "selected_for_query", "reference_label_provenance"]].copy()
        predictions["seed"], predictions["split_id"], predictions["true_label"] = seed, f"stage_b_seed_{seed}", truth
        predictions["prediction_B0"], predictions["prediction_before"], predictions["prediction_after"] = b0_pred, before_pred, after_pred
        predictions["transition"] = transition_labels(before_pred, after_pred, truth)
        predictions["confidence_before"], predictions["confidence_after"] = before_prob.max(axis=1), after_prob.max(axis=1)
        for index, label in enumerate(labels):
            suffix = probability_column(index)
            predictions[f"B0_{suffix}"], predictions[f"before_{suffix}"], predictions[f"after_{suffix}"] = b0_prob[:, index], before_prob[:, index], after_prob[:, index]
        predictions.to_csv(seed_dir / "test_predictions.csv", index=False)
        _json_write(seed_dir / "probability_mapping.json", {str(index): label for index, label in enumerate(labels)})
        metrics_rows, per_class_rows, confusion_rows = [], [], []
        denominators = {
            "all_test": np.ones(len(test), dtype=bool),
            "answered_only": test["note_status"].eq("answered").to_numpy(),
            "queried_only": _bool_series(test["selected_for_query"]).to_numpy(),
        }
        for denominator, mask in denominators.items():
            if not mask.any():
                continue
            for model_name, pred, prob in (("B0", b0_pred, b0_prob), ("B1", before_pred, before_prob), ("B2", after_pred, after_prob)):
                model_metrics, per_class, confusion = _evaluate(truth[mask], pred[mask], prob[mask], labels)
                metrics_rows.append({"denominator": denominator, "model": model_name, **model_metrics})
                per_class.insert(0, "model", model_name)
                per_class.insert(0, "denominator", denominator)
                per_class_rows.append(per_class)
                confusion_long = confusion.melt(id_vars="true_label", var_name="predicted_label", value_name="count")
                confusion_long.insert(0, "model", model_name)
                confusion_long.insert(0, "denominator", denominator)
                confusion_rows.append(confusion_long)
        metrics = pd.DataFrame(metrics_rows)
        metrics.to_csv(seed_dir / "metrics.csv", index=False)
        pd.concat(per_class_rows, ignore_index=True).to_csv(seed_dir / "per_class_metrics.csv", index=False)
        pd.concat(confusion_rows, ignore_index=True).to_csv(seed_dir / "confusion_matrices.csv", index=False)
        transition_counts = predictions["transition"].value_counts().reindex(["Wrong->Correct", "Correct->Wrong", "Correct->Correct", "Wrong->Wrong"], fill_value=0)
        transitions = {
            "evaluated_records": len(predictions),
            "answered_records": int(test["note_status"].eq("answered").sum()),
            "queried_records": int(_bool_series(test["selected_for_query"]).sum()),
            **{label: int(count) for label, count in transition_counts.items()},
            "net_corrections": int(transition_counts["Wrong->Correct"] - transition_counts["Correct->Wrong"]),
            "net_correction_rate": float((transition_counts["Wrong->Correct"] - transition_counts["Correct->Wrong"]) / len(predictions)),
            "harm_rate_all_test": float(transition_counts["Correct->Wrong"] / len(predictions)),
            "mean_confidence_change": float((predictions["confidence_after"] - predictions["confidence_before"]).mean()),
        }
        _json_write(seed_dir / "transition_summary.json", transitions)
        bootstrap = _cluster_bootstrap(predictions, labels, seed, bootstrap_resamples)
        bootstrap.to_csv(seed_dir / "participant_cluster_bootstrap.csv", index=False)
        intervals = {column: {"lower_95": float(bootstrap[column].quantile(0.025)), "upper_95": float(bootstrap[column].quantile(0.975))} for column in ("accuracy_delta", "macro_f1_delta", "net_correction_rate")}
        _json_write(seed_dir / "participant_cluster_intervals.json", intervals)
        fingerprints = {
            "B0": b0.fingerprint(),
            "unified_before": pair.fingerprint_before,
            "unified_after": pair.fingerprint_after,
            "frozen_match": pair.fingerprint_before == pair.fingerprint_after,
            "B0_artifact_sha256": sha256_file(seed_dir / "B0_dedicated_X_model.joblib"),
            "unified_artifact_sha256": sha256_file(seed_dir / "B1_B2_unified_frozen_model.joblib"),
        }
        _json_write(seed_dir / "fingerprints.json", fingerprints)
        seed_summaries.append({"seed": seed, "records": len(test), **transitions, "fingerprint_match": fingerprints["frozen_match"]})
    pd.DataFrame(seed_summaries).to_csv(output_dir / "seed_summary.csv", index=False)
    configuration = {
        "status": "COMPLETED" if empirical else "ENGINEERING_FIXTURE_PASS",
        "empirical": empirical,
        "seeds": seeds,
        "note_dropout": note_dropout,
        "C_grid": c_grid,
        "class_weight_grid": class_weights,
        "selection": {"B0": "validation Macro F1, then accuracy", "unified": "validation B2 Macro F1, B1 Macro F1, then B2 accuracy"},
        "split": "participant and description-group connected-component disjoint 70/15/15",
        "neutral_question": NEUTRAL_QUESTION,
        "label_universe": labels,
        "versions": {"python": sys.version, "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
    }
    _json_write(output_dir / "run_configuration.json", configuration)
    _artifact_manifest(output_dir)
    return configuration


def _status_text(audit: dict[str, Any], version_dir: str) -> str:
    lines = [
        "# Stage B status", "", f"**Empirical status: {BLOCKED_HEADING}**", "",
        "No genuine-note experiment was executed. The current data package contains bank descriptions, not independently collected transaction-owner clarifications.", "",
        "## Readiness audit", "", f"- Stage B version: `{version_dir}`",
    ]
    lines.extend(f"- {error}" for error in audit.get("errors", []))
    lines += ["", "Synthetic fixtures are used only for software tests; their scores are not research findings.", "Stage C empirical evaluation remains blocked until genuine Stage B evidence is available.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B frozen same-model genuine Smart Note evaluation")
    parser.add_argument("--transactions", type=Path, default=ROOT / "data" / "stage_b_transactions.csv")
    parser.add_argument("--notes", type=Path, default=ROOT / "data" / "genuine_notes.csv")
    parser.add_argument("--collection-metadata", type=Path, default=ROOT / "data" / "stage_b_collection_metadata.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stage_b" / "empirical_v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 52, 62, 72, 82])
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--approved-empirical-run", action="store_true")
    args = parser.parse_args()
    stage_b_root = ROOT / "outputs" / "stage_b"
    stage_b_root.mkdir(parents=True, exist_ok=True)
    audit = readiness_audit(args.transactions, args.notes, args.collection_metadata, empirical=True)
    _json_write(stage_b_root / "STAGE_B_READINESS_AUDIT.json", audit)
    if not audit["ready"]:
        (stage_b_root / "STAGE_B_STATUS.md").write_text(_status_text(audit, ROOT.name), encoding="utf-8")
        print(BLOCKED_HEADING)
        return
    print("Stage B genuine-note data preflight: PASS")
    if args.preflight_only:
        return
    if not args.approved_empirical_run:
        raise SystemExit("Preflight passed, but execution requires --approved-empirical-run after documented approval review")
    transactions = pd.read_csv(args.transactions)
    notes = pd.read_csv(args.notes)
    metadata = json.loads(args.collection_metadata.read_text(encoding="utf-8"))
    result = run_stage_b(transactions, notes, metadata, args.output, seeds=args.seeds, empirical=True)
    (stage_b_root / "STAGE_B_STATUS.md").write_text(
        "# Stage B status\n\n**Empirical status: COMPLETED — independently verify before interpretation**\n\n"
        f"Output: `{args.output}`\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
