from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.io_utils import sha256_file
from smartnote_abc.notes import transition_labels


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(left: float, right: float, message: str) -> None:
    require(bool(np.isclose(left, right, atol=1e-10, rtol=1e-8)), f"{message}: {left} != {right}")


def explicit_log_loss(true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> float:
    index = {label: position for position, label in enumerate(labels)}
    columns = np.asarray([index[str(label)] for label in true], dtype=int)
    selected = probabilities[np.arange(len(true)), columns]
    epsilon = np.finfo(probabilities.dtype).eps
    return float(-np.log(np.clip(selected, epsilon, 1.0 - epsilon)).mean())


def expected_ece(true: np.ndarray, pred: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    correct = (pred == true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if index == 0:
            mask |= confidence == 0
        if mask.any():
            value += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    return value


def expected_brier(true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> float:
    index = {label: position for position, label in enumerate(labels)}
    one_hot = np.zeros_like(probabilities)
    for row, label in enumerate(true):
        one_hot[row, index[str(label)]] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def bool_values(series: pd.Series) -> np.ndarray:
    return series.astype(str).str.strip().str.lower().isin({"true", "1"}).to_numpy()


def verify_seed(seed_dir: Path, labels: list[str]) -> int:
    checks = 0
    predictions = pd.read_csv(seed_dir / "test_predictions.csv")
    split = pd.read_csv(seed_dir / "split_manifest.csv")
    provenance = json.loads((seed_dir / "training_provenance.json").read_text(encoding="utf-8"))
    fingerprints = json.loads((seed_dir / "fingerprints.json").read_text(encoding="utf-8"))
    mapping = json.loads((seed_dir / "probability_mapping.json").read_text(encoding="utf-8"))
    require([mapping[str(index)] for index in range(len(labels))] == labels, "Probability-column label order mismatch")
    checks += 1
    require(predictions["record_id"].is_unique, "Duplicate prediction record_id")
    expected_test = set(split.loc[split["partition"].eq("test"), "record_id"].astype(str))
    require(set(predictions["record_id"].astype(str)) == expected_test, "Prediction/test split alignment mismatch")
    checks += 2
    for column in ("participant_id", "description_group_id"):
        require(split.groupby(column)["partition"].nunique().max() == 1, f"{column} leakage")
        checks += 1
    train_ids = set(map(str, provenance["training_record_ids"]))
    validation_ids = set(map(str, provenance["validation_record_ids"]))
    test_ids = set(map(str, provenance["test_record_ids"]))
    require(not (train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids), "Training/validation/test IDs overlap")
    require(test_ids == expected_test and provenance["fit_partition"] == "train_only", "Training provenance mismatch")
    checks += 2
    b0 = joblib.load(seed_dir / "B0_dedicated_X_model.joblib")
    unified = joblib.load(seed_dir / "B1_B2_unified_frozen_model.joblib")
    require(b0.fingerprint() == fingerprints["B0"], "B0 fingerprint mismatch")
    require(unified.fingerprint() == fingerprints["unified_before"] == fingerprints["unified_after"], "Frozen unified fingerprint mismatch")
    require(fingerprints["frozen_match"] is True, "Frozen-match flag is false")
    require(sha256_file(seed_dir / "B0_dedicated_X_model.joblib") == fingerprints["B0_artifact_sha256"], "B0 artifact hash mismatch")
    require(sha256_file(seed_dir / "B1_B2_unified_frozen_model.joblib") == fingerprints["unified_artifact_sha256"], "Unified artifact hash mismatch")
    checks += 5
    probability_sets: dict[str, np.ndarray] = {}
    for prefix, prediction_column in (("B0", "prediction_B0"), ("before", "prediction_before"), ("after", "prediction_after")):
        probability_columns = [f"{prefix}_probability_{index:02d}" for index in range(len(labels))]
        probabilities = predictions[probability_columns].to_numpy(float)
        probability_sets[prefix] = probabilities
        require(np.allclose(probabilities.sum(axis=1), 1.0), f"{prefix} probabilities do not sum to one")
        argmax = np.asarray(labels)[np.argmax(probabilities, axis=1)]
        require(np.array_equal(argmax, predictions[prediction_column].astype(str).to_numpy()), f"{prefix} argmax label mismatch")
        checks += 2
    nonanswer = ~predictions["note_status"].eq("answered")
    require(predictions.loc[nonanswer, "prediction_before"].equals(predictions.loc[nonanswer, "prediction_after"]), "Skipped/no-response prediction changed")
    checks += 1
    expected_transition = transition_labels(
        predictions["prediction_before"].to_numpy(),
        predictions["prediction_after"].to_numpy(),
        predictions["true_label"].to_numpy(),
    )
    require(np.array_equal(expected_transition, predictions["transition"].to_numpy()), "Transition labels mismatch")
    checks += 1
    metrics = pd.read_csv(seed_dir / "metrics.csv")
    denominator_masks = {
        "all_test": np.ones(len(predictions), dtype=bool),
        "answered_only": predictions["note_status"].eq("answered").to_numpy(),
        "queried_only": bool_values(predictions["selected_for_query"]),
    }
    model_columns = {
        "B0": ("prediction_B0", probability_sets["B0"]),
        "B1": ("prediction_before", probability_sets["before"]),
        "B2": ("prediction_after", probability_sets["after"]),
    }
    true_all = predictions["true_label"].astype(str).to_numpy()
    for denominator, mask in denominator_masks.items():
        if not mask.any():
            require(not metrics["denominator"].eq(denominator).any(), f"Unexpected empty denominator row: {denominator}")
            checks += 1
            continue
        denominator_rows = metrics.loc[metrics["denominator"].eq(denominator)]
        require(set(denominator_rows["model"]) == set(model_columns), f"Missing metric model for {denominator}")
        checks += 1
        for model, (prediction_column, probabilities_all) in model_columns.items():
            row = denominator_rows.loc[denominator_rows["model"].eq(model)].iloc[0]
            true = true_all[mask]
            pred = predictions[prediction_column].astype(str).to_numpy()[mask]
            probabilities = probabilities_all[mask]
            expected = {
                "accuracy": float(accuracy_score(true, pred)),
                "macro_f1": float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(true, pred, labels=labels, average="weighted", zero_division=0)),
                "log_loss": explicit_log_loss(true, probabilities, labels),
                "ece_10_bin": expected_ece(true, pred, probabilities),
                "multiclass_brier": expected_brier(true, probabilities, labels),
                "mean_confidence": float(probabilities.max(axis=1).mean()),
            }
            for name, value in expected.items():
                close(float(row[name]), value, f"{denominator} {model} {name}")
                checks += 1
            require(int(row["predicted_category_count"]) == len(set(pred)), f"{denominator} {model} category coverage")
            require(int(row["evaluated_records"]) == int(mask.sum()), f"{denominator} {model} record count")
            checks += 2
    transition_summary = json.loads((seed_dir / "transition_summary.json").read_text(encoding="utf-8"))
    transition_counts = predictions["transition"].value_counts()
    for transition in ("Wrong->Correct", "Correct->Wrong", "Correct->Correct", "Wrong->Wrong"):
        require(int(transition_summary[transition]) == int(transition_counts.get(transition, 0)), f"Transition count mismatch: {transition}")
        checks += 1
    wrong_to_correct = int(transition_counts.get("Wrong->Correct", 0))
    correct_to_wrong = int(transition_counts.get("Correct->Wrong", 0))
    close(float(transition_summary["net_correction_rate"]), (wrong_to_correct - correct_to_wrong) / len(predictions), "Net correction rate")
    close(float(transition_summary["harm_rate_all_test"]), correct_to_wrong / len(predictions), "Harm rate")
    expected_confidence_change = float((probability_sets["after"].max(axis=1) - probability_sets["before"].max(axis=1)).mean())
    close(float(transition_summary["mean_confidence_change"]), expected_confidence_change, "Mean confidence change")
    require(int(transition_summary["net_corrections"]) == wrong_to_correct - correct_to_wrong, "Net correction count mismatch")
    checks += 4
    require(predictions["reference_label_provenance"].fillna("").astype(str).str.strip().ne("").all(), "Reference-label provenance missing")
    checks += 1
    return checks


def verify_manifest(output: Path) -> int:
    manifest = json.loads((output / "artifact_manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["artifacts"]:
        path = output / entry["path"]
        require(path.exists(), f"Missing artifact: {entry['path']}")
        require(path.stat().st_size == entry["bytes"], f"Artifact size mismatch: {entry['path']}")
        require(sha256_file(path) == entry["sha256"], f"Artifact hash mismatch: {entry['path']}")
    return len(manifest["artifacts"])


def build_readiness_manifest() -> tuple[Path, int]:
    candidates = [
        ROOT / "README.md",
        ROOT / "run_same_model_notes.py",
        ROOT / "verify_stage_b_results.py",
        ROOT / "package_stage_b_v2_1.py",
        ROOT / "src" / "smartnote_abc" / "metrics.py",
        ROOT / "src" / "smartnote_abc" / "notes.py",
        ROOT / "schemas" / "genuine_notes_schema.json",
        ROOT / "schemas" / "stage_b_collection_metadata_schema.json",
        ROOT / "scripts" / "run_stage_b_preflight_windows.ps1",
        ROOT / "scripts" / "run_stage_b_full_windows.ps1",
        ROOT / "reports" / "STAGE_B_READINESS_AUDIT.md",
        ROOT / "reports" / "STAGE_B_DATA_COLLECTION_PROTOCOL.md",
        ROOT / "reports" / "STAGE_B_DATA_REQUIREMENTS.md",
        ROOT / "reports" / "STAGE_B_IMPLEMENTATION_SUMMARY.md",
        ROOT / "reports" / "STAGE_A_PACKAGE_CHECKSUM_RECONCILIATION.md",
        ROOT / "reports" / "STAGE_B_V2_1_CORRECTION_REPORT.md",
        ROOT / "outputs" / "stage_b" / "STAGE_B_STATUS.md",
        ROOT / "outputs" / "stage_b" / "STAGE_B_READINESS_AUDIT.json",
        ROOT / "templates" / "stage_b_transactions_template.csv",
        ROOT / "templates" / "stage_b_genuine_notes_template.csv",
        ROOT / "templates" / "stage_b_collection_metadata_template.json",
        ROOT / "tests" / "test_notes_gating_selectors.py",
        ROOT / "tests" / "test_stage_b_runner.py",
        ROOT / "logs" / "stage_b_v2_1_only_pytest.xml",
        ROOT / "logs" / "stage_b_v2_1_full_pytest.xml",
        ROOT / "verification" / "STAGE_B_BASELINE_PROVENANCE.json",
        ROOT / "verification" / "STAGE_B_V2_1_BASELINE_PROVENANCE.json",
    ]
    for path in candidates:
        require(path.exists(), f"Stage B readiness artifact missing: {path.relative_to(ROOT)}")
    entries = [
        {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in candidates
    ]
    manifest = {
        "status": "BLOCKED_EMPIRICAL_READINESS_PACKAGE_V2_1",
        "version": "2.1",
        "artifact_count": len(entries),
        "stage_a_results_modified": False,
        "artifacts": entries,
    }
    destination = ROOT / "verification" / "STAGE_B_V2_1_MANIFEST.json"
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return destination, len(entries)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stage_b" / "empirical_v1")
    args = parser.parse_args()
    if not args.output.exists():
        status = (ROOT / "outputs" / "stage_b" / "STAGE_B_STATUS.md").read_text(encoding="utf-8")
        require("BLOCKED" in status, "No Stage B output and no documented blocker")
        manifest, count = build_readiness_manifest()
        result = {
            "status": "PASS_BLOCKED",
            "empirical_results_verified": 0,
            "reason": "No approved genuine-note dataset is available",
            "readiness_artifacts_verified": count,
            "manifest": str(manifest),
        }
        (ROOT / "verification" / "STAGE_B_V2_1_BLOCKED_VERIFICATION.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
        return
    config = json.loads((args.output / "run_configuration.json").read_text(encoding="utf-8"))
    labels = list(map(str, config["label_universe"]))
    checks = 0
    for seed in config["seeds"]:
        checks += verify_seed(args.output / f"seed_{seed}", labels)
    artifact_count = verify_manifest(args.output)
    result = {"status": "PASS", "empirical": config["empirical"], "seeds_verified": len(config["seeds"]), "checks": checks, "artifacts_verified": artifact_count}
    (args.output / "INDEPENDENT_VERIFICATION.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
