from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "raw" / "laramee26openBankTransactionData.xlsx"
EXPECTED_SOURCE_SHA256 = "716eaf9ad4a3cf60dc9c9c8a20ed9a917c545a1b5f139f40ed91d2104faa3ff7"
SEEDS = (42, 52, 62, 72, 82)
RUN_SPECS = [("A0", "common"), ("A1", "common")] + [
    (model, track)
    for track in ("matched_budget", "equal_tuning")
    for model in ("A2", "A3", "A4", "A5")
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, name: str, tolerance: float = 1e-10) -> None:
    if not np.isclose(actual, expected, atol=tolerance, rtol=tolerance):
        raise AssertionError(f"{name}: actual={actual}, expected={expected}")


def verify_run(
    run_dir: Path,
    manifest: pd.DataFrame,
    source_labels: pd.Series,
    label_mapping: dict[str, str],
) -> list[str]:
    checks: list[str] = []
    labels = [label_mapping[str(index)] for index in range(len(label_mapping))]
    probability_columns = [f"probability_{index:02d}" for index in range(len(labels))]
    mapping = json.loads((run_dir / "probability_mapping.json").read_text(encoding="utf-8"))
    require(mapping == {column: label for column, label in zip(probability_columns, labels)}, f"Probability mapping mismatch: {run_dir.name}")
    checks.append("probability_mapping")

    for partition in ("validation", "test"):
        predictions = pd.read_csv(run_dir / f"{partition}_predictions.csv")
        expected = manifest.loc[manifest["partition"] == partition].copy()
        require(predictions["record_id"].is_unique, f"Duplicate prediction IDs: {run_dir.name}/{partition}")
        require(set(predictions["record_id"]) == set(expected["record_id"]), f"Split membership mismatch: {run_dir.name}/{partition}")
        require(
            predictions.groupby("description_group_id").ngroups == expected["description_group_id"].nunique(),
            f"Group count mismatch: {run_dir.name}/{partition}",
        )
        expected_labels = source_labels.loc[predictions["record_id"]].astype(str).to_numpy()
        require(np.array_equal(predictions["true_label"].astype(str).to_numpy(), expected_labels), f"Source label mismatch: {run_dir.name}/{partition}")
        probabilities = predictions.loc[:, probability_columns].to_numpy(dtype=float)
        require(np.isfinite(probabilities).all(), f"Non-finite probabilities: {run_dir.name}/{partition}")
        require(np.all(probabilities >= -1e-12), f"Negative probabilities: {run_dir.name}/{partition}")
        require(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8), f"Probability rows do not sum to one: {run_dir.name}/{partition}")
        argmax_labels = np.asarray(labels)[np.argmax(probabilities, axis=1)]
        require(np.array_equal(argmax_labels, predictions["predicted_label"].astype(str)), f"Predicted label/argmax mismatch: {run_dir.name}/{partition}")

        metrics = json.loads((run_dir / f"{partition}_metrics.json").read_text(encoding="utf-8"))
        truth = predictions["true_label"].astype(str)
        pred = predictions["predicted_label"].astype(str)
        close(accuracy_score(truth, pred), metrics["accuracy"], f"accuracy {run_dir.name}/{partition}")
        close(
            f1_score(truth, pred, labels=labels, average="macro", zero_division=0),
            metrics["macro_f1"],
            f"macro_f1 {run_dir.name}/{partition}",
        )
        close(
            f1_score(truth, pred, labels=labels, average="weighted", zero_division=0),
            metrics["weighted_f1"],
            f"weighted_f1 {run_dir.name}/{partition}",
        )
        close(log_loss(truth, probabilities, labels=labels), metrics["log_loss"], f"log_loss {run_dir.name}/{partition}")
        require(len(set(pred)) == metrics["predicted_category_count"], f"Coverage mismatch: {run_dir.name}/{partition}")

        precision, recall, f1_values, support = precision_recall_fscore_support(
            truth, pred, labels=labels, zero_division=0
        )
        saved_per_class = pd.read_csv(run_dir / f"{partition}_per_class.csv").set_index("label").loc[labels]
        require(np.allclose(saved_per_class["precision"], precision), f"Per-class precision mismatch: {run_dir.name}/{partition}")
        require(np.allclose(saved_per_class["recall"], recall), f"Per-class recall mismatch: {run_dir.name}/{partition}")
        require(np.allclose(saved_per_class["f1"], f1_values), f"Per-class F1 mismatch: {run_dir.name}/{partition}")
        require(np.array_equal(saved_per_class["support"].astype(int), support.astype(int)), f"Per-class support mismatch: {run_dir.name}/{partition}")
        checks.extend([f"{partition}_alignment", f"{partition}_probabilities", f"{partition}_metrics", f"{partition}_per_class"])

    selected = json.loads((run_dir / "selected_config.json").read_text(encoding="utf-8"))
    tuning = pd.read_csv(run_dir / "tuning_attempts.csv")
    if run_dir.name.split("_")[2] != "A0":
        tuning["class_weight_tiebreak"] = tuning["class_weight"].fillna("None").map({"None": 0, "balanced": 1})
        best = tuning.sort_values(
            ["validation_macro_f1", "validation_accuracy", "C", "class_weight_tiebreak"],
            ascending=[False, False, True, True],
            kind="mergesort",
        ).iloc[0]
        close(float(best["C"]), float(selected["C"]), f"Selected C {run_dir.name}")
        selected_weight = "None" if selected["class_weight"] is None else selected["class_weight"]
        require(("None" if pd.isna(best["class_weight"]) else best["class_weight"]) == selected_weight, f"Selected class weight mismatch: {run_dir.name}")
    checks.append("validation_selection")

    test_metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    model_path = run_dir / "model.joblib"
    require(sha256_file(model_path) == test_metrics["model_artifact_sha256"], f"Model hash mismatch: {run_dir.name}")
    checks.append("model_hash")
    return checks


def _manifest_files() -> list[Path]:
    excluded_parts = {"__pycache__", ".pytest_cache"}
    excluded_names = {"artifact_manifest.json", "ABC_EXPERIMENT_PACKAGE.zip", "ABC_EXPERIMENT_PACKAGE.zip.sha256.txt"}
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and not excluded_parts.intersection(path.parts)
        and path.name not in excluded_names
    ]


def build_and_verify_manifest() -> tuple[Path, int]:
    files = _manifest_files()
    entries = [
        {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(files)
    ]
    manifest = {
        "manifest_version": 1,
        "source_workbook_sha256": EXPECTED_SOURCE_SHA256,
        "artifact_count": len(entries),
        "artifacts": entries,
    }
    path = ROOT / "verification" / "artifact_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    for entry in reloaded["artifacts"]:
        artifact = ROOT / entry["path"]
        require(artifact.exists(), f"Manifest artifact missing: {entry['path']}")
        require(artifact.stat().st_size == entry["bytes"], f"Manifest size mismatch: {entry['path']}")
        require(sha256_file(artifact) == entry["sha256"], f"Manifest hash mismatch: {entry['path']}")
    return path, len(entries)


def main() -> None:
    require(sha256_file(SOURCE) == EXPECTED_SOURCE_SHA256, "Source workbook SHA-256 mismatch")
    audit = json.loads((ROOT / "outputs" / "audit" / "data_audit.json").read_text(encoding="utf-8"))
    require(audit["source"]["hash_matches"] is True, "Audit did not verify source hash")
    audited = pd.read_csv(ROOT / "outputs" / "audit" / "audited_records.csv")
    labelled = audited.loc[audited["category_normalized"].notna()].copy()
    source_labels = labelled.set_index("record_id")["category_normalized"]
    label_mapping = json.loads((ROOT / "outputs" / "stage_a" / "label_mapping.json").read_text(encoding="utf-8"))
    require(len(label_mapping) == 29, "Fixed label universe is not 29 categories")

    run_count = 0
    check_count = 0
    for seed in SEEDS:
        manifest = pd.read_csv(ROOT / "outputs" / "splits" / f"split_seed_{seed}.csv")
        require(set(manifest["record_id"]) == set(labelled["record_id"]), f"Manifest/source mismatch for seed {seed}")
        require(manifest.groupby("description_group_id")["partition"].nunique().max() == 1, f"Group leakage for seed {seed}")
        require(set(manifest["partition"]) == {"train", "validation", "test"}, f"Missing partition for seed {seed}")
        check_count += 3
        for model, track in RUN_SPECS:
            run_dir = ROOT / "outputs" / "stage_a" / f"stage_a_{model}_{track}_seed_{seed}"
            require(run_dir.exists(), f"Missing run directory: {run_dir.name}")
            check_count += len(verify_run(run_dir, manifest, source_labels, label_mapping))
            run_count += 1

    require((ROOT / "reports" / "STAGE_A_RESULTS.md").exists(), "Stage A report missing")
    check_count += 1

    expected_artifact_count = len(_manifest_files())
    result = {
        "status": "PASS",
        "source_workbook_sha256": EXPECTED_SOURCE_SHA256,
        "split_manifests_verified": len(SEEDS),
        "stage_a_runs_verified": run_count,
        "independent_checks_completed": check_count,
        "manifest_artifacts_verified": expected_artifact_count,
        "verification_scope": "Stage A preserved evidence only",
        "manifest": str(ROOT / "verification" / "artifact_manifest.json"),
    }
    output_path = ROOT / "verification" / "VERIFICATION.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (ROOT / "verification" / "VERIFICATION.txt").write_text(
        "PASS\n"
        f"Stage A runs independently verified: {run_count}\n"
        f"Manifest artifacts verified: {expected_artifact_count}\n"
        "Stage B/C are maintained and verified separately in the cleaned workspace.\n",
        encoding="utf-8",
    )
    manifest_path, artifact_count = build_and_verify_manifest()
    require(artifact_count == expected_artifact_count, "Manifest artifact count changed during verification")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

