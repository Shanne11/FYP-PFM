from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.io_utils import sha256_file, write_json
from smartnote_abc.selectors import PRE_RESPONSE_FEATURES


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(left: float, right: float, message: str) -> None:
    require(bool(np.isclose(left, right, atol=1e-10, rtol=1e-8)), f"{message}: {left} != {right}")


def explicit_log_loss(true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> float:
    index = {label: position for position, label in enumerate(labels)}
    chosen = probabilities[np.arange(len(true)), [index[str(value)] for value in true]]
    return float(-np.log(np.clip(chosen, np.finfo(float).eps, 1.0 - np.finfo(float).eps)).mean())


def expected_ece(true: np.ndarray, prediction: np.ndarray, probabilities: np.ndarray) -> float:
    confidence = probabilities.max(axis=1)
    correct = (prediction == true).astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    value = 0.0
    for index in range(10):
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


def seeded_tie(record_id: str, seed: int) -> int:
    return int.from_bytes(
        np.random.default_rng(seed + sum(map(ord, str(record_id)))).bytes(8), "little"
    )


def expected_selection(frame: pd.DataFrame, selector: str, budget: float, seed: int) -> np.ndarray:
    if selector == "no_query":
        return np.zeros(len(frame), dtype=bool)
    budget_count = int(math.ceil(len(frame) * budget))
    ranking = frame[["record_id", "query_score"]].copy()
    ranking["seed_tie"] = ranking["record_id"].astype(str).map(lambda value: seeded_tie(value, seed))
    higher = selector != "margin"
    ranking = ranking.sort_values(
        ["query_score", "seed_tie", "record_id"],
        ascending=[not higher, True, True],
        kind="mergesort",
    )
    selected = pd.Series(False, index=frame.index)
    selected.loc[ranking.head(budget_count).index] = True
    return selected.to_numpy()


def verify_manifest(output: Path) -> int:
    manifest = json.loads((output / "artifact_manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["artifacts"]:
        path = output / entry["path"]
        require(path.exists(), f"Missing artifact: {entry['path']}")
        require(path.stat().st_size == entry["bytes"], f"Artifact size mismatch: {entry['path']}")
        require(sha256_file(path) == entry["sha256"], f"Artifact hash mismatch: {entry['path']}")
    return len(manifest["artifacts"])


def verify_source_hashes(output: Path) -> int:
    saved = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    for relative, expected in saved.items():
        path = ROOT / relative
        require(path.exists(), f"Saved source file is missing: {relative}")
        require(sha256_file(path) == expected, f"Source hash mismatch: {relative}")
    return len(saved)


def verify_seed(seed_dir: Path, labels: list[str], config: dict[str, object]) -> int:
    checks = 0
    seed = int(seed_dir.name.split("_")[-1])
    predictions = pd.read_csv(seed_dir / "offline_replay_predictions.csv")
    metrics = pd.read_csv(seed_dir / "offline_replay_metrics.csv")
    per_class = pd.read_csv(seed_dir / "per_class_metrics.csv")
    confusions = pd.read_csv(seed_dir / "confusion_matrices.csv")
    query_decisions = pd.read_csv(seed_dir / "query_decisions.csv")
    split = pd.read_csv(seed_dir / "split_manifest.csv")
    oof = pd.read_csv(seed_dir / "grouped_oof_predictions.csv")
    mapping = json.loads((seed_dir / "probability_mapping.json").read_text(encoding="utf-8"))
    fingerprints = json.loads((seed_dir / "fingerprints.json").read_text(encoding="utf-8"))
    require([mapping[str(index)] for index in range(len(labels))] == labels, "Probability label order mismatch")
    checks += 1

    for column in ("participant_id", "description_group_id"):
        require(split.groupby(column)["partition"].nunique().max() == 1, f"Outer {column} leakage")
        require(oof.groupby(column)["oof_fold"].nunique().max() == 1, f"OOF {column} leakage")
        checks += 2
    train_ids = set(split.loc[split["partition"].eq("train"), "record_id"].astype(str))
    test_ids = set(split.loc[split["partition"].eq("test"), "record_id"].astype(str))
    require(set(oof["record_id"].astype(str)) == train_ids, "OOF rows are not exactly the outer training records")
    require(oof["oof_is_leakage_safe"].astype(str).str.lower().eq("true").all(), "OOF safety flag failed")
    before_correct = oof["prediction_before"].astype(str).eq(oof["true_label"].astype(str))
    after_correct = oof["prediction_after"].astype(str).eq(oof["true_label"].astype(str))
    expected_target = np.select([~before_correct & after_correct, before_correct & ~after_correct], [1, -1], default=0)
    require(np.array_equal(expected_target, oof["benefit_target"].to_numpy(int)), "OOF benefit targets mismatch")
    checks += 3

    unified = joblib.load(seed_dir / "frozen_unified_model.joblib")
    benefit_model = joblib.load(seed_dir / "learned_benefit_selector.joblib")
    learned_gate = joblib.load(seed_dir / "learned_gate.joblib")
    require(unified.fingerprint() == fingerprints["unified_before"] == fingerprints["unified_after"], "Unified fingerprint mismatch")
    require(fingerprints["frozen_match"] is True, "Frozen-match flag false")
    require(sha256_file(seed_dir / "frozen_unified_model.joblib") == fingerprints["unified_artifact_sha256"], "Unified artifact hash mismatch")
    require(sha256_file(seed_dir / "learned_benefit_selector.joblib") == fingerprints["learned_selector_artifact_sha256"], "Benefit selector hash mismatch")
    require(sha256_file(seed_dir / "learned_gate.joblib") == fingerprints["learned_gate_artifact_sha256"], "Learned gate hash mismatch")
    checks += 5

    selectors = list(config["selectors"])
    budgets = [float(value) for value in config["budgets"]]
    gates = list(config["gates"])
    probability_columns = {
        prefix: [f"{prefix}_probability_{index:02d}" for index in range(len(labels))]
        for prefix in ("before", "after", "final")
    }
    for selector in selectors:
        for budget in budgets:
            subset = predictions.loc[
                predictions["selector"].eq(selector) & np.isclose(predictions["budget_fraction"], budget)
            ].copy()
            require(set(subset["gate"]) == set(gates), f"Missing gate rows for {selector}/{budget}")
            base = subset.loc[subset["gate"].eq("G0")].sort_values("record_id").reset_index(drop=True)
            require(base["record_id"].is_unique, "Duplicate record in selector-budget gate")
            require(set(base["record_id"].astype(str)) == test_ids, "Replay record/test alignment mismatch")
            for gate in gates:
                gate_rows = subset.loc[subset["gate"].eq(gate)].sort_values("record_id").reset_index(drop=True)
                require(np.array_equal(gate_rows["selected_for_query"].to_numpy(bool), base["selected_for_query"].to_numpy(bool)), "Query decision changes between gates")
            expected = expected_selection(base, selector, budget, seed)
            require(np.array_equal(expected, base["selected_for_query"].to_numpy(bool)), f"Selector decision mismatch: {selector}/{budget}")
            saved_query = query_decisions.loc[
                query_decisions["selector"].eq(selector)
                & np.isclose(query_decisions["budget_fraction"], budget)
            ].sort_values("record_id").reset_index(drop=True)
            require(saved_query["record_id"].is_unique, "Duplicate saved query decision")
            require(saved_query["record_id"].astype(str).tolist() == base["record_id"].astype(str).tolist(), "Saved query record alignment mismatch")
            require(np.array_equal(saved_query["selected_for_query"].to_numpy(bool), expected), "Saved query decisions mismatch")
            require(not ({"true_label", "note_text", "prediction_after"} & set(saved_query.columns)), "Post-response/label data saved in query feature trace")
            expected_count = 0 if selector == "no_query" else int(math.ceil(len(base) * budget))
            require(int(base["selected_for_query"].sum()) == expected_count, f"Query budget mismatch: {selector}/{budget}")
            if selector == "random":
                random_score = np.random.default_rng(seed).random(len(base))
                # Scores were created in original test order, so compare by record_id map rather than sorted position.
                original = subset.loc[subset["gate"].eq("G0")].drop_duplicates("record_id")
                require(np.allclose(original["query_score"], random_score), "Random selector score mismatch")
            elif selector == "entropy":
                require(np.allclose(base["query_score"], base["base_entropy"]), "Entropy score mismatch")
            elif selector == "margin":
                require(np.allclose(base["query_score"], base["base_top_two_margin"]), "Margin score mismatch")
            elif selector == "learned_benefit":
                expected_score = np.zeros(len(base))
                probabilities = benefit_model.predict_proba(base.loc[:, PRE_RESPONSE_FEATURES])
                for label, probability in zip(benefit_model.classes_, probabilities.T):
                    expected_score += float(label) * probability
                require(np.allclose(base["query_score"], expected_score), "Learned-benefit score mismatch")
            checks += 9

            for gate in gates:
                rows = subset.loc[subset["gate"].eq(gate)].sort_values("record_id").reset_index(drop=True)
                available = rows["note_available_after_query"].astype(bool).to_numpy()
                decision = rows["gate_decision"].eq("use_note_prediction").to_numpy()
                require(not (decision & ~available).any(), "Gate accepted an unrevealed/missing note")
                if gate == "G0":
                    require(not decision.any(), "G0 used a note")
                elif gate == "G1":
                    require(np.array_equal(decision, available), "G1 did not use exactly the available notes")
                elif gate == "G2":
                    expected_gate = (
                        available
                        & rows["gate_new_purpose_information"].ge(rows["gate_threshold"]).to_numpy()
                        & rows["gate_confidence_change"].ge(0).to_numpy()
                    )
                    require(np.array_equal(decision, expected_gate), "G2 decision mismatch")
                else:
                    gate_features = rows.loc[:, [
                        "gate_note_missing", "gate_lexical_redundancy", "gate_new_purpose_information",
                        "gate_prediction_changed", "gate_confidence_change", "gate_entropy_change",
                    ]].copy()
                    gate_features.columns = [
                        "note_missing", "lexical_redundancy", "new_purpose_information",
                        "prediction_changed", "confidence_change", "entropy_change",
                    ]
                    probability = learned_gate.predict_proba(gate_features)[:, 1]
                    expected_gate = available & (probability >= rows["gate_threshold"].to_numpy(float))
                    require(np.array_equal(decision, expected_gate), "G3 decision mismatch")

                probability_sets = {name: rows[columns].to_numpy(float) for name, columns in probability_columns.items()}
                for name, probability in probability_sets.items():
                    require(np.allclose(probability.sum(axis=1), 1.0), f"{name} probabilities do not sum to one")
                reconstructed = np.where(decision[:, None], probability_sets["after"], probability_sets["before"])
                require(np.allclose(reconstructed, probability_sets["final"]), "Final probabilities do not reconstruct")
                final_prediction = np.asarray(labels)[np.argmax(reconstructed, axis=1)]
                require(np.array_equal(final_prediction, rows["final_prediction"].astype(str)), "Final prediction mismatch")
                before_prediction = np.asarray(labels)[np.argmax(probability_sets["before"], axis=1)]
                after_prediction = np.asarray(labels)[np.argmax(probability_sets["after"], axis=1)]
                require(np.array_equal(before_prediction, rows["prediction_before"].astype(str)), "Before prediction mismatch")
                require(np.array_equal(after_prediction, rows["prediction_after"].astype(str)), "After prediction mismatch")
                true = rows["true_label"].astype(str).to_numpy()
                before_correct = before_prediction == true
                final_correct = final_prediction == true
                transitions = np.select(
                    [before_correct & final_correct, before_correct & ~final_correct, ~before_correct & final_correct],
                    ["Correct->Correct", "Correct->Wrong", "Wrong->Correct"],
                    default="Wrong->Wrong",
                )
                require(np.array_equal(transitions, rows["transition"].astype(str)), "Transition mismatch")

                metric_row = metrics.loc[
                    metrics["selector"].eq(selector)
                    & np.isclose(metrics["budget_fraction"], budget)
                    & metrics["gate"].eq(gate)
                ].iloc[0]
                expected_metrics = {
                    "accuracy": accuracy_score(true, final_prediction),
                    "macro_f1": f1_score(true, final_prediction, labels=labels, average="macro", zero_division=0),
                    "weighted_f1": f1_score(true, final_prediction, labels=labels, average="weighted", zero_division=0),
                    "log_loss": explicit_log_loss(true, reconstructed, labels),
                    "ece_10_bin": expected_ece(true, final_prediction, reconstructed),
                    "multiclass_brier": expected_brier(true, reconstructed, labels),
                }
                for name, value in expected_metrics.items():
                    close(float(metric_row[name]), float(value), f"{selector}/{budget}/{gate} {name}")
                counts = pd.Series(transitions).value_counts()
                for transition in ("Wrong->Correct", "Correct->Wrong", "Correct->Correct", "Wrong->Wrong"):
                    require(int(metric_row[transition]) == int(counts.get(transition, 0)), f"Transition count mismatch: {transition}")
                require(int(metric_row["query_count"]) == int(rows["selected_for_query"].sum()), "Metric query count mismatch")
                require(int(metric_row["gate_accept_count"]) == int(decision.sum()), "Gate accept count mismatch")
                precision, recall, f1, support = precision_recall_fscore_support(
                    true, final_prediction, labels=labels, zero_division=0
                )
                stored_class = per_class.loc[
                    per_class["selector"].eq(selector)
                    & np.isclose(per_class["budget_fraction"], budget)
                    & per_class["gate"].eq(gate)
                ].sort_values("label")
                expected_class = pd.DataFrame({"label": labels, "precision": precision, "recall": recall, "f1": f1, "support": support}).sort_values("label")
                require(stored_class["label"].tolist() == expected_class["label"].tolist(), "Per-class label mismatch")
                for name in ("precision", "recall", "f1", "support"):
                    require(np.allclose(stored_class[name], expected_class[name]), f"Per-class {name} mismatch")
                expected_confusion = confusion_matrix(true, final_prediction, labels=labels)
                stored_confusion = confusions.loc[
                    confusions["selector"].eq(selector)
                    & np.isclose(confusions["budget_fraction"], budget)
                    & confusions["gate"].eq(gate)
                ]
                pivot = stored_confusion.pivot(index="true_label", columns="predicted_label", values="count").reindex(index=labels, columns=labels).to_numpy()
                require(np.array_equal(pivot, expected_confusion), "Confusion matrix mismatch")
                checks += 17
    return checks


def verify_stage_c_output(output: Path) -> dict[str, object]:
    config = json.loads((output / "run_configuration.json").read_text(encoding="utf-8"))
    require(config["evaluation_mode"] == "OFFLINE PRE-COLLECTED-NOTE REPLAY", "Evaluation mode label mismatch")
    require(not set(config["selector_feature_columns"]) & set(config["forbidden_selector_fields"]), "Selector configuration includes forbidden fields")
    labels = list(map(str, config["labels"]))
    checks = 2
    for seed in config["seeds"]:
        checks += verify_seed(output / f"seed_{seed}", labels, config)
    source_count = verify_source_hashes(output)
    artifact_count = verify_manifest(output)
    return {
        "status": "PASS",
        "empirical": bool(config["empirical"]),
        "evaluation_mode": config["evaluation_mode"],
        "seeds_verified": len(config["seeds"]),
        "checks": checks,
        "source_hashes_verified": source_count,
        "artifacts_verified": artifact_count,
    }


def blocked_verification() -> dict[str, object]:
    required = [
        ROOT / "run_stage_c_offline_replay.py",
        ROOT / "verify_stage_c_results.py",
        ROOT / "src" / "smartnote_abc" / "stage_c.py",
        ROOT / "src" / "smartnote_abc" / "gating.py",
        ROOT / "src" / "smartnote_abc" / "selectors.py",
        ROOT / "tests" / "test_stage_c_pipeline.py",
        ROOT / "outputs" / "stage_c" / "STAGE_C_STATUS.md",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    require(not missing, f"Missing Stage C readiness artifacts: {missing}")
    status = (ROOT / "outputs" / "stage_c" / "STAGE_C_STATUS.md").read_text(encoding="utf-8")
    require("BLOCKED" in status, "Stage C lacks an explicit blocked status")
    return {
        "status": "PASS_BLOCKED",
        "empirical_results_verified": 0,
        "readiness_artifacts_verified": len(required),
        "reason": "Genuine notes and/or independently established reference labels are unavailable",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Stage C result verifier")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stage_c" / "empirical_v1")
    args = parser.parse_args()
    if args.output.exists():
        result = verify_stage_c_output(args.output)
        write_json(args.output / "INDEPENDENT_VERIFICATION.json", result)
    else:
        result = blocked_verification()
        write_json(ROOT / "verification" / "STAGE_C_BLOCKED_VERIFICATION.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
