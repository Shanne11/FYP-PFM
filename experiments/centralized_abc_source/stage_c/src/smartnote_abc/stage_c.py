from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from .gating import (
    GATE_FEATURES,
    apply_gate,
    fit_learned_gate,
    tune_learned_gate_threshold_with_trace,
    tune_simple_gate_with_trace,
)
from .io_utils import sha256_file, write_json
from .metrics import aligned_probabilities, classification_outputs, probability_column
from .notes import (
    PRIMARY_REFERENCE_STATUSES,
    UnifiedOptionalNoteModel,
    build_note_training_variants,
    make_participant_group_split,
    merge_stage_b_inputs,
    transition_labels,
    validate_collection_metadata,
    validate_genuine_note_schema,
)
from .selectors import PRE_RESPONSE_FEATURES, build_oof_benefit_targets, fit_benefit_selector, select_budget


BUDGETS = (0.05, 0.10, 0.20, 0.30)
SELECTORS = ("no_query", "random", "entropy", "margin", "learned_benefit")
GATES = ("G0", "G1", "G2", "G3")
TOKEN = re.compile(r"[a-z0-9]+")
FORBIDDEN_SELECTOR_FIELDS = {
    "note_text",
    "note_status",
    "reference_label",
    "true_label",
    "prediction_after",
    "confidence_after",
    "transition",
}


def _tokens(value: object) -> set[str]:
    return set(TOKEN.findall("" if value is None else str(value).lower()))


def normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    array = np.asarray(probabilities, dtype=float)
    clipped = np.clip(array, np.finfo(float).eps, 1.0)
    denominator = math.log(array.shape[1]) if array.shape[1] > 1 else 1.0
    return -(clipped * np.log(clipped)).sum(axis=1) / denominator


def top_two_margin(probabilities: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.asarray(probabilities, dtype=float), axis=1)
    if ordered.shape[1] < 2:
        return np.ones(len(ordered), dtype=float)
    return ordered[:, -1] - ordered[:, -2]


def pre_response_features(frame: pd.DataFrame, before_probabilities: np.ndarray) -> pd.DataFrame:
    """Build only information available before a clarification request."""
    required = {"record_id", "Transaction Type", "Debit Amount", "Credit Amount"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing pre-response inputs: {sorted(missing)}")
    result = pd.DataFrame(index=frame.index)
    result["record_id"] = frame["record_id"].astype(str)
    result["base_confidence"] = np.asarray(before_probabilities).max(axis=1)
    result["base_entropy"] = normalized_entropy(before_probabilities)
    result["base_top_two_margin"] = top_two_margin(before_probabilities)
    result["metadata_missing_count"] = frame[["Transaction Type", "Debit Amount", "Credit Amount"]].isna().sum(axis=1)
    if FORBIDDEN_SELECTOR_FIELDS.intersection(result.columns):
        raise AssertionError("Post-response or reference-label information entered selector features")
    return result


def gate_features(
    frame: pd.DataFrame,
    before_probabilities: np.ndarray,
    after_probabilities: np.ndarray,
    before_predictions: np.ndarray,
    after_predictions: np.ndarray,
    *,
    note_available: np.ndarray | None = None,
) -> pd.DataFrame:
    before_entropy = normalized_entropy(before_probabilities)
    after_entropy = normalized_entropy(after_probabilities)
    if note_available is None:
        note_available = (
            frame["note_status"].eq("answered")
            & frame["note_text"].fillna("").astype(str).str.strip().ne("")
        ).to_numpy()
    rows = []
    for position in range(len(frame)):
        available = bool(note_available[position])
        description_tokens = _tokens(frame.iloc[position]["Transaction Description"])
        note_tokens = _tokens(frame.iloc[position]["note_text"]) if available else set()
        union = description_tokens | note_tokens
        overlap = description_tokens & note_tokens
        rows.append(
            {
                "note_missing": 0 if available else 1,
                "lexical_redundancy": float(len(overlap) / len(note_tokens)) if note_tokens else 0.0,
                "new_purpose_information": float(len(note_tokens - description_tokens) / len(note_tokens)) if note_tokens else 0.0,
                "prediction_changed": int(str(before_predictions[position]) != str(after_predictions[position])),
                "confidence_change": float(after_probabilities[position].max() - before_probabilities[position].max()),
                "entropy_change": float(after_entropy[position] - before_entropy[position]),
            }
        )
    result = pd.DataFrame(rows, index=frame.index)
    if set(result.columns) != set(GATE_FEATURES):
        raise AssertionError("Gate feature contract changed")
    return result.loc[:, GATE_FEATURES]


def _linked_components(frame: pd.DataFrame) -> pd.Series:
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for participant, description_group in zip(
        frame["participant_id"].astype(str), frame["description_group_id"].astype(str)
    ):
        union("p:" + participant, "g:" + description_group)
    return frame["participant_id"].astype(str).map(lambda value: find("p:" + value))


def generate_grouped_oof_predictions(
    outer_train: pd.DataFrame,
    labels: list[str],
    *,
    seed: int,
    c_value: float,
    class_weight: str | None,
    note_dropout: float,
    requested_folds: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate note benefit targets entirely inside the outer training partition."""
    components = _linked_components(outer_train)
    fold_count = min(requested_folds, int(components.nunique()))
    if fold_count < 2:
        raise ValueError("Grouped OOF generation requires at least two independent linked components")
    splitter = GroupKFold(n_splits=fold_count)
    predictions: list[pd.DataFrame] = []
    assignments: list[pd.DataFrame] = []
    for fold, (fit_positions, holdout_positions) in enumerate(
        splitter.split(outer_train, groups=components), start=1
    ):
        fit = outer_train.iloc[fit_positions].copy()
        holdout = outer_train.iloc[holdout_positions].copy()
        fit_participants = set(fit["participant_id"].astype(str))
        holdout_participants = set(holdout["participant_id"].astype(str))
        fit_groups = set(fit["description_group_id"].astype(str))
        holdout_groups = set(holdout["description_group_id"].astype(str))
        if fit_participants & holdout_participants or fit_groups & holdout_groups:
            raise AssertionError("Participant or description-group leakage in grouped OOF fold")
        variants = build_note_training_variants(fit, note_dropout=note_dropout, seed=seed + fold)
        model = UnifiedOptionalNoteModel(c_value, class_weight, seed + fold).fit(variants)
        pair = model.predict_pair(holdout)
        before_probability = aligned_probabilities(pair.before_probabilities, model.classes_, labels)
        after_probability = aligned_probabilities(pair.after_probabilities, model.classes_, labels)
        before_prediction = np.asarray(labels)[np.argmax(before_probability, axis=1)]
        after_prediction = np.asarray(labels)[np.argmax(after_probability, axis=1)]
        pre = pre_response_features(holdout, before_probability)
        gate = gate_features(
            holdout,
            before_probability,
            after_probability,
            before_prediction,
            after_prediction,
        )
        oof = pd.concat(
            [
                holdout.reset_index(drop=True),
                pre.drop(columns=["record_id"]).reset_index(drop=True),
                gate.reset_index(drop=True),
            ],
            axis=1,
        )
        oof["prediction_before"] = before_prediction
        oof["prediction_after"] = after_prediction
        oof["true_label"] = holdout["reference_label"].astype(str).to_numpy()
        oof["oof_fold"] = fold
        oof["oof_is_leakage_safe"] = True
        oof["oof_model_fingerprint"] = model.fingerprint()
        predictions.append(oof)
        assignments.append(
            holdout[["record_id", "participant_id", "description_group_id"]]
            .assign(oof_fold=fold, oof_is_leakage_safe=True)
        )
    combined = pd.concat(predictions, ignore_index=True)
    assignment = pd.concat(assignments, ignore_index=True)
    if set(combined["record_id"].astype(str)) != set(outer_train["record_id"].astype(str)):
        raise AssertionError("Grouped OOF predictions do not cover the complete outer training partition")
    combined["benefit_target"] = build_oof_benefit_targets(combined)
    return combined, assignment


def benefit_scores(frame: pd.DataFrame, classifier: Any) -> np.ndarray:
    probabilities = classifier.predict_proba(frame.loc[:, PRE_RESPONSE_FEATURES])
    expected = np.zeros(len(frame), dtype=float)
    for label, probability in zip(classifier.classes_, probabilities.T):
        expected += float(label) * probability
    return expected


def selector_decision(
    method: str,
    frame: pd.DataFrame,
    budget_fraction: float,
    seed: int,
    learned_selector: Any | None,
) -> tuple[pd.Series, np.ndarray]:
    pre = frame.loc[:, ["record_id", *PRE_RESPONSE_FEATURES]].copy()
    if method == "no_query":
        return pd.Series(False, index=frame.index), np.zeros(len(frame), dtype=float)
    if method == "random":
        score = np.random.default_rng(seed).random(len(frame))
        return select_budget(pre, score, budget_fraction, True, seed), score
    if method == "entropy":
        score = pre["base_entropy"].to_numpy(float)
        return select_budget(pre, score, budget_fraction, True, seed), score
    if method == "margin":
        score = pre["base_top_two_margin"].to_numpy(float)
        return select_budget(pre, score, budget_fraction, False, seed), score
    if method == "learned_benefit":
        if learned_selector is None:
            raise ValueError("learned_benefit requires a fitted grouped-OOF selector")
        score = benefit_scores(pre, learned_selector)
        return select_budget(pre, score, budget_fraction, True, seed), score
    raise ValueError(f"Unknown selector: {method}")


def _ece(true: np.ndarray, prediction: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    correctness = (prediction == true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if index == 0:
            mask |= confidence == 0
        if mask.any():
            value += float(mask.mean() * abs(correctness[mask].mean() - confidence[mask].mean()))
    return value


def _brier(true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> float:
    label_index = {label: index for index, label in enumerate(labels)}
    one_hot = np.zeros_like(probabilities)
    for row, label in enumerate(true):
        one_hot[row, label_index[str(label)]] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def _tune_unified(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    labels: list[str],
    *,
    seed: int,
    note_dropout: float,
    c_grid: list[float],
    class_weights: list[str | None],
) -> tuple[UnifiedOptionalNoteModel, pd.DataFrame, dict[str, Any]]:
    variants = build_note_training_variants(train, note_dropout=note_dropout, seed=seed)
    attempts: list[dict[str, Any]] = []
    for c_value in c_grid:
        for class_weight in class_weights:
            started = time.perf_counter()
            model = UnifiedOptionalNoteModel(c_value, class_weight, seed).fit(variants)
            pair = model.predict_pair(validation)
            before_probability = aligned_probabilities(pair.before_probabilities, model.classes_, labels)
            after_probability = aligned_probabilities(pair.after_probabilities, model.classes_, labels)
            before_prediction = np.asarray(labels)[np.argmax(before_probability, axis=1)]
            after_prediction = np.asarray(labels)[np.argmax(after_probability, axis=1)]
            attempts.append(
                {
                    "C": c_value,
                    "class_weight": class_weight,
                    "validation_after_macro_f1": float(
                        f1_score(validation["reference_label"], after_prediction, labels=labels, average="macro", zero_division=0)
                    ),
                    "validation_before_macro_f1": float(
                        f1_score(validation["reference_label"], before_prediction, labels=labels, average="macro", zero_division=0)
                    ),
                    "validation_after_accuracy": float(accuracy_score(validation["reference_label"], after_prediction)),
                    "validation_before_accuracy": float(accuracy_score(validation["reference_label"], before_prediction)),
                    "seconds": time.perf_counter() - started,
                }
            )
    attempts_frame = pd.DataFrame(attempts).sort_values(
        ["validation_after_macro_f1", "validation_before_macro_f1", "validation_after_accuracy", "C"],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    selected = attempts_frame.iloc[0].to_dict()
    if pd.isna(selected["class_weight"]):
        selected["class_weight"] = None
    final = UnifiedOptionalNoteModel(float(selected["C"]), selected["class_weight"], seed).fit(variants)
    return final, attempts_frame.reset_index(drop=True), selected


def _artifact_manifest(directory: Path) -> None:
    files = sorted(path for path in directory.rglob("*") if path.is_file() and path.name != "artifact_manifest.json")
    entries = [
        {"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in files
    ]
    write_json(directory / "artifact_manifest.json", {"artifact_count": len(entries), "artifacts": entries})


def run_stage_c_offline_replay(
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
    gate_thresholds: list[float] | None = None,
    budgets: tuple[float, ...] = BUDGETS,
    input_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    errors = validate_collection_metadata(collection_metadata, empirical=empirical)
    errors.extend(validate_genuine_note_schema(notes, require_empirical_labels=empirical))
    if errors:
        raise ValueError("; ".join(errors))
    frame = merge_stage_b_inputs(transactions, notes)
    frame = frame.loc[frame["reference_label_status"].isin(PRIMARY_REFERENCE_STATUSES)].copy()
    labels = list(map(str, collection_metadata["label_universe"]))
    outside = sorted(set(frame["reference_label"].astype(str)) - set(labels))
    if outside:
        raise ValueError(f"Reference labels outside frozen label universe: {outside}")
    output_dir.mkdir(parents=True, exist_ok=False)
    c_grid = c_grid or [0.1, 1.0, 10.0]
    class_weights = class_weights or [None, "balanced"]
    gate_thresholds = gate_thresholds or [0.0, 0.25, 0.50, 0.75, 1.0]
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
            raise ValueError(f"Seed {seed} training partition has fewer than two categories")

        unified, tuning_attempts, selected_config = _tune_unified(
            train,
            validation,
            labels,
            seed=seed,
            note_dropout=note_dropout,
            c_grid=c_grid,
            class_weights=class_weights,
        )
        tuning_attempts.to_csv(seed_dir / "stage_b_unified_tuning_attempts.csv", index=False)
        write_json(seed_dir / "selected_unified_config.json", selected_config)
        joblib.dump(unified, seed_dir / "frozen_unified_model.joblib")

        validation_pair = unified.predict_pair(validation)
        validation_before_probability = aligned_probabilities(validation_pair.before_probabilities, unified.classes_, labels)
        validation_after_probability = aligned_probabilities(validation_pair.after_probabilities, unified.classes_, labels)
        validation_before_prediction = np.asarray(labels)[np.argmax(validation_before_probability, axis=1)]
        validation_after_prediction = np.asarray(labels)[np.argmax(validation_after_probability, axis=1)]
        validation_gate = gate_features(
            validation,
            validation_before_probability,
            validation_after_probability,
            validation_before_prediction,
            validation_after_prediction,
        )
        validation_gate["prediction_before"] = validation_before_prediction
        validation_gate["prediction_after"] = validation_after_prediction
        validation_gate["true_label"] = validation["reference_label"].astype(str).to_numpy()

        oof, fold_assignments = generate_grouped_oof_predictions(
            train,
            labels,
            seed=seed,
            c_value=float(selected_config["C"]),
            class_weight=selected_config["class_weight"],
            note_dropout=note_dropout,
        )
        oof_columns = [
            "record_id", "participant_id", "description_group_id", "oof_fold", "oof_is_leakage_safe",
            "prediction_before", "prediction_after", "true_label", "benefit_target", "oof_model_fingerprint",
            *PRE_RESPONSE_FEATURES, *GATE_FEATURES,
        ]
        oof.loc[:, oof_columns].to_csv(seed_dir / "grouped_oof_predictions.csv", index=False)
        fold_assignments.to_csv(seed_dir / "oof_fold_assignments.csv", index=False)
        learned_selector = fit_benefit_selector(oof)
        joblib.dump(learned_selector, seed_dir / "learned_benefit_selector.joblib")
        learned_gate = fit_learned_gate(oof)
        g2_threshold, g2_trace = tune_simple_gate_with_trace(validation_gate, gate_thresholds, labels)
        g3_threshold, g3_trace = tune_learned_gate_threshold_with_trace(
            learned_gate, validation_gate, gate_thresholds, labels
        )
        pd.concat([g2_trace, g3_trace], ignore_index=True).to_csv(seed_dir / "gate_threshold_attempts.csv", index=False)
        joblib.dump(learned_gate, seed_dir / "learned_gate.joblib")

        full_test_pair = unified.predict_pair(test)
        if full_test_pair.fingerprint_before != full_test_pair.fingerprint_after:
            raise AssertionError("Frozen unified model changed during test prediction")
        test_before_probability = aligned_probabilities(full_test_pair.before_probabilities, unified.classes_, labels)
        test_before_prediction = np.asarray(labels)[np.argmax(test_before_probability, axis=1)]
        pre_test = pre_response_features(test, test_before_probability)
        if FORBIDDEN_SELECTOR_FIELDS.intersection(pre_test.columns):
            raise AssertionError("Forbidden information entered query selection")

        prediction_rows: list[pd.DataFrame] = []
        metric_rows: list[dict[str, Any]] = []
        per_class_rows: list[pd.DataFrame] = []
        confusion_rows: list[pd.DataFrame] = []
        truth = test["reference_label"].astype(str).to_numpy()
        selector_trace: list[dict[str, Any]] = []
        query_decision_rows: list[pd.DataFrame] = []
        for selector_name in SELECTORS:
            for budget in budgets:
                selected, score = selector_decision(
                    selector_name,
                    pre_test,
                    budget,
                    seed,
                    learned_selector,
                )
                selected_array = selected.to_numpy(bool)
                query_decision = pre_test.copy()
                query_decision["seed"] = seed
                query_decision["selector"] = selector_name
                query_decision["budget_fraction"] = budget
                query_decision["query_score"] = score
                query_decision["selected_for_query"] = selected_array
                query_decision_rows.append(query_decision)
                note_available = (
                    selected_array
                    & test["note_status"].eq("answered").to_numpy()
                    & test["note_text"].fillna("").astype(str).str.strip().ne("").to_numpy()
                )
                revealed = test.copy()
                revealed.loc[~note_available, "note_text"] = ""
                revealed.loc[~note_available, "note_status"] = "no_response"
                pair = unified.predict_pair(revealed)
                if not (pair.fingerprint_before == pair.fingerprint_after == unified.fingerprint()):
                    raise AssertionError("Unified model fingerprint changed during replay")
                before_probability = aligned_probabilities(pair.before_probabilities, unified.classes_, labels)
                after_probability = aligned_probabilities(pair.after_probabilities, unified.classes_, labels)
                if not np.allclose(before_probability, test_before_probability):
                    raise AssertionError("No-note predictions changed across query strategies")
                before_prediction = np.asarray(labels)[np.argmax(before_probability, axis=1)]
                after_prediction = np.asarray(labels)[np.argmax(after_probability, axis=1)]
                gate_frame = gate_features(
                    revealed,
                    before_probability,
                    after_probability,
                    before_prediction,
                    after_prediction,
                    note_available=note_available,
                )
                gate_frame["prediction_before"] = before_prediction
                gate_frame["prediction_after"] = after_prediction
                gate_frame["true_label"] = truth
                selector_trace.append(
                    {
                        "selector": selector_name,
                        "budget_fraction": budget,
                        "eligible_records": len(test),
                        "budget_limit_count": int(math.ceil(len(test) * budget)),
                        "selected_records": int(selected_array.sum()),
                        "score_uses_only_pre_response_features": True,
                    }
                )
                for gate_name in GATES:
                    threshold = g2_threshold if gate_name == "G2" else g3_threshold if gate_name == "G3" else 0.0
                    decision = apply_gate(
                        gate_name,
                        gate_frame,
                        threshold=threshold,
                        learned_gate=learned_gate if gate_name == "G3" else None,
                    )
                    use_after = decision.eq("use_note_prediction").to_numpy()
                    if (use_after & ~note_available).any():
                        raise AssertionError("Gate used a note that was not selected and available")
                    final_probability = np.where(use_after[:, None], after_probability, before_probability)
                    final_prediction = np.asarray(labels)[np.argmax(final_probability, axis=1)]
                    transition = transition_labels(before_prediction, final_prediction, truth)
                    output = test[
                        ["record_id", "participant_id", "description_group_id", "note_status", "reference_label_provenance"]
                    ].copy()
                    output["run_id"] = f"stage_c_seed_{seed}_{selector_name}_{budget:.2f}_{gate_name}"
                    output["seed"] = seed
                    output["split_id"] = f"stage_c_seed_{seed}"
                    output["evaluation_mode"] = "OFFLINE PRE-COLLECTED-NOTE REPLAY"
                    output["selector"] = selector_name
                    output["budget_fraction"] = budget
                    output["budget_limit_count"] = int(math.ceil(len(test) * budget))
                    output["query_score"] = score
                    for feature_name in PRE_RESPONSE_FEATURES:
                        output[feature_name] = pre_test[feature_name].to_numpy()
                    output["selected_for_query"] = selected_array
                    output["note_available_after_query"] = note_available
                    output["gate"] = gate_name
                    output["gate_threshold"] = threshold
                    output["gate_decision"] = decision.to_numpy()
                    output["true_label"] = truth
                    output["prediction_before"] = before_prediction
                    output["prediction_after"] = after_prediction
                    output["final_prediction"] = final_prediction
                    output["transition"] = transition
                    output["confidence_before"] = before_probability.max(axis=1)
                    output["confidence_after"] = after_probability.max(axis=1)
                    output["final_confidence"] = final_probability.max(axis=1)
                    output["confidence_change"] = output["final_confidence"] - output["confidence_before"]
                    for feature_name in GATE_FEATURES:
                        output[f"gate_{feature_name}"] = gate_frame[feature_name].to_numpy()
                    for index, _label in enumerate(labels):
                        suffix = probability_column(index)
                        output[f"before_{suffix}"] = before_probability[:, index]
                        output[f"after_{suffix}"] = after_probability[:, index]
                        output[f"final_{suffix}"] = final_probability[:, index]
                    prediction_rows.append(output)

                    metrics, per_class, confusion = classification_outputs(
                        truth, final_prediction, final_probability, labels
                    )
                    transition_counts = pd.Series(transition).value_counts()
                    wrong_to_correct = int(transition_counts.get("Wrong->Correct", 0))
                    correct_to_wrong = int(transition_counts.get("Correct->Wrong", 0))
                    query_count = int(selected_array.sum())
                    budget_limit = int(math.ceil(len(test) * budget))
                    metrics.update(
                        {
                            "seed": seed,
                            "split": "test",
                            "evaluation_mode": "OFFLINE PRE-COLLECTED-NOTE REPLAY",
                            "selector": selector_name,
                            "budget_fraction": budget,
                            "budget_limit_count": budget_limit,
                            "query_count": query_count,
                            "budget_utilisation": float(query_count / budget_limit) if budget_limit else 0.0,
                            "gate": gate_name,
                            "gate_threshold": threshold,
                            "gate_accept_count": int(use_after.sum()),
                            "gate_reject_count": int(len(test) - use_after.sum()),
                            "Wrong->Correct": wrong_to_correct,
                            "Correct->Wrong": correct_to_wrong,
                            "Correct->Correct": int(transition_counts.get("Correct->Correct", 0)),
                            "Wrong->Wrong": int(transition_counts.get("Wrong->Wrong", 0)),
                            "net_corrections": wrong_to_correct - correct_to_wrong,
                            "net_correction_rate": float((wrong_to_correct - correct_to_wrong) / len(test)),
                            "harm_rate": float(correct_to_wrong / len(test)),
                            "ece_10_bin": _ece(truth, final_prediction, final_probability),
                            "multiclass_brier": _brier(truth, final_probability, labels),
                            "mean_confidence_change": float(output["confidence_change"].mean()),
                        }
                    )
                    metric_rows.append(metrics)
                    per_class.insert(0, "gate", gate_name)
                    per_class.insert(0, "budget_fraction", budget)
                    per_class.insert(0, "selector", selector_name)
                    per_class.insert(0, "seed", seed)
                    per_class_rows.append(per_class)
                    confusion_long = confusion.melt(id_vars="true_label", var_name="predicted_label", value_name="count")
                    confusion_long.insert(0, "gate", gate_name)
                    confusion_long.insert(0, "budget_fraction", budget)
                    confusion_long.insert(0, "selector", selector_name)
                    confusion_long.insert(0, "seed", seed)
                    confusion_rows.append(confusion_long)

        predictions_frame = pd.concat(prediction_rows, ignore_index=True)
        predictions_frame.to_csv(seed_dir / "offline_replay_predictions.csv", index=False)
        pd.DataFrame(metric_rows).to_csv(seed_dir / "offline_replay_metrics.csv", index=False)
        pd.concat(per_class_rows, ignore_index=True).to_csv(seed_dir / "per_class_metrics.csv", index=False)
        pd.concat(confusion_rows, ignore_index=True).to_csv(seed_dir / "confusion_matrices.csv", index=False)
        pd.DataFrame(selector_trace).drop_duplicates().to_csv(seed_dir / "selector_budget_trace.csv", index=False)
        pd.concat(query_decision_rows, ignore_index=True).to_csv(seed_dir / "query_decisions.csv", index=False)
        write_json(seed_dir / "probability_mapping.json", {str(index): label for index, label in enumerate(labels)})
        write_json(
            seed_dir / "fingerprints.json",
            {
                "unified_before": full_test_pair.fingerprint_before,
                "unified_after": full_test_pair.fingerprint_after,
                "frozen_match": full_test_pair.fingerprint_before == full_test_pair.fingerprint_after,
                "unified_artifact_sha256": sha256_file(seed_dir / "frozen_unified_model.joblib"),
                "learned_selector_artifact_sha256": sha256_file(seed_dir / "learned_benefit_selector.joblib"),
                "learned_gate_artifact_sha256": sha256_file(seed_dir / "learned_gate.joblib"),
            },
        )
        seed_summaries.append(
            {
                "seed": seed,
                "train_records": len(train),
                "validation_records": len(validation),
                "test_records": len(test),
                "replay_rows": len(predictions_frame),
                "fingerprint_match": True,
            }
        )

    pd.DataFrame(seed_summaries).to_csv(output_dir / "seed_summary.csv", index=False)
    configuration = {
        "status": "COMPLETED" if empirical else "ENGINEERING_FIXTURE_PASS",
        "empirical": empirical,
        "evaluation_mode": "OFFLINE PRE-COLLECTED-NOTE REPLAY",
        "seeds": seeds,
        "labels": labels,
        "budgets": list(budgets),
        "selectors": list(SELECTORS),
        "gates": list(GATES),
        "selector_feature_columns": list(PRE_RESPONSE_FEATURES),
        "forbidden_selector_fields": sorted(FORBIDDEN_SELECTOR_FIELDS),
        "note_dropout": note_dropout,
        "C_grid": c_grid,
        "class_weight_grid": class_weights,
        "gate_threshold_grid": gate_thresholds,
        "split": "participant and description-group connected-component disjoint 70/15/15",
        "oof": "GroupKFold over linked participant/description components inside outer training only",
    }
    write_json(output_dir / "run_configuration.json", configuration)
    project_root = Path(__file__).resolve().parents[2]
    source_candidates = [
        Path(__file__).resolve(),
        project_root / "src" / "smartnote_abc" / "gating.py",
        project_root / "src" / "smartnote_abc" / "selectors.py",
        project_root / "src" / "smartnote_abc" / "notes.py",
        project_root / "src" / "smartnote_abc" / "metrics.py",
        project_root / "run_stage_c_offline_replay.py",
        project_root / "verify_stage_c_results.py",
    ]
    write_json(
        output_dir / "source_hashes.json",
        {
            path.relative_to(project_root).as_posix(): sha256_file(path)
            for path in source_candidates
            if path.exists()
        },
    )
    write_json(output_dir / "input_provenance.json", input_hashes or {"status": "in-memory engineering fixture"})
    _artifact_manifest(output_dir)
    return configuration

