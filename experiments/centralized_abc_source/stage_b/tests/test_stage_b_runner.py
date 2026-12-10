from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from run_same_model_notes import _brier, run_stage_b
from smartnote_abc.metrics import classification_outputs, explicit_label_log_loss
from smartnote_abc.notes import (
    NEUTRAL_QUESTION,
    UnifiedOptionalNoteModel,
    build_note_training_variants,
    make_participant_group_split,
    merge_stage_b_inputs,
    validate_collection_metadata,
    validate_genuine_note_schema,
)
from verify_stage_b_results import verify_manifest, verify_seed


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    transaction_rows, note_rows = [], []
    labels = ["food", "travel", "shopping"]
    for participant_index in range(15):
        participant = f"synthetic_p{participant_index:02d}"
        for item in range(6):
            record = f"synthetic_r{participant_index:02d}_{item:02d}"
            label = labels[item % len(labels)]
            answered = item % 4 != 3
            transaction_rows.append({
                "record_id": record,
                "participant_id": participant,
                "Transaction Type": "DEB",
                "Transaction Description": f"fixture merchant {participant_index} purpose {item}",
                "Debit Amount": float(10 + item),
                "Credit Amount": np.nan,
            })
            note_rows.append({
                "record_id": record,
                "participant_id": participant,
                "note_text": f"synthetic {label} purpose token {participant_index}" if answered else "",
                "note_status": "answered" if answered else "skipped",
                "question_type": "purpose_clarification_v1",
                "response_time": float(2 + item) if answered else np.nan,
                "collection_timestamp": "2026-01-01T00:00:00Z",
                "selected_for_query": True,
                "consent_status": "synthetic_fixture",
                "reference_label": label,
                "reference_label_status": "confirmed",
                "reference_label_provenance": "synthetic engineering fixture only",
            })
    metadata = {
        "collection_version": "synthetic_engineering_fixture_v1",
        "study_approval_status": "engineering_fixture",
        "approval_reference": "not applicable",
        "consent_process_version": "not applicable",
        "data_use_authorized": False,
        "genuine_owner_clarifications": False,
        "reference_label_process": "fixture generator",
        "reference_label_blinded_to_model": True,
        "response_time_unit": "seconds",
        "taxonomy_version": "fixture_v1",
        "label_universe": labels,
        "collection_question": NEUTRAL_QUESTION,
    }
    return pd.DataFrame(transaction_rows), pd.DataFrame(note_rows), metadata


def test_schema_provenance_and_duplicate_protection() -> None:
    transactions, notes, metadata = _fixture()
    assert validate_collection_metadata(metadata, empirical=False) == []
    assert validate_genuine_note_schema(notes, require_empirical_labels=False) == []
    assert any("consent_status" in error for error in validate_genuine_note_schema(notes, require_empirical_labels=True))
    duplicate = pd.concat([notes, notes.iloc[[0]]], ignore_index=True)
    assert any("unique" in error for error in validate_genuine_note_schema(duplicate, require_empirical_labels=False))
    notes.loc[0, "note_status"] = "unknown"
    assert any("Non-answered" in error for error in validate_genuine_note_schema(notes, require_empirical_labels=False))


def test_non_alphabetical_probability_order_metrics_regression() -> None:
    labels = ["food", "travel", "shopping"]
    truth = np.asarray(["food", "travel", "shopping", "food"])
    probabilities = np.asarray(
        [
            [0.70, 0.20, 0.10],
            [0.10, 0.60, 0.30],
            [0.20, 0.50, 0.30],
            [0.40, 0.35, 0.25],
        ]
    )
    prediction = np.asarray(labels)[np.argmax(probabilities, axis=1)]
    metrics, _, _ = classification_outputs(truth, prediction, probabilities, labels)
    expected_log_loss = -float(np.mean(np.log([0.70, 0.60, 0.30, 0.40])))
    expected_brier = 0.43125
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(5.0 / 9.0)
    assert metrics["log_loss"] == pytest.approx(expected_log_loss)
    assert explicit_label_log_loss(truth, probabilities, labels) == pytest.approx(expected_log_loss)
    assert _brier(truth, probabilities, labels) == pytest.approx(expected_brier)


def test_record_matching_and_participant_group_split() -> None:
    transactions, notes, _ = _fixture()
    merged = merge_stage_b_inputs(transactions, notes)
    partition = make_participant_group_split(merged, 42)
    with_partition = merged.assign(partition=partition)
    assert set(partition) == {"train", "validation", "test"}
    assert with_partition.groupby("participant_id")["partition"].nunique().max() == 1
    assert with_partition.groupby("description_group_id")["partition"].nunique().max() == 1
    broken = notes.copy()
    broken.loc[0, "participant_id"] = "different"
    with pytest.raises(ValueError, match="Participant identifiers"):
        merge_stage_b_inputs(transactions, broken)


def test_training_only_note_tfidf_and_frozen_inference() -> None:
    transactions, notes, _ = _fixture()
    merged = merge_stage_b_inputs(transactions, notes)
    train = merged.iloc[:60].copy()
    held_out = merged.iloc[60:].copy()
    held_out.loc[held_out["note_status"].eq("answered"), "note_text"] += " holdoutsecret"
    variants = build_note_training_variants(train, note_dropout=0.5, seed=42)
    assert np.allclose(variants.groupby("record_id")["sample_weight"].sum(), 1.0)
    model = UnifiedOptionalNoteModel(seed=42).fit(variants)
    assert "holdoutsecret" not in model.note_vectorizer.vocabulary_
    before = model.fingerprint()
    pair = model.predict_pair(held_out)
    assert pair.fingerprint_before == pair.fingerprint_after == before == model.fingerprint()
    nonanswer = ~held_out["note_status"].eq("answered").to_numpy()
    assert np.array_equal(pair.before_labels[nonanswer], pair.after_labels[nonanswer])
    assert np.allclose(pair.before_probabilities[nonanswer], pair.after_probabilities[nonanswer])


def test_full_runner_and_independent_verifier_with_synthetic_fixture(tmp_path: Path) -> None:
    transactions, notes, metadata = _fixture()
    output = tmp_path / "synthetic_engineering_fixture"
    configuration = run_stage_b(
        transactions,
        notes,
        metadata,
        output,
        seeds=[42],
        empirical=False,
        c_grid=[0.1],
        class_weights=[None],
        bootstrap_resamples=20,
    )
    assert configuration["status"] == "ENGINEERING_FIXTURE_PASS"
    assert (output / "seed_42" / "test_predictions.csv").exists()
    assert verify_seed(output / "seed_42", metadata["label_universe"]) >= 20
    assert verify_manifest(output) > 0
    predictions = pd.read_csv(output / "seed_42" / "test_predictions.csv")
    expected = np.select(
        [
            predictions["prediction_before"].eq(predictions["true_label"]) & predictions["prediction_after"].eq(predictions["true_label"]),
            predictions["prediction_before"].eq(predictions["true_label"]) & ~predictions["prediction_after"].eq(predictions["true_label"]),
            ~predictions["prediction_before"].eq(predictions["true_label"]) & predictions["prediction_after"].eq(predictions["true_label"]),
        ],
        ["Correct->Correct", "Correct->Wrong", "Wrong->Correct"],
        default="Wrong->Wrong",
    )
    assert np.array_equal(expected, predictions["transition"].to_numpy())
    config = json.loads((output / "run_configuration.json").read_text(encoding="utf-8"))
    assert config["empirical"] is False
