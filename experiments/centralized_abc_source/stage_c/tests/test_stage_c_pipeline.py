from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.gating import apply_gate, fit_learned_gate, tune_simple_gate_with_trace
from smartnote_abc.notes import NEUTRAL_QUESTION
from smartnote_abc.selectors import build_oof_benefit_targets
from smartnote_abc.stage_c import (
    BUDGETS,
    gate_features,
    normalized_entropy,
    pre_response_features,
    run_stage_c_offline_replay,
    selector_decision,
    top_two_margin,
)
from verify_stage_c_results import verify_stage_c_output
import run_stage_c_offline_replay as stage_c_runner


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    transactions: list[dict[str, object]] = []
    notes: list[dict[str, object]] = []
    labels = ["food", "travel", "shopping"]
    for participant_index in range(18):
        participant = f"synthetic_p{participant_index:02d}"
        for item in range(6):
            record = f"synthetic_r{participant_index:02d}_{item:02d}"
            label = labels[item % 3]
            answered = item != 5
            transactions.append(
                {
                    "record_id": record,
                    "participant_id": participant,
                    "Transaction Type": "DEB",
                    "Transaction Description": f"generic fixture transaction participant {participant_index}",
                    "Debit Amount": 20.0,
                    "Credit Amount": np.nan,
                }
            )
            notes.append(
                {
                    "record_id": record,
                    "participant_id": participant,
                    "note_text": f"synthetic engineering {label} purpose" if answered else "",
                    "note_status": "answered" if answered else "skipped",
                    "question_type": "purpose_clarification_v1",
                    "response_time": 3.0 if answered else np.nan,
                    "collection_timestamp": "2026-10-14T10:00:00Z",
                    "selected_for_query": True,
                    "consent_status": "synthetic_fixture",
                    "reference_label": label,
                    "reference_label_status": "confirmed",
                    "reference_label_provenance": "synthetic engineering fixture only",
                }
            )
    metadata = {
        "collection_version": "synthetic_stage_c_fixture_v1",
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
    return pd.DataFrame(transactions), pd.DataFrame(notes), metadata


def test_g0_g1_g2_and_missing_note_fallback() -> None:
    frame = pd.DataFrame(
        {
            "note_missing": [0, 0, 1],
            "lexical_redundancy": [0.1, 0.2, 0.0],
            "new_purpose_information": [0.9, 0.1, 0.0],
            "prediction_changed": [1, 1, 0],
            "confidence_change": [0.2, 0.3, 0.0],
            "entropy_change": [-0.1, -0.1, 0.0],
        }
    )
    assert apply_gate("G0", frame).eq("retain_before_prediction").all()
    assert apply_gate("G1", frame).tolist() == [
        "use_note_prediction",
        "use_note_prediction",
        "retain_before_prediction",
    ]
    assert apply_gate("G2", frame, threshold=0.5).tolist() == [
        "use_note_prediction",
        "retain_before_prediction",
        "retain_before_prediction",
    ]


def test_g2_validation_tuning_and_g3_missing_fallback() -> None:
    validation = pd.DataFrame(
        {
            "note_missing": [0, 0, 1, 0],
            "lexical_redundancy": [0.0, 0.0, 0.0, 0.0],
            "new_purpose_information": [0.9, 0.4, 0.0, 0.8],
            "prediction_changed": [1, 1, 0, 1],
            "confidence_change": [0.2, 0.1, 0.0, 0.3],
            "entropy_change": [-0.1, -0.1, 0.0, -0.2],
            "prediction_before": ["a", "a", "b", "b"],
            "prediction_after": ["b", "b", "b", "a"],
            "true_label": ["b", "a", "b", "a"],
            "oof_is_leakage_safe": [True] * 4,
        }
    )
    threshold, trace = tune_simple_gate_with_trace(validation, [0.25, 0.75], ["a", "b"])
    assert threshold in {0.25, 0.75}
    assert len(trace) == 2
    gate = fit_learned_gate(validation)
    decision = apply_gate("G3", validation, threshold=0.0, learned_gate=gate)
    assert decision.iloc[2] == "retain_before_prediction"


def test_selector_reproducibility_ranking_budgets_and_ties() -> None:
    count = 20
    frame = pd.DataFrame(
        {
            "record_id": [f"r{index:02d}" for index in range(count)],
            "base_confidence": np.linspace(0.9, 0.3, count),
            "base_entropy": np.linspace(0.1, 0.9, count),
            "base_top_two_margin": np.linspace(0.8, 0.1, count),
            "metadata_missing_count": np.zeros(count),
        }
    )
    for budget in BUDGETS:
        expected = int(np.ceil(count * budget))
        random_a, _ = selector_decision("random", frame, budget, 42, None)
        random_b, _ = selector_decision("random", frame, budget, 42, None)
        assert random_a.equals(random_b)
        assert int(random_a.sum()) == expected
        entropy, _ = selector_decision("entropy", frame, budget, 42, None)
        margin, _ = selector_decision("margin", frame, budget, 42, None)
        assert int(entropy.sum()) == int(margin.sum()) == expected
    tied = frame.copy()
    tied["base_entropy"] = 0.5
    first, _ = selector_decision("entropy", tied, 0.20, 42, None)
    shuffled = tied.sample(frac=1, random_state=7)
    second, _ = selector_decision("entropy", shuffled, 0.20, 42, None)
    assert set(tied.loc[first, "record_id"]) == set(shuffled.loc[second, "record_id"])


def test_pre_response_features_exclude_notes_and_labels() -> None:
    transactions, notes, _ = _fixture()
    probabilities = np.tile([0.5, 0.3, 0.2], (len(transactions), 1))
    features = pre_response_features(transactions, probabilities)
    assert set(features.columns) == {
        "record_id",
        "base_confidence",
        "base_entropy",
        "base_top_two_margin",
        "metadata_missing_count",
    }
    assert "note_text" not in features and "reference_label" not in features
    assert np.allclose(features["base_entropy"], normalized_entropy(probabilities))
    assert np.allclose(features["base_top_two_margin"], top_two_margin(probabilities))


def test_benefit_target_correctness_and_group_isolation_checks() -> None:
    frame = pd.DataFrame(
        {
            "record_id": ["r1", "r2", "r3"],
            "participant_id": ["p1", "p2", "p3"],
            "description_group_id": ["g1", "g2", "g3"],
            "prediction_before": ["a", "a", "b"],
            "prediction_after": ["b", "b", "a"],
            "true_label": ["b", "a", "c"],
            "oof_fold": [1, 2, 3],
            "oof_is_leakage_safe": [True, True, True],
        }
    )
    assert build_oof_benefit_targets(frame).tolist() == [1, -1, 0]
    leaked = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    leaked.loc[len(leaked) - 1, "record_id"] = "r4"
    leaked.loc[len(leaked) - 1, "description_group_id"] = "g4"
    leaked.loc[len(leaked) - 1, "oof_fold"] = 2
    with pytest.raises(ValueError, match="participant"):
        build_oof_benefit_targets(leaked)


def test_gate_feature_construction_and_fallback() -> None:
    transactions, notes, _ = _fixture()
    frame = transactions.iloc[:3].merge(notes.iloc[:3], on=["record_id", "participant_id"])
    before = np.asarray([[0.7, 0.2, 0.1], [0.5, 0.3, 0.2], [0.4, 0.4, 0.2]])
    after = np.asarray([[0.2, 0.7, 0.1], [0.3, 0.5, 0.2], [0.4, 0.4, 0.2]])
    labels = np.asarray(["food", "travel", "shopping"])
    result = gate_features(frame, before, after, labels[np.argmax(before, axis=1)], labels[np.argmax(after, axis=1)])
    assert result.shape == (3, 6)
    assert set(result["note_missing"]) <= {0, 1}


def test_complete_offline_replay_and_independent_verifier(tmp_path: Path) -> None:
    transactions, notes, metadata = _fixture()
    output = tmp_path / "synthetic_stage_c_engineering_fixture"
    config = run_stage_c_offline_replay(
        transactions,
        notes,
        metadata,
        output,
        seeds=[42],
        empirical=False,
        c_grid=[0.1],
        class_weights=[None],
        gate_thresholds=[0.0, 0.5],
    )
    assert config["status"] == "ENGINEERING_FIXTURE_PASS"
    assert config["evaluation_mode"] == "OFFLINE PRE-COLLECTED-NOTE REPLAY"
    result = verify_stage_c_output(output)
    assert result["status"] == "PASS"
    assert result["empirical"] is False
    predictions = pd.read_csv(output / "seed_42" / "offline_replay_predictions.csv")
    assert len(predictions) > 0
    assert "note_text" not in predictions.columns
    assert set(predictions["gate"]) == {"G0", "G1", "G2", "G3"}
    assert set(predictions["selector"]) == {"no_query", "random", "entropy", "margin", "learned_benefit"}
    assert set(np.round(predictions["budget_fraction"], 2)) == set(BUDGETS)


def test_independent_verifier_rejects_tampering(tmp_path: Path) -> None:
    transactions, notes, metadata = _fixture()
    output = tmp_path / "fixture_to_tamper"
    run_stage_c_offline_replay(
        transactions,
        notes,
        metadata,
        output,
        seeds=[42],
        empirical=False,
        c_grid=[0.1],
        class_weights=[None],
        gate_thresholds=[0.0, 0.5],
        budgets=(0.20,),
    )
    path = output / "seed_42" / "offline_replay_predictions.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "final_prediction"] = "tampered"
    frame.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        verify_stage_c_output(output)


def test_no_empirical_report_is_generated_by_engineering_fixture(tmp_path: Path) -> None:
    transactions, notes, metadata = _fixture()
    output = tmp_path / "engineering_only"
    run_stage_c_offline_replay(
        transactions,
        notes,
        metadata,
        output,
        seeds=[42],
        empirical=False,
        c_grid=[0.1],
        class_weights=[None],
        gate_thresholds=[0.0, 0.5],
        budgets=(0.20,),
    )
    config = json.loads((output / "run_configuration.json").read_text(encoding="utf-8"))
    assert config["empirical"] is False
    assert config["status"] == "ENGINEERING_FIXTURE_PASS"
    assert not (ROOT / "reports" / "STAGE_C_EMPIRICAL_RESULTS.md").exists()


def test_blocked_status_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage_c_runner, "ROOT", tmp_path)
    stage_c_runner.write_blocked_status({"errors": ["missing genuine notes"], "ready": False})
    status = (tmp_path / "outputs" / "stage_c" / "STAGE_C_STATUS.md").read_text(encoding="utf-8")
    assert "BLOCKED" in status
    assert "missing genuine notes" in status
    assert not (tmp_path / "outputs" / "stage_c" / "empirical_v1").exists()

