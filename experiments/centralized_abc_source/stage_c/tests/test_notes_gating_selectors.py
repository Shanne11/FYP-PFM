from __future__ import annotations

import numpy as np
import pandas as pd

from smartnote_abc.gating import GATE_FEATURES, apply_gate, fit_learned_gate, tune_simple_gate
from smartnote_abc.notes import (
    DedicatedXModel,
    UnifiedOptionalNoteModel,
    build_note_training_variants,
    transition_labels,
    validate_genuine_note_schema,
)
from smartnote_abc.selectors import (
    PRE_RESPONSE_FEATURES,
    build_oof_benefit_targets,
    entropy_selector,
    margin_selector,
    no_query_selector,
    random_selector,
)


def _note_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": ["r1", "r2", "r3", "r4"],
            "participant_id": ["p1", "p1", "p2", "p2"],
            "note_text": ["office lunch", "", "train fare", "gift"],
            "note_status": ["answered", "skipped", "answered", "answered"],
            "question_type": ["purpose_clarification_v1"] * 4,
            "response_time": [5.0, np.nan, 4.0, 3.0],
            "collection_timestamp": ["2026-01-01T00:00:00Z"] * 4,
            "selected_for_query": [True] * 4,
            "consent_status": ["consented"] * 4,
            "reference_label": ["food", "cash", "travel", "shopping"],
            "reference_label_status": ["confirmed"] * 4,
            "reference_label_provenance": ["independent fixture"] * 4,
            "Transaction Type": ["DEB"] * 4,
            "Debit Amount": [10.0, 20.0, 30.0, 40.0],
            "Credit Amount": [np.nan] * 4,
            "amount_direction": ["debit"] * 4,
            "Transaction Description": ["merchant a", "cash point", "rail", "merchant b"],
        }
    )


def test_note_schema_and_weighted_variants() -> None:
    fixture = _note_fixture()
    assert validate_genuine_note_schema(fixture) == []
    variants = build_note_training_variants(fixture, note_dropout=0.5, seed=42)
    assert np.allclose(variants.groupby("record_id")["sample_weight"].sum(), 1.0)
    assert set(variants.groupby("record_id")["reference_label"].nunique()) == {1}


def test_frozen_same_model_fingerprint_and_transitions() -> None:
    fixture = pd.concat([_note_fixture()] * 4, ignore_index=True)
    fixture["record_id"] = [f"r{i}" for i in range(len(fixture))]
    variants = build_note_training_variants(fixture, note_dropout=0.5, seed=42)
    model = UnifiedOptionalNoteModel(seed=42).fit(variants)
    pair = model.predict_pair(fixture)
    assert pair.fingerprint_before == pair.fingerprint_after
    transitions = transition_labels(pair.before_labels, pair.after_labels, fixture["reference_label"].to_numpy())
    assert len(transitions) == len(fixture)
    dedicated = DedicatedXModel(seed=42).fit(fixture)
    assert dedicated.predict_proba(fixture).shape == (len(fixture), 4)
    assert len(dedicated.fingerprint()) == 64


def test_gate_acceptance_rejection_and_oof_boundary() -> None:
    frame = pd.DataFrame(
        {
            "note_missing": [0, 0, 1, 0],
            "lexical_redundancy": [0.1, 0.9, 0.0, 0.2],
            "new_purpose_information": [0.8, 0.1, 0.0, 0.7],
            "prediction_changed": [1, 1, 0, 1],
            "confidence_change": [0.2, -0.1, 0.0, 0.3],
            "entropy_change": [-0.1, 0.2, 0.0, -0.2],
            "prediction_before": ["a", "b", "a", "b"],
            "prediction_after": ["b", "a", "a", "a"],
            "true_label": ["b", "b", "a", "a"],
            "oof_is_leakage_safe": [True] * 4,
        }
    )
    decisions = apply_gate("G2", frame, threshold=0.5)
    assert decisions.tolist() == ["use_note_prediction", "retain_before_prediction", "retain_before_prediction", "use_note_prediction"]
    learned = fit_learned_gate(frame)
    assert learned.predict_proba(frame).shape == (4, 2)
    frame.loc[0, "oof_is_leakage_safe"] = False
    try:
        fit_learned_gate(frame)
    except ValueError as exc:
        assert "leakage-safe" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Leakage-unsafe learned gate was accepted")
    threshold = tune_simple_gate(frame, [0.1, 0.5, 0.9], ["a", "b"])
    assert threshold in {0.1, 0.5, 0.9}


def test_matched_selector_budgets_and_oof_benefit_targets() -> None:
    count = 20
    frame = pd.DataFrame(
        {
            "record_id": [f"r{i:02d}" for i in range(count)],
            "base_entropy": np.linspace(0, 1, count),
            "base_top_two_margin": np.linspace(1, 0, count),
            "base_confidence": np.linspace(0.9, 0.2, count),
            "metadata_missing_count": np.zeros(count),
        }
    )
    assert int(no_query_selector(frame).sum()) == 0
    for budget, expected in ((0.05, 1), (0.10, 2), (0.20, 4), (0.30, 6)):
        for selector in (random_selector, entropy_selector, margin_selector):
            selected = selector(frame, budget, 42)
            assert int(selected.sum()) == expected
    oof = frame.assign(
        participant_id=[f"p{i // 2}" for i in range(count)],
        description_group_id=[f"g{i // 2}" for i in range(count)],
        prediction_before=["a"] * count,
        prediction_after=["b"] * count,
        true_label=["b"] * 10 + ["a"] * 10,
        oof_fold=[i // 4 for i in range(count)],
        oof_is_leakage_safe=True,
    )
    # Keep every group inside one fold for a valid grouped-OOF fixture.
    oof["oof_fold"] = [i // 4 for i in range(count)]
    oof["description_group_id"] = [f"g{i // 2}" for i in range(count)]
    targets = build_oof_benefit_targets(oof)
    assert set(targets) == {-1, 1}

