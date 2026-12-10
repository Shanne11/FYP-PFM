from pathlib import Path

import numpy as np
import pandas as pd

import run_followup_diagnostics as diagnostics


ROOT = Path(__file__).resolve().parents[1]


def test_a0_recalculation_and_alignment():
    a0, groups = diagnostics.diagnose_a0()
    assert len(a0) == 5
    assert a0["a0_predicts_training_majority_only"].all()
    assert a0["prediction_true_label_alignment"].all()
    assert a0["arithmetic_matches_saved"].all()
    assert np.allclose(a0["direct_accuracy"], a0["prediction_accuracy"])
    assert set(a0["training_majority_label"]) == {"Savings"}
    assert not groups.empty


def test_a3_a5_pairing_uses_both_tracks_and_matched_seeds():
    detail, paired = diagnostics.compare_a3_a5()
    assert len(detail) == 20
    assert len(paired) == 10
    assert set(paired["comparison_track"]) == {"equal_tuning", "matched_budget"}
    assert set(paired["seed"]) == {42, 52, 62, 72, 82}
    assert (detail["actual_total_features"] > 0).all()


def test_weak_category_metrics_cover_fixed_label_universe():
    weak, confusion = diagnostics.weak_category_analysis()
    assert weak.shape[0] == 29 * 5
    assert weak.groupby("seed")["category"].nunique().eq(29).all()
    assert ((weak["recall"] >= 0) & (weak["recall"] <= 1)).all()
    assert ((weak["f1"] >= 0) & (weak["f1"] <= 1)).all()
    assert not confusion.empty


def test_preserved_baseline_outputs_are_present():
    required = [
        ROOT / "outputs" / "stage_a" / "SEED_RESULTS.csv",
        ROOT / "outputs" / "stage_a" / "AGGREGATE_RESULTS.csv",
        ROOT / "verification" / "FINAL_VERIFICATION_SUMMARY.json",
    ]
    assert all(path.is_file() for path in required)
