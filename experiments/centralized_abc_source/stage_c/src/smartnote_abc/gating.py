from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


GATE_FEATURES = (
    "note_missing",
    "lexical_redundancy",
    "new_purpose_information",
    "prediction_changed",
    "confidence_change",
    "entropy_change",
)


def apply_gate(mode: str, frame: pd.DataFrame, threshold: float = 0.0, learned_gate: object = None) -> pd.Series:
    if mode == "G0":
        use_after = np.zeros(len(frame), dtype=bool)
    elif mode == "G1":
        use_after = frame["note_missing"].eq(0).to_numpy()
    elif mode == "G2":
        use_after = (
            frame["note_missing"].eq(0)
            & frame["new_purpose_information"].ge(threshold)
            & frame["confidence_change"].ge(0)
        ).to_numpy()
    elif mode == "G3":
        if learned_gate is None:
            raise ValueError("G3 requires a fitted learned gate")
        use_after = (
            frame["note_missing"].eq(0).to_numpy()
            & (learned_gate.predict_proba(frame.loc[:, GATE_FEATURES])[:, 1] >= threshold)
        )
    else:
        raise ValueError(f"Unknown gate mode: {mode}")
    return pd.Series(np.where(use_after, "use_note_prediction", "retain_before_prediction"), index=frame.index)


@dataclass
class LearnedGate:
    classifier: LogisticRegression
    threshold: float

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(frame.loc[:, GATE_FEATURES])


def fit_learned_gate(training_oof: pd.DataFrame, threshold: float = 0.5) -> LearnedGate:
    required = set(GATE_FEATURES) | {"prediction_before", "prediction_after", "true_label", "oof_is_leakage_safe"}
    missing = required - set(training_oof.columns)
    if missing:
        raise ValueError(f"Missing learned-gate fields: {sorted(missing)}")
    if not training_oof["oof_is_leakage_safe"].eq(True).all():
        raise ValueError("Learned gate requires leakage-safe out-of-fold training rows")
    before_correct = training_oof["prediction_before"].eq(training_oof["true_label"])
    after_correct = training_oof["prediction_after"].eq(training_oof["true_label"])
    target = ((~before_correct) & after_correct).astype(int)
    if target.nunique() < 2:
        raise ValueError("Learned gate needs both beneficial and non-beneficial OOF examples")
    classifier = LogisticRegression(max_iter=500, random_state=42).fit(training_oof.loc[:, GATE_FEATURES], target)
    return LearnedGate(classifier=classifier, threshold=threshold)


def tune_simple_gate(validation: pd.DataFrame, thresholds: list[float], labels: list[str]) -> float:
    """Choose G2 threshold from validation labels only, with deterministic ties."""
    attempts = []
    for threshold in thresholds:
        decision = apply_gate("G2", validation, threshold=threshold)
        final = np.where(
            decision.eq("use_note_prediction"),
            validation["prediction_after"],
            validation["prediction_before"],
        )
        attempts.append(
            {
                "threshold": float(threshold),
                "macro_f1": f1_score(validation["true_label"], final, labels=labels, average="macro", zero_division=0),
                "accuracy": accuracy_score(validation["true_label"], final),
            }
        )
    ranked = pd.DataFrame(attempts).sort_values(
        ["macro_f1", "accuracy", "threshold"], ascending=[False, False, False], kind="mergesort"
    )
    return float(ranked.iloc[0]["threshold"])


def tune_simple_gate_with_trace(
    validation: pd.DataFrame,
    thresholds: list[float],
    labels: list[str],
) -> tuple[float, pd.DataFrame]:
    """Return the validation-selected G2 threshold and every attempted result."""
    attempts = []
    for threshold in thresholds:
        decision = apply_gate("G2", validation, threshold=threshold)
        final = np.where(
            decision.eq("use_note_prediction"),
            validation["prediction_after"],
            validation["prediction_before"],
        )
        attempts.append(
            {
                "gate": "G2",
                "threshold": float(threshold),
                "macro_f1": float(
                    f1_score(validation["true_label"], final, labels=labels, average="macro", zero_division=0)
                ),
                "accuracy": float(accuracy_score(validation["true_label"], final)),
            }
        )
    trace = pd.DataFrame(attempts).sort_values(
        ["macro_f1", "accuracy", "threshold"], ascending=[False, False, False], kind="mergesort"
    )
    return float(trace.iloc[0]["threshold"]), trace.reset_index(drop=True)


def tune_learned_gate_threshold(
    gate: LearnedGate,
    validation: pd.DataFrame,
    thresholds: list[float],
    labels: list[str],
) -> float:
    probabilities = gate.predict_proba(validation)[:, 1]
    attempts = []
    for threshold in thresholds:
        final = np.where(
            probabilities >= threshold,
            validation["prediction_after"],
            validation["prediction_before"],
        )
        attempts.append(
            {
                "threshold": float(threshold),
                "macro_f1": f1_score(validation["true_label"], final, labels=labels, average="macro", zero_division=0),
                "accuracy": accuracy_score(validation["true_label"], final),
            }
        )
    ranked = pd.DataFrame(attempts).sort_values(
        ["macro_f1", "accuracy", "threshold"], ascending=[False, False, False], kind="mergesort"
    )
    return float(ranked.iloc[0]["threshold"])


def tune_learned_gate_threshold_with_trace(
    gate: LearnedGate,
    validation: pd.DataFrame,
    thresholds: list[float],
    labels: list[str],
) -> tuple[float, pd.DataFrame]:
    probabilities = gate.predict_proba(validation)[:, 1]
    attempts = []
    available = validation["note_missing"].eq(0).to_numpy()
    for threshold in thresholds:
        use_after = available & (probabilities >= threshold)
        final = np.where(use_after, validation["prediction_after"], validation["prediction_before"])
        attempts.append(
            {
                "gate": "G3",
                "threshold": float(threshold),
                "macro_f1": float(
                    f1_score(validation["true_label"], final, labels=labels, average="macro", zero_division=0)
                ),
                "accuracy": float(accuracy_score(validation["true_label"], final)),
            }
        )
    trace = pd.DataFrame(attempts).sort_values(
        ["macro_f1", "accuracy", "threshold"], ascending=[False, False, False], kind="mergesort"
    )
    return float(trace.iloc[0]["threshold"]), trace.reset_index(drop=True)

