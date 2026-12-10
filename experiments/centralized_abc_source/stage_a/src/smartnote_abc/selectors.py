from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


PRE_RESPONSE_FEATURES = (
    "base_confidence",
    "base_entropy",
    "base_top_two_margin",
    "metadata_missing_count",
)


def no_query_selector(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(False, index=frame.index)


def select_budget(
    frame: pd.DataFrame,
    score: np.ndarray | pd.Series,
    budget_fraction: float,
    higher_is_better: bool,
    seed: int,
) -> pd.Series:
    if not 0 <= budget_fraction <= 1:
        raise ValueError("budget_fraction must be between zero and one")
    budget = int(math.ceil(len(frame) * budget_fraction))
    ranking = pd.DataFrame(
        {
            "record_id": frame["record_id"].astype(str).to_numpy(),
            "score": np.asarray(score, dtype=float),
        },
        index=frame.index,
    )
    ranking["seed_tie"] = ranking["record_id"].map(
        lambda value: int.from_bytes(np.random.default_rng(seed + sum(map(ord, value))).bytes(8), "little")
    )
    ranking = ranking.sort_values(
        ["score", "seed_tie", "record_id"],
        ascending=[not higher_is_better, True, True],
        kind="mergesort",
    )
    selected = pd.Series(False, index=frame.index)
    selected.loc[ranking.head(budget).index] = True
    if int(selected.sum()) != budget:
        raise AssertionError("Selector did not use the matched maximum budget")
    return selected


def random_selector(frame: pd.DataFrame, budget_fraction: float, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    return select_budget(frame, rng.random(len(frame)), budget_fraction, True, seed)


def entropy_selector(frame: pd.DataFrame, budget_fraction: float, seed: int) -> pd.Series:
    return select_budget(frame, frame["base_entropy"], budget_fraction, True, seed)


def margin_selector(frame: pd.DataFrame, budget_fraction: float, seed: int) -> pd.Series:
    return select_budget(frame, frame["base_top_two_margin"], budget_fraction, False, seed)


def build_oof_benefit_targets(oof_predictions: pd.DataFrame) -> pd.Series:
    required = {
        "record_id",
        "participant_id",
        "description_group_id",
        "prediction_before",
        "prediction_after",
        "true_label",
        "oof_fold",
        "oof_is_leakage_safe",
    }
    missing = required - set(oof_predictions.columns)
    if missing:
        raise ValueError(f"Missing OOF benefit fields: {sorted(missing)}")
    if not oof_predictions["oof_is_leakage_safe"].eq(True).all():
        raise ValueError("Benefit targets require leakage-safe grouped OOF predictions")
    if oof_predictions.groupby("description_group_id")["oof_fold"].nunique().gt(1).any():
        raise ValueError("A description group appears in multiple OOF holdout folds")
    if oof_predictions.groupby("participant_id")["oof_fold"].nunique().gt(1).any():
        raise ValueError("A participant appears in multiple OOF holdout folds")
    before_correct = oof_predictions["prediction_before"].eq(oof_predictions["true_label"])
    after_correct = oof_predictions["prediction_after"].eq(oof_predictions["true_label"])
    return pd.Series(
        np.select([~before_correct & after_correct, before_correct & ~after_correct], [1, -1], default=0),
        index=oof_predictions.index,
        name="benefit_target",
    )


def fit_benefit_selector(training_oof: pd.DataFrame) -> LogisticRegression:
    forbidden = {"note_text", "prediction_after", "true_label", "benefit_target"}
    features = training_oof.loc[:, PRE_RESPONSE_FEATURES]
    if forbidden.intersection(features.columns):
        raise AssertionError("Post-response or label information leaked into selector features")
    target = build_oof_benefit_targets(training_oof)
    classifier = LogisticRegression(max_iter=500, random_state=42)
    classifier.fit(features, target)
    return classifier


def benefit_selector(
    frame: pd.DataFrame,
    classifier: LogisticRegression,
    budget_fraction: float,
    seed: int,
) -> pd.Series:
    probabilities = classifier.predict_proba(frame.loc[:, PRE_RESPONSE_FEATURES])
    classes = classifier.classes_.tolist()
    expected = np.zeros(len(frame), dtype=float)
    for label, probability in zip(classes, probabilities.T):
        expected += float(label) * probability
    return select_budget(frame, expected, budget_fraction, True, seed)

