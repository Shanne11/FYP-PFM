from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def aligned_probabilities(
    probabilities: np.ndarray,
    observed_classes: list[str] | np.ndarray,
    label_universe: list[str],
) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], len(label_universe)), dtype=float)
    index = {label: position for position, label in enumerate(label_universe)}
    for source_position, label in enumerate(observed_classes):
        aligned[:, index[str(label)]] = probabilities[:, source_position]
    row_sums = aligned.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-8):
        raise AssertionError("Aligned probabilities do not sum to one")
    return aligned


def explicit_label_log_loss(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    label_universe: list[str],
) -> float:
    """Multiclass log loss for probabilities already ordered by label_universe.

    ``sklearn.metrics.log_loss`` internally encodes string labels in sorted order,
    so passing a non-alphabetical ``labels`` list does not establish probability
    column order. This implementation maps every true label to its explicit saved
    probability column before selecting the true-class probability.
    """
    true = np.asarray(y_true, dtype=str)
    probability_array = np.asarray(probabilities, dtype=float)
    if probability_array.ndim != 2:
        raise ValueError("probabilities must be a two-dimensional array")
    if probability_array.shape != (len(true), len(label_universe)):
        raise ValueError("probability shape does not match records and label_universe")
    if len(label_universe) != len(set(map(str, label_universe))):
        raise ValueError("label_universe contains duplicate labels")
    if not np.isfinite(probability_array).all() or (probability_array < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    if not np.allclose(probability_array.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("probability rows must sum to one")
    label_index = {str(label): index for index, label in enumerate(label_universe)}
    unknown = sorted(set(true) - set(label_index))
    if unknown:
        raise ValueError(f"True labels outside label_universe: {unknown}")
    column_indices = np.fromiter((label_index[label] for label in true), dtype=int, count=len(true))
    true_probabilities = probability_array[np.arange(len(true)), column_indices]
    epsilon = np.finfo(probability_array.dtype).eps
    return float(-np.log(np.clip(true_probabilities, epsilon, 1.0 - epsilon)).mean())


def classification_outputs(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    label_universe: list[str],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    true = np.asarray(y_true, dtype=str)
    pred = np.asarray(y_pred, dtype=str)
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=label_universe, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "label": label_universe,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
            "predicted_count": [(pred == label).sum() for label in label_universe],
        }
    )
    confusion = pd.DataFrame(
        confusion_matrix(true, pred, labels=label_universe),
        index=pd.Index(label_universe, name="true_label"),
        columns=pd.Index(label_universe, name="predicted_label"),
    ).reset_index()
    metrics = {
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, labels=label_universe, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true, pred, labels=label_universe, average="weighted", zero_division=0)),
        "log_loss": explicit_label_log_loss(true, probabilities, label_universe),
        "predicted_category_count": int(len(set(pred))),
        "evaluated_records": int(len(true)),
    }
    return metrics, per_class, confusion


def probability_column(label_index: int) -> str:
    return f"probability_{label_index:02d}"

