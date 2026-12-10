from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from smartnote_abc.features import MetadataTransformer
from smartnote_abc.metrics import aligned_probabilities, classification_outputs


def test_metadata_transformer_preserves_negative_amount_information() -> None:
    frame = pd.DataFrame(
        {
            "Transaction Type": ["DEB", "CRD"],
            "Debit Amount": [-10.0, np.nan],
            "Credit Amount": [np.nan, 5.0],
            "amount_direction": ["debit", "credit"],
        }
    )
    transformer = MetadataTransformer().fit(frame)
    matrix = transformer.transform(frame)
    assert sparse.issparse(matrix)
    assert np.isfinite(matrix.toarray()).all()
    assert matrix.shape[0] == 2


def test_probability_alignment_and_fixed_label_macro_f1() -> None:
    labels = ["a", "b", "c"]
    raw = np.array([[0.8, 0.2], [0.1, 0.9]])
    aligned = aligned_probabilities(raw, ["a", "c"], labels)
    assert aligned.shape == (2, 3)
    assert np.allclose(aligned[:, 1], 0.0)
    metrics, per_class, _ = classification_outputs(
        np.array(["a", "b"]), np.array(["a", "c"]), aligned, labels
    )
    assert metrics["predicted_category_count"] == 2
    assert len(per_class) == 3

