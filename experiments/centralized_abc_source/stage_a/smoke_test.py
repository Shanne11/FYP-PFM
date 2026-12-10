from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from smartnote_abc.constants import FORBIDDEN_INITIAL_PREDICTORS, RAW_WORKBOOK
from smartnote_abc.data import labelled_records, load_transactions
from smartnote_abc.features import ensure_sparse, make_feature_transformer
from smartnote_abc.grouping import assert_group_disjoint
from smartnote_abc.metrics import aligned_probabilities, probability_column


def main() -> None:
    output = ROOT / "outputs" / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    frame = labelled_records(load_transactions(RAW_WORKBOOK))
    manifest = pd.read_csv(ROOT / "outputs" / "splits" / "split_seed_42.csv")
    assert_group_disjoint(manifest)
    train_ids = manifest.loc[manifest["partition"] == "train", "record_id"]
    validation_ids = manifest.loc[manifest["partition"] == "validation", "record_id"]
    train = frame.set_index("record_id").loc[train_ids].reset_index().head(800)
    validation = frame.set_index("record_id").loc[validation_ids].reset_index().head(200)
    labels = sorted(frame["category_normalized"].astype(str).unique())
    config = json.loads((ROOT / "configs" / "stage_a.json").read_text(encoding="utf-8"))

    preprocessor = make_feature_transformer("A5", "matched_budget", config["feature_budgets"])
    x_train = ensure_sparse(preprocessor.fit_transform(train, train["category_normalized"].astype(str)))
    x_validation = ensure_sparse(preprocessor.transform(validation))
    classifier = LogisticRegression(C=0.1, solver="lbfgs", max_iter=100, random_state=42)
    classifier.fit(x_train, train["category_normalized"].astype(str))
    raw_probability = classifier.predict_proba(x_validation)
    probability = aligned_probabilities(raw_probability, classifier.classes_, labels)
    prediction = classifier.predict(x_validation)
    if len(prediction) != len(validation):
        raise AssertionError("Prediction/record alignment failed")
    if probability.shape != (len(validation), len(labels)):
        raise AssertionError("Probability alignment failed")
    if not np.allclose(probability.sum(axis=1), 1.0):
        raise AssertionError("Probability rows do not sum to one")

    feature_names = preprocessor.get_feature_names_out().tolist()
    for forbidden in FORBIDDEN_INITIAL_PREDICTORS:
        if any(forbidden.lower() in name.lower() for name in feature_names):
            raise AssertionError(f"Forbidden feature leaked into model matrix: {forbidden}")

    predictions = validation.loc[:, ["record_id", "description_group_id", "category_normalized"]].rename(
        columns={"category_normalized": "true_label"}
    )
    predictions["predicted_label"] = prediction
    for index in range(len(labels)):
        predictions[probability_column(index)] = probability[:, index]
    predictions.to_csv(output / "smoke_predictions.csv", index=False)
    artifact_path = output / "smoke_model.joblib"
    joblib.dump({"preprocessor": preprocessor, "classifier": classifier, "labels": labels}, artifact_path)
    reloaded = joblib.load(artifact_path)
    reloaded_probability = aligned_probabilities(
        reloaded["classifier"].predict_proba(reloaded["preprocessor"].transform(validation)),
        reloaded["classifier"].classes_,
        labels,
    )
    if not np.allclose(probability, reloaded_probability):
        raise AssertionError("Persisted model produces different probabilities")
    result = {
        "status": "PASS",
        "checks": [
            "source workbook hash",
            "feature whitelist and forbidden-feature exclusion",
            "description-group integrity",
            "sparse text processing",
            "prediction alignment",
            "probability-column order",
            "model and result persistence",
        ],
        "records_used_for_engineering_check": {"train": len(train), "validation": len(validation)},
        "performance_evidence": False,
    }
    (output / "SMOKE_STATUS.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Stage A smoke test: PASS (engineering only, not performance evidence)")


if __name__ == "__main__":
    main()

