from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from .features import MetadataTransformer, coerce_text
from .grouping import description_group_id, description_template


NOTE_STATUSES = {"answered", "skipped", "unknown", "unconfirmed", "no_response"}
REFERENCE_LABEL_STATUSES = {"confirmed", "adjudicated", "disputed", "mixed_purpose", "excluded"}
PRIMARY_REFERENCE_STATUSES = {"confirmed", "adjudicated"}
QUESTION_TYPE = "purpose_clarification_v1"
NEUTRAL_QUESTION = (
    "What was this transaction mainly used for? Please describe the goods, service, "
    "or purpose briefly. You may skip if you do not remember."
)
REQUIRED_NOTE_COLUMNS = {
    "record_id", "participant_id", "note_text", "note_status", "question_type",
    "response_time", "collection_timestamp", "selected_for_query", "consent_status",
    "reference_label", "reference_label_status", "reference_label_provenance",
}
REQUIRED_TRANSACTION_COLUMNS = {
    "record_id", "participant_id", "Transaction Type", "Transaction Description",
    "Debit Amount", "Credit Amount",
}
REQUIRED_COLLECTION_METADATA = {
    "collection_version", "study_approval_status", "approval_reference",
    "consent_process_version", "data_use_authorized", "genuine_owner_clarifications",
    "reference_label_process", "reference_label_blinded_to_model", "response_time_unit",
    "taxonomy_version", "label_universe", "collection_question",
}


def _semantic_fingerprint(parts: list[Any]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, dict):
            payload = sorted((str(key), int(value)) for key, value in part.items())
            digest.update(repr(payload).encode("utf-8"))
        elif isinstance(part, (list, tuple)):
            digest.update(repr([np.asarray(item).astype(str).tolist() for item in part]).encode("utf-8"))
        else:
            array = np.ascontiguousarray(np.asarray(part))
            if array.dtype.kind in {"O", "U", "S"}:
                digest.update(repr(array.astype(str).tolist()).encode("utf-8"))
            else:
                digest.update(str(array.dtype).encode("ascii"))
                digest.update(repr(array.shape).encode("ascii"))
                digest.update(array.tobytes())
    return digest.hexdigest()


def _model_fingerprint(metadata: MetadataTransformer, vectorizers: list[TfidfVectorizer], classifier: LogisticRegression) -> str:
    parts: list[Any] = [
        metadata.type_encoder.categories_, metadata.direction_encoder.categories_,
        metadata.scaler.mean_, metadata.scaler.scale_, metadata.scaler.var_,
    ]
    for vectorizer in vectorizers:
        parts.extend([vectorizer.vocabulary_, vectorizer.idf_])
    parts.extend([classifier.classes_, classifier.coef_, classifier.intercept_, classifier.n_iter_])
    return _semantic_fingerprint(parts)


def _nonempty(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("")


def validate_collection_metadata(metadata: dict[str, Any], *, empirical: bool = True) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_COLLECTION_METADATA - set(metadata))
    if missing:
        return [f"Missing collection metadata fields: {missing}"]
    if metadata.get("collection_question") != NEUTRAL_QUESTION:
        errors.append("The collection question does not match the approved neutral question")
    labels = metadata.get("label_universe")
    if not isinstance(labels, list) or len(labels) < 2 or len(labels) != len(set(map(str, labels))):
        errors.append("label_universe must contain at least two unique predeclared labels")
    if not str(metadata.get("response_time_unit", "")).strip():
        errors.append("response_time_unit is not documented")
    if empirical:
        if metadata.get("study_approval_status") != "approved":
            errors.append("Human-subject/data-collection approval is not recorded as approved")
        if not str(metadata.get("approval_reference", "")).strip():
            errors.append("Approval reference is missing")
        if metadata.get("data_use_authorized") is not True:
            errors.append("Research data use is not explicitly authorised")
        if metadata.get("genuine_owner_clarifications") is not True:
            errors.append("Records are not attested as genuine transaction-owner clarifications")
        if metadata.get("reference_label_blinded_to_model") is not True:
            errors.append("Reference-label assessment is not documented as blind to model output")
        if not str(metadata.get("reference_label_process", "")).strip():
            errors.append("Independent reference-label process is missing")
    return errors


def validate_genuine_note_schema(frame: pd.DataFrame, require_empirical_labels: bool = True) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_NOTE_COLUMNS - set(frame.columns))
    if missing:
        return [f"Missing required columns: {missing}"]
    if frame.empty:
        return ["The note collection extract is empty"]
    for column in ("record_id", "participant_id", "question_type", "consent_status"):
        count = int((~_nonempty(frame[column])).sum())
        if count:
            errors.append(f"Empty {column} values: {count}")
    invalid_status = sorted(set(frame["note_status"].dropna().astype(str)) - NOTE_STATUSES)
    if invalid_status:
        errors.append(f"Invalid note_status values: {invalid_status}")
    invalid_reference_status = sorted(set(frame["reference_label_status"].dropna().astype(str)) - REFERENCE_LABEL_STATUSES)
    if invalid_reference_status:
        errors.append(f"Invalid reference_label_status values: {invalid_reference_status}")
    if frame["question_type"].astype(str).ne(QUESTION_TYPE).any():
        errors.append("Every question_type must be purpose_clarification_v1")
    answered = frame["note_status"].eq("answered")
    empty_answer = answered & ~_nonempty(frame["note_text"])
    if empty_answer.any():
        errors.append(f"Answered records with empty note_text: {int(empty_answer.sum())}")
    nonanswer_with_text = (~answered) & _nonempty(frame["note_text"])
    if nonanswer_with_text.any():
        errors.append(f"Non-answered records carrying note text: {int(nonanswer_with_text.sum())}")
    if frame["record_id"].duplicated().any():
        errors.append("record_id must be unique within one note collection extract")
    response_time = pd.to_numeric(frame["response_time"], errors="coerce")
    invalid_time = frame["response_time"].notna() & response_time.isna()
    if invalid_time.any() or (response_time.dropna() < 0).any():
        errors.append("response_time must be non-negative numeric data when present")
    if (answered & response_time.isna()).any():
        errors.append(f"Answered records without measured response_time: {int((answered & response_time.isna()).sum())}")
    timestamps = pd.to_datetime(frame["collection_timestamp"], errors="coerce", utc=True)
    if timestamps.isna().any():
        errors.append(f"Missing or invalid collection_timestamp values: {int(timestamps.isna().sum())}")
    normalized_query = frame["selected_for_query"].astype(str).str.strip().str.lower()
    if (~normalized_query.isin({"true", "false", "1", "0"})).any():
        errors.append("selected_for_query must be Boolean")
    if require_empirical_labels:
        if set(frame["consent_status"].astype(str)) != {"consented"}:
            errors.append("Every empirical record must have consent_status='consented'")
        primary = frame["reference_label_status"].isin(PRIMARY_REFERENCE_STATUSES)
        if not primary.any():
            errors.append("No confirmed or adjudicated reference labels are available")
        if (primary & ~_nonempty(frame["reference_label"])).any():
            errors.append("Confirmed/adjudicated reference labels are missing")
        if (primary & ~_nonempty(frame["reference_label_provenance"])).any():
            errors.append("Independent reference-label provenance is missing")
    return errors


def merge_stage_b_inputs(transactions: pd.DataFrame, notes: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_TRANSACTION_COLUMNS - set(transactions.columns))
    if missing:
        raise ValueError(f"Missing transaction columns: {missing}")
    forbidden = {"Category", "category_normalized", "reference_label"}.intersection(transactions.columns)
    if forbidden:
        raise ValueError(f"Target-bearing columns are forbidden in transaction predictors: {sorted(forbidden)}")
    if transactions["record_id"].duplicated().any():
        raise ValueError("Transaction record_id values must be unique")
    note_ids = set(notes["record_id"].astype(str))
    transaction_ids = set(transactions["record_id"].astype(str))
    if note_ids != transaction_ids:
        raise ValueError(
            f"Transaction/note record sets differ: notes_only={len(note_ids-transaction_ids)}, "
            f"transactions_only={len(transaction_ids-note_ids)}"
        )
    merged = transactions.merge(notes, on="record_id", how="inner", suffixes=("_transaction", "_note"), validate="one_to_one")
    left_participant = merged["participant_id_transaction"].astype(str)
    right_participant = merged["participant_id_note"].astype(str)
    if not left_participant.equals(right_participant):
        raise ValueError("Participant identifiers do not match between transaction and note records")
    merged["participant_id"] = right_participant
    merged = merged.drop(columns=["participant_id_transaction", "participant_id_note"])
    debit = pd.to_numeric(merged["Debit Amount"], errors="coerce")
    credit = pd.to_numeric(merged["Credit Amount"], errors="coerce")
    merged["amount_direction"] = np.select(
        [debit.notna() & credit.notna(), debit.notna(), credit.notna()],
        ["both", "debit", "credit"], default="neither",
    )
    if "description_group_id" not in merged.columns:
        merged["description_group_id"] = merged["Transaction Description"].map(
            lambda value: description_group_id(description_template(value))
        )
    return merged


def _connected_component_groups(frame: pd.DataFrame) -> pd.Series:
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

    for participant, group in zip(frame["participant_id"].astype(str), frame["description_group_id"].astype(str)):
        union("p:" + participant, "g:" + group)
    return frame["participant_id"].astype(str).map(lambda value: find("p:" + value))


def make_participant_group_split(frame: pd.DataFrame, seed: int) -> pd.Series:
    components = _connected_component_groups(frame)
    if components.nunique() < 3:
        raise ValueError("At least three independent participant/description components are required")
    outer = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train_index, temporary_index = next(outer.split(frame, groups=components))
    temporary = frame.iloc[temporary_index]
    temporary_groups = components.iloc[temporary_index]
    if temporary_groups.nunique() < 2:
        raise ValueError("Insufficient independent components for validation and test partitions")
    inner = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=seed + 1000)
    validation_relative, test_relative = next(inner.split(temporary, groups=temporary_groups))
    partition = pd.Series(index=frame.index, dtype="string")
    partition.iloc[train_index] = "train"
    partition.iloc[temporary_index[validation_relative]] = "validation"
    partition.iloc[temporary_index[test_relative]] = "test"
    for key in ("participant_id", "description_group_id"):
        if frame.assign(partition=partition).groupby(key)["partition"].nunique().max() != 1:
            raise AssertionError(f"{key} leaked across Stage B partitions")
    return partition


def build_note_training_variants(transactions: pd.DataFrame, note_dropout: float = 0.5, seed: int = 42) -> pd.DataFrame:
    if not 0 <= note_dropout <= 1:
        raise ValueError("note_dropout must be between zero and one")
    required = {"record_id", "note_text", "note_status"}
    missing = required - set(transactions.columns)
    if missing:
        raise ValueError(f"Missing columns for note variants: {sorted(missing)}")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for record in transactions.to_dict(orient="records"):
        note = coerce_text(record.get("note_text", "")).strip()
        answered = record.get("note_status") == "answered" and bool(note)
        if answered:
            present = dict(record)
            present["note_text"], present["note_missing"], present["sample_weight"] = note, 0, 1.0 - note_dropout
            absent = dict(record)
            absent["note_text"], absent["note_missing"], absent["sample_weight"] = "", 1, note_dropout
            rows.extend([present, absent] if rng.random() < 0.5 else [absent, present])
        else:
            absent = dict(record)
            absent["note_text"], absent["note_missing"], absent["sample_weight"] = "", 1, 1.0
            rows.append(absent)
    variants = pd.DataFrame(rows)
    if not np.allclose(variants.groupby("record_id")["sample_weight"].sum().to_numpy(), 1.0):
        raise AssertionError("Note variants unintentionally changed transaction weights")
    return variants


@dataclass
class FrozenPredictionPair:
    before_labels: np.ndarray
    after_labels: np.ndarray
    before_probabilities: np.ndarray
    after_probabilities: np.ndarray
    fingerprint_before: str
    fingerprint_after: str


class UnifiedOptionalNoteModel:
    def __init__(self, c_value: float = 1.0, class_weight: str | None = None, seed: int = 42) -> None:
        self.c_value, self.class_weight, self.seed = c_value, class_weight, seed
        self.metadata = MetadataTransformer()
        self.description_vectorizer = TfidfVectorizer(preprocessor=coerce_text, lowercase=False, ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
        self.note_vectorizer = TfidfVectorizer(preprocessor=coerce_text, lowercase=False, ngram_range=(1, 2), max_features=2000, sublinear_tf=True)
        self.classifier = LogisticRegression(C=c_value, class_weight=class_weight, solver="lbfgs", max_iter=500, random_state=seed)

    def _fit_features(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        return sparse.hstack([
            self.metadata.fit_transform(frame),
            self.description_vectorizer.fit_transform(frame["Transaction Description"]),
            self.note_vectorizer.fit_transform(frame["note_text"]),
            sparse.csr_matrix(frame[["note_missing"]].astype(float).to_numpy()),
        ], format="csr")

    def _transform_features(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        return sparse.hstack([
            self.metadata.transform(frame),
            self.description_vectorizer.transform(frame["Transaction Description"]),
            self.note_vectorizer.transform(frame["note_text"]),
            sparse.csr_matrix(frame[["note_missing"]].astype(float).to_numpy()),
        ], format="csr")

    def fit(self, variants: pd.DataFrame, target_column: str = "reference_label") -> "UnifiedOptionalNoteModel":
        self.classifier.fit(self._fit_features(variants), variants[target_column].astype(str), sample_weight=variants["sample_weight"].astype(float))
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.classifier.classes_

    def fingerprint(self) -> str:
        if not hasattr(self.classifier, "classes_"):
            raise RuntimeError("Model is not fitted")
        return _model_fingerprint(self.metadata, [self.description_vectorizer, self.note_vectorizer], self.classifier)

    def predict_pair(self, frame: pd.DataFrame) -> FrozenPredictionPair:
        before = frame.copy()
        before["note_text"], before["note_missing"] = "", 1
        after = frame.copy()
        after["note_text"] = after["note_text"].fillna("").astype(str)
        after.loc[~after["note_status"].eq("answered"), "note_text"] = ""
        after["note_missing"] = after["note_text"].str.strip().eq("").astype(int)
        fingerprint_before = self.fingerprint()
        before_probabilities = self.classifier.predict_proba(self._transform_features(before))
        before_labels = self.classes_[np.argmax(before_probabilities, axis=1)]
        fingerprint_after = self.fingerprint()
        after_probabilities = self.classifier.predict_proba(self._transform_features(after))
        after_labels = self.classes_[np.argmax(after_probabilities, axis=1)]
        if fingerprint_before != fingerprint_after:
            raise AssertionError("Model or preprocessing changed between before/after inference")
        nonanswer = ~after["note_status"].eq("answered").to_numpy()
        if not np.array_equal(before_labels[nonanswer], after_labels[nonanswer]) or not np.allclose(before_probabilities[nonanswer], after_probabilities[nonanswer]):
            raise AssertionError("Skipped/no-response cases did not retain the original prediction")
        return FrozenPredictionPair(before_labels, after_labels, before_probabilities, after_probabilities, fingerprint_before, fingerprint_after)


class DedicatedXModel:
    def __init__(self, c_value: float = 1.0, class_weight: str | None = None, seed: int = 42) -> None:
        self.c_value, self.class_weight, self.seed = c_value, class_weight, seed
        self.metadata = MetadataTransformer()
        self.description_vectorizer = TfidfVectorizer(preprocessor=coerce_text, lowercase=False, ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
        self.classifier = LogisticRegression(C=c_value, class_weight=class_weight, solver="lbfgs", max_iter=500, random_state=seed)

    def fit(self, frame: pd.DataFrame, target_column: str = "reference_label") -> "DedicatedXModel":
        matrix = sparse.hstack([self.metadata.fit_transform(frame), self.description_vectorizer.fit_transform(frame["Transaction Description"])], format="csr")
        self.classifier.fit(matrix, frame[target_column].astype(str))
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.classifier.classes_

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = sparse.hstack([self.metadata.transform(frame), self.description_vectorizer.transform(frame["Transaction Description"])], format="csr")
        return self.classifier.predict_proba(matrix)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        probabilities = self.predict_proba(frame)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def fingerprint(self) -> str:
        if not hasattr(self.classifier, "classes_"):
            raise RuntimeError("Model is not fitted")
        return _model_fingerprint(self.metadata, [self.description_vectorizer], self.classifier)


def transition_labels(before: np.ndarray, after: np.ndarray, truth: np.ndarray) -> np.ndarray:
    before_correct = np.asarray(before) == np.asarray(truth)
    after_correct = np.asarray(after) == np.asarray(truth)
    return np.select(
        [before_correct & after_correct, before_correct & ~after_correct, ~before_correct & after_correct],
        ["Correct->Correct", "Correct->Wrong", "Wrong->Correct"],
        default="Wrong->Wrong",
    )
