from __future__ import annotations

import numpy as np
import pandas as pd
import unicodedata
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def coerce_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return unicodedata.normalize("NFKD", str(value)).lower()


class MetadataTransformer(BaseEstimator, TransformerMixin):
    """Training-fitted sparse metadata representation for the Stage A whitelist."""

    def __init__(self) -> None:
        self.type_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
        self.direction_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
        self.scaler = StandardScaler(with_mean=False)

    def fit(self, X: pd.DataFrame, y: object = None) -> "MetadataTransformer":
        self.type_encoder.fit(X[["Transaction Type"]].fillna("<missing_type>"))
        self.direction_encoder.fit(X[["amount_direction"]].fillna("neither"))
        numeric = self._numeric_block(X)
        self.scaler.fit(numeric)
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        type_block = self.type_encoder.transform(X[["Transaction Type"]].fillna("<missing_type>"))
        direction_block = self.direction_encoder.transform(X[["amount_direction"]].fillna("neither"))
        numeric = sparse.csr_matrix(self.scaler.transform(self._numeric_block(X)))
        return sparse.hstack([type_block, direction_block, numeric], format="csr")

    @staticmethod
    def _numeric_block(X: pd.DataFrame) -> np.ndarray:
        debit = pd.to_numeric(X["Debit Amount"], errors="coerce")
        credit = pd.to_numeric(X["Credit Amount"], errors="coerce")
        return np.column_stack(
            [
                np.sign(debit.fillna(0.0)) * np.log1p(np.abs(debit.fillna(0.0))),
                np.sign(credit.fillna(0.0)) * np.log1p(np.abs(credit.fillna(0.0))),
                debit.isna().astype(float),
                credit.isna().astype(float),
            ]
        )

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.concatenate(
            [
                self.type_encoder.get_feature_names_out(["Transaction Type"]),
                self.direction_encoder.get_feature_names_out(["amount_direction"]),
                np.array(["debit_signed_log1p", "credit_signed_log1p", "debit_missing", "credit_missing"]),
            ]
        )


def make_feature_transformer(
    model_id: str,
    track: str,
    budgets: dict[str, dict[str, dict[str, int]]],
) -> ColumnTransformer | MetadataTransformer:
    if model_id == "A1":
        return MetadataTransformer()

    config = budgets[track][model_id]
    word = TfidfVectorizer(
        lowercase=False,
        strip_accents=None,
        preprocessor=coerce_text,
        ngram_range=(1, 2),
        max_features=config["word_max_features"],
        min_df=1,
        sublinear_tf=True,
        dtype=np.float64,
    )
    transformers: list[tuple[str, object, object]] = []
    if model_id in {"A3", "A5"}:
        transformers.append(("metadata", MetadataTransformer(), [
            "Transaction Type", "Debit Amount", "Credit Amount", "amount_direction"
        ]))
    transformers.append(("word", word, "Transaction Description"))
    if model_id in {"A4", "A5"}:
        char = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=False,
            strip_accents=None,
            preprocessor=coerce_text,
            ngram_range=(3, 5),
            max_features=config["char_max_features"],
            min_df=1,
            sublinear_tf=True,
            dtype=np.float64,
        )
        transformers.append(("char", char, "Transaction Description"))
    return ColumnTransformer(
        transformers,
        sparse_threshold=1.0,
        transformer_weights={name: 1.0 for name, _, _ in transformers},
        verbose_feature_names_out=True,
    )


def ensure_sparse(matrix: object) -> sparse.csr_matrix:
    if not sparse.issparse(matrix):
        raise AssertionError("Text-bearing Stage A feature matrix was unexpectedly dense")
    return matrix.tocsr()

