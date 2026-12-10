from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import RAW_COLUMNS, SOURCE_SHA256, TRANSACTION_SHEET
from .grouping import description_group_id, description_template, normalize_description
from .io_utils import sha256_file


def derive_amount_direction(frame: pd.DataFrame) -> pd.Series:
    debit_present = frame["Debit Amount"].notna()
    credit_present = frame["Credit Amount"].notna()
    return np.select(
        [debit_present & credit_present, debit_present, credit_present],
        ["both", "debit", "credit"],
        default="neither",
    )


def load_transactions(workbook: Path, verify_hash: bool = True) -> pd.DataFrame:
    actual_hash = sha256_file(workbook)
    if verify_hash and actual_hash.lower() != SOURCE_SHA256:
        raise ValueError(f"Workbook SHA-256 mismatch: {actual_hash}")
    frame = pd.read_excel(workbook, sheet_name=TRANSACTION_SHEET, engine="openpyxl")
    missing = [name for name in RAW_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    frame = frame.loc[:, RAW_COLUMNS].copy()
    frame["source_sheet"] = TRANSACTION_SHEET
    frame["source_excel_row"] = np.arange(2, len(frame) + 2, dtype=int)
    frame["record_id"] = [
        "rec_" + hashlib.sha256(f"{actual_hash}|{TRANSACTION_SHEET}|{row}".encode("utf-8")).hexdigest()[:20]
        for row in frame["source_excel_row"]
    ]
    frame["category_raw"] = frame["Category"]
    frame["category_normalized"] = frame["Category"].astype("string").str.strip()
    frame.loc[frame["Category"].isna(), "category_normalized"] = pd.NA
    frame["description_normalized"] = frame["Transaction Description"].map(normalize_description)
    frame["description_template"] = frame["Transaction Description"].map(description_template)
    frame["description_group_id"] = frame["description_template"].map(description_group_id)
    frame["amount_direction"] = derive_amount_direction(frame)
    if frame["record_id"].duplicated().any():
        raise AssertionError("record_id values are not unique")
    return frame


def labelled_records(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["category_normalized"].notna()].copy()

