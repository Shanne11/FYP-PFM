from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

from .constants import CATEGORY_SHEET, RAW_COLUMNS, SOURCE_SHA256, TRANSACTION_SHEET
from .data import labelled_records, load_transactions
from .io_utils import sha256_file, write_json


_DATE_PATTERN = re.compile(r"^\s*(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\s*$")


def _date_audit(series: pd.Series) -> tuple[dict[str, Any], pd.DataFrame]:
    type_counts = Counter(type(value).__name__ for value in series)
    ambiguous = []
    day_first_only = []
    month_first_only = []
    unclassified = []
    for value in series:
        if pd.isna(value):
            continue
        match = _DATE_PATTERN.match(str(value))
        if not match:
            unclassified.append(str(value))
            continue
        first, second, _ = (int(part) for part in match.groups())
        if first <= 12 and second <= 12 and first != second:
            ambiguous.append(str(value))
        elif first > 12 and second <= 12:
            day_first_only.append(str(value))
        elif second > 12 and first <= 12:
            month_first_only.append(str(value))
        elif first > 12 and second > 12:
            unclassified.append(str(value))
    examples = pd.DataFrame(
        [
            {"classification": "ambiguous_day_month", "raw_value": value}
            for value in sorted(set(ambiguous))[:100]
        ]
        + [
            {"classification": "day_first_only", "raw_value": value}
            for value in sorted(set(day_first_only))[:100]
        ]
        + [
            {"classification": "month_first_only", "raw_value": value}
            for value in sorted(set(month_first_only))[:100]
        ]
        + [
            {"classification": "unclassified", "raw_value": value}
            for value in sorted(set(unclassified))[:100]
        ]
    )
    return (
        {
            "python_value_types": dict(type_counts),
            "ambiguous_day_month_count": len(ambiguous),
            "day_first_only_count": len(day_first_only),
            "month_first_only_count": len(month_first_only),
            "unclassified_count": len(unclassified),
            "interpretation": "Raw values are preserved. No chronological experiment or automatic day/month conversion is performed.",
        },
        examples,
    )


def run_audit(workbook_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    actual_hash = sha256_file(workbook_path)
    if actual_hash.lower() != SOURCE_SHA256:
        raise ValueError(f"Unexpected source workbook hash: {actual_hash}")

    excel = pd.ExcelFile(workbook_path, engine="openpyxl")
    sheet_summaries = []
    for sheet in excel.sheet_names:
        data = pd.read_excel(workbook_path, sheet_name=sheet, engine="openpyxl")
        sheet_summaries.append(
            {
                "sheet": sheet,
                "rows": int(len(data)),
                "columns": int(len(data.columns)),
                "column_names": [str(column) for column in data.columns],
            }
        )

    frame = load_transactions(workbook_path)
    labelled = labelled_records(frame)
    missingness = (
        frame.loc[:, RAW_COLUMNS]
        .isna()
        .sum()
        .rename("missing_count")
        .to_frame()
        .assign(missing_fraction=lambda value: value["missing_count"] / len(frame))
        .reset_index(names="column")
    )
    raw_category = frame["category_raw"].value_counts(dropna=False).rename_axis("category_raw").reset_index(name="count")
    normalized_category = (
        frame["category_normalized"].value_counts(dropna=False).rename_axis("category_normalized").reset_index(name="count")
    )

    duplicate_all = frame.duplicated(subset=list(RAW_COLUMNS), keep=False)
    content_columns = [column for column in RAW_COLUMNS if column != "Transaction Number"]
    duplicate_content = frame.duplicated(subset=content_columns, keep=False)
    group_summary = (
        frame.groupby(["description_group_id", "description_template"], dropna=False)
        .agg(
            record_count=("record_id", "size"),
            raw_description_variants=("description_normalized", "nunique"),
            labelled_category_variants=("category_normalized", "nunique"),
        )
        .reset_index()
        .sort_values(["record_count", "raw_description_variants"], ascending=[False, False])
    )
    repeated_descriptions = (
        frame.groupby("description_normalized")
        .agg(record_count=("record_id", "size"), category_variants=("category_normalized", "nunique"))
        .reset_index()
        .query("record_count > 1")
        .sort_values("record_count", ascending=False)
    )
    date_summary, date_examples = _date_audit(frame["Transaction Date"])

    debit = pd.to_numeric(frame["Debit Amount"], errors="coerce")
    credit = pd.to_numeric(frame["Credit Amount"], errors="coerce")
    amount_summary = {
        "negative_debit_count": int((debit < 0).sum()),
        "negative_credit_count": int((credit < 0).sum()),
        "zero_debit_count": int((debit == 0).sum()),
        "zero_credit_count": int((credit == 0).sum()),
        "missing_debit_count": int(debit.isna().sum()),
        "missing_credit_count": int(credit.isna().sum()),
        "both_amounts_present_count": int((debit.notna() & credit.notna()).sum()),
        "neither_amount_present_count": int((debit.isna() & credit.isna()).sum()),
        "direction_counts": {str(k): int(v) for k, v in frame["amount_direction"].value_counts().items()},
    }

    openpyxl_book = openpyxl.load_workbook(workbook_path, read_only=True, data_only=False)
    sheet = openpyxl_book[TRANSACTION_SHEET]
    date_column = list(RAW_COLUMNS).index("Transaction Date") + 1
    raw_excel_date_types = Counter(
        row[0].data_type
        for row in sheet.iter_rows(
            min_row=2,
            max_row=len(frame) + 1,
            min_col=date_column,
            max_col=date_column,
            values_only=False,
        )
    )
    openpyxl_book.close()
    date_summary["excel_cell_data_types"] = dict(raw_excel_date_types)

    audit = {
        "source": {
            "path": str(workbook_path),
            "sha256": actual_hash,
            "expected_sha256": SOURCE_SHA256,
            "hash_matches": actual_hash.lower() == SOURCE_SHA256,
        },
        "workbook": {"sheets": sheet_summaries},
        "records": {
            "total": int(len(frame)),
            "labelled": int(frame["category_normalized"].notna().sum()),
            "unlabelled": int(frame["category_normalized"].isna().sum()),
            "raw_nonempty_category_strings": int(frame["category_raw"].dropna().nunique()),
            "whitespace_normalized_categories": int(frame["category_normalized"].dropna().nunique()),
        },
        "duplicates": {
            "rows_in_exact_full_duplicates": int(duplicate_all.sum()),
            "exact_full_duplicate_groups": int(frame.loc[duplicate_all].groupby(list(RAW_COLUMNS), dropna=False).ngroups),
            "rows_in_exact_content_duplicates_excluding_transaction_number": int(duplicate_content.sum()),
            "content_duplicate_groups_excluding_transaction_number": int(
                frame.loc[duplicate_content].groupby(content_columns, dropna=False).ngroups
            ),
            "policy": "No records are deleted automatically. Similar or repeated descriptions are not treated as duplicate transactions.",
        },
        "descriptions": {
            "unique_raw_nonmissing": int(frame["Transaction Description"].dropna().nunique()),
            "unique_normalized": int(frame["description_normalized"].nunique()),
            "description_template_groups": int(frame["description_group_id"].nunique()),
            "repeated_normalized_description_count": int((frame["description_normalized"].value_counts() > 1).sum()),
            "largest_group_records": int(group_summary["record_count"].max()),
            "grouping_rule_review": "Top groups and raw-variant counts are exported for manual over-/under-merging review.",
        },
        "amounts": amount_summary,
        "dates": date_summary,
        "supervised_exclusion": {
            "missing_label_records": int(len(frame) - len(labelled)),
            "rule": "Missing-label records remain in audited_records.csv but are excluded from supervised splits and scoring.",
        },
    }

    write_json(output_dir / "data_audit.json", audit)
    frame.to_csv(output_dir / "audited_records.csv", index=False)
    missingness.to_csv(output_dir / "missingness.csv", index=False)
    raw_category.to_csv(output_dir / "category_counts_raw.csv", index=False)
    normalized_category.to_csv(output_dir / "category_counts_normalized.csv", index=False)
    group_summary.to_csv(output_dir / "description_group_audit.csv", index=False)
    repeated_descriptions.to_csv(output_dir / "repeated_descriptions.csv", index=False)
    date_examples.to_csv(output_dir / "date_examples.csv", index=False)

    report = f"""# Original workbook data audit

## Source integrity

- Workbook SHA-256: `{actual_hash}`
- Expected SHA-256 match: **{audit['source']['hash_matches']}**
- Transaction sheet: `{TRANSACTION_SHEET}`
- Category-description sheet: `{CATEGORY_SHEET}`

## Records and labels

- Total transaction rows: **{audit['records']['total']:,}**
- Labelled rows: **{audit['records']['labelled']:,}**
- Unlabelled rows retained for audit: **{audit['records']['unlabelled']:,}**
- Raw non-empty category strings: **{audit['records']['raw_nonempty_category_strings']}**
- Categories after whitespace trimming: **{audit['records']['whitespace_normalized_categories']}**

No rare class is deleted or merged. Missing-label rows are excluded only from supervised model fitting and evaluation.

## Description groups and duplicates

- Unique normalized descriptions: **{audit['descriptions']['unique_normalized']:,}**
- Frozen template groups: **{audit['descriptions']['description_template_groups']:,}**
- Largest template group: **{audit['descriptions']['largest_group_records']:,} records**
- Rows belonging to exact full-row duplicate groups: **{audit['duplicates']['rows_in_exact_full_duplicates']:,}**
- Rows belonging to exact content duplicates when transaction number is excluded: **{audit['duplicates']['rows_in_exact_content_duplicates_excluding_transaction_number']:,}**

Repeated descriptions and transaction identifiers are not interpreted as proof of duplicate transactions. No automatic deduplication is applied.

## Amounts

- Negative debit values: **{amount_summary['negative_debit_count']:,}**
- Negative credit values: **{amount_summary['negative_credit_count']:,}**
- Both debit and credit present: **{amount_summary['both_amounts_present_count']:,}**
- Neither amount present: **{amount_summary['neither_amount_present_count']:,}**

Negative values remain available to the signed-log preprocessing. Missingness indicators distinguish absent amounts from genuine zeros.

## Dates

- Ambiguous day/month strings: **{date_summary['ambiguous_day_month_count']:,}**
- Strings supporting day-first interpretation only: **{date_summary['day_first_only_count']:,}**
- Strings supporting month-first interpretation only: **{date_summary['month_first_only_count']:,}**
- Unclassified date values: **{date_summary['unclassified_count']:,}**

Raw dates and types are retained. Date is excluded from Stage A predictors and no chronological result is reported.

## Stage A feature boundary

The initial models use Transaction Type, Debit Amount, Credit Amount, explicit amount-missing indicators, debit/credit direction and, where specified, the original bank Transaction Description. Category is the target. Transaction Number is traceability-only. Balance, location and date are excluded.
"""
    (output_dir / "DATA_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    return audit

