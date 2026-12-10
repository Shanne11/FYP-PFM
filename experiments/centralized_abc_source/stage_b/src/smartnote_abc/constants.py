from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT.parent
RAW_WORKBOOK = PACKAGE_ROOT / "data" / "raw" / "laramee26openBankTransactionData.xlsx"
TRANSACTION_SHEET = "Anonymized Original with Catego"
CATEGORY_SHEET = "Description of Categories"
SOURCE_SHA256 = "716eaf9ad4a3cf60dc9c9c8a20ed9a917c545a1b5f139f40ed91d2104faa3ff7"
SEEDS = (42, 52, 62, 72, 82)
TARGET_PROPORTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}

RAW_COLUMNS = (
    "Transaction Number",
    "Transaction Date",
    "Transaction Type",
    "Transaction Description",
    "Debit Amount",
    "Credit Amount",
    "Balance",
    "Category",
    "Location City",
    "Location Country",
)

PREDICTOR_WHITELIST = (
    "Transaction Type",
    "Debit Amount",
    "Credit Amount",
    "amount_direction",
    "Transaction Description",
)

FORBIDDEN_INITIAL_PREDICTORS = (
    "Category",
    "Transaction Number",
    "Balance",
    "Location City",
    "Location Country",
    "Transaction Date",
    "record_id",
    "description_group_id",
)

