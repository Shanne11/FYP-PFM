from __future__ import annotations

import pandas as pd

from smartnote_abc.constants import PROJECT_ROOT, RAW_WORKBOOK, SOURCE_SHA256
from smartnote_abc.data import labelled_records, load_transactions
from smartnote_abc.grouping import assert_group_disjoint, description_template
from smartnote_abc.io_utils import sha256_file


def test_source_hash_and_stable_record_ids() -> None:
    assert sha256_file(RAW_WORKBOOK) == SOURCE_SHA256
    first = load_transactions(RAW_WORKBOOK)
    second = load_transactions(RAW_WORKBOOK)
    assert first["record_id"].is_unique
    assert first["record_id"].equals(second["record_id"])


def test_group_rule_does_not_collapse_merchant_name() -> None:
    assert description_template("TRADING212UK") == "trading212uk"
    assert description_template("w1185123616") == "<id>"


def test_frozen_manifests_are_group_disjoint() -> None:
    root = PROJECT_ROOT / "outputs" / "splits"
    source = labelled_records(load_transactions(RAW_WORKBOOK))
    for seed in (42, 52, 62, 72, 82):
        manifest = pd.read_csv(root / f"split_seed_{seed}.csv")
        assert set(manifest["record_id"]) == set(source["record_id"])
        assert_group_disjoint(manifest)
        assert manifest["record_id"].is_unique

