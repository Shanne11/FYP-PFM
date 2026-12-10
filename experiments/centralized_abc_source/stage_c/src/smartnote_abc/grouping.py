from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable

import numpy as np
import pandas as pd


_DATE_TOKEN = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b")
_LONG_NUMBER = re.compile(r"\b\d{4,}\b")
_ALPHANUMERIC_TOKEN = re.compile(r"\b[a-z0-9]{8,}\b")
_PUNCTUATION = re.compile(r"[^a-z0-9<>]+")
_SPACE = re.compile(r"\s+")


def normalize_description(value: object) -> str:
    """Normalize formatting without using the category label."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "<missing_description>"
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    text = _PUNCTUATION.sub(" ", text)
    return _SPACE.sub(" ", text).strip() or "<missing_description>"


def description_template(value: object) -> str:
    """Create a fixed label-free template key for obviously variable identifiers."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "<missing_description>"
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    text = _DATE_TOKEN.sub(" <date> ", text)
    text = _ALPHANUMERIC_TOKEN.sub(
        lambda match: " <id> "
        if any(character.isalpha() for character in match.group(0))
        and sum(character.isdigit() for character in match.group(0)) >= 6
        else match.group(0),
        text,
    )
    text = _LONG_NUMBER.sub(" <num> ", text)
    text = _PUNCTUATION.sub(" ", text)
    return _SPACE.sub(" ", text).strip() or "<missing_description>"


def description_group_id(template: str) -> str:
    return "dg_" + hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]


def assign_group_disjoint_partitions(
    frame: pd.DataFrame,
    seed: int,
    targets: dict[str, float],
) -> pd.Series:
    """Assign whole groups while balancing record counts toward fixed targets.

    Groups are ordered by descending size. Randomness only breaks size ties and
    chooses among equally under-filled partitions. Labels are never consulted.
    """
    group_sizes = frame.groupby("description_group_id", sort=False).size().rename("rows").reset_index()
    rng = np.random.default_rng(seed)
    group_sizes["tie"] = rng.random(len(group_sizes))
    group_sizes = group_sizes.sort_values(["rows", "tie"], ascending=[False, True]).reset_index(drop=True)

    partitions = list(targets)
    total_rows = int(group_sizes["rows"].sum())
    target_rows = {name: targets[name] * total_rows for name in partitions}
    assigned_rows = {name: 0 for name in partitions}
    assignments: dict[str, str] = {}

    for row in group_sizes.itertuples(index=False):
        remaining = {name: target_rows[name] - assigned_rows[name] for name in partitions}
        best_remaining = max(remaining.values())
        candidates = [name for name in partitions if abs(remaining[name] - best_remaining) < 1e-12]
        chosen = candidates[int(rng.integers(0, len(candidates)))]
        assignments[str(row.description_group_id)] = chosen
        assigned_rows[chosen] += int(row.rows)

    result = frame["description_group_id"].map(assignments)
    if result.isna().any():
        raise RuntimeError("At least one description group was not assigned")
    return result.astype("string")


def assert_group_disjoint(frame: pd.DataFrame, partition_column: str = "partition") -> None:
    counts = frame.groupby("description_group_id")[partition_column].nunique(dropna=False)
    violating = counts[counts != 1]
    if not violating.empty:
        raise AssertionError(f"Description groups cross partitions: {violating.index[:10].tolist()}")


def overlap_count(values_a: Iterable[str], values_b: Iterable[str]) -> int:
    return len(set(values_a).intersection(values_b))

