from __future__ import annotations

from mechanism_shift.data.contract import (
    get_clean_corrupted_pair,
    get_label_text,
    get_text,
    normalize_task_name,
)


def test_task_name_normalization() -> None:
    assert normalize_task_name("IOI") == "ioi"
    assert normalize_task_name("gt") == "greater_than"
    assert normalize_task_name("SI") == "perfectly_aligned_infilling"
    assert normalize_task_name("pai") == "perfectly_aligned_infilling"


def test_row_extractors() -> None:
    row = {"clean": "The year 1975", "corrupted": "The year 1901", "label": "1976"}
    assert get_clean_corrupted_pair(row) == ("The year 1975", "The year 1901")
    assert get_text(row) == "The year 1975"
    assert get_label_text(row) == "1976"
