"""T008 [US1] — single-date detection + date normalization.

TDD red until ui/services/date_discovery.py lands (T010).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ui.services.date_discovery import (
    discover_dates,
    is_single_date_folder,
    normalize_date,
)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("2025-06-18", "2025-06-18"),  # canonical
        ("20250618", "2025-06-18"),    # compact CLI form
        ("2025-6-8", "2025-06-08"),    # loose single-digit month/day
        ("panel_albedo.csv", None),    # loose file
        ("refl_panel", None),          # non-date folder
        ("not-a-date", None),
        ("2025-13-40", None),          # out-of-range → not a real date
    ],
)
def test_normalize_date(name: str, expected: str | None) -> None:
    assert normalize_date(name) == expected


def test_is_single_date_folder(raw_root: Path) -> None:
    # A folder whose own name is a date → single-date folder.
    assert is_single_date_folder(raw_root / "2025-06-18") is True
    # The batch parent's own name ("raw_images") is not a date.
    assert is_single_date_folder(raw_root) is False


def test_discover_dates_single_folder(raw_root: Path) -> None:
    items = discover_dates(raw_root / "2025-07-01")
    assert len(items) == 1
    assert items[0].date == "2025-07-01"
    assert items[0].status == "pending"
    assert items[0].raw_dir == raw_root / "2025-07-01"


def test_discover_dates_batch_root(raw_root: Path) -> None:
    # T022 [US2]: batch root → only recognized dates, sorted asc, loose files ignored.
    items = discover_dates(raw_root)
    assert [it.date for it in items] == ["2025-06-18", "2025-07-01"]
    assert all(it.status == "pending" for it in items)
