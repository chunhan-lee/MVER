"""find_nearest_albedo: the albedo CSV travels with the dataset, not the UI setting."""
from __future__ import annotations

from pathlib import Path

import pytest

from run_pipeline import find_nearest_albedo


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("wavelength,albedo\n", encoding="utf-8")
    return p


def test_date_folder_beats_raw_root(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    _touch(root / "panel_albedo.csv")
    own = _touch(root / "2025-05-06" / "panel_albedo.csv")
    assert find_nearest_albedo(root / "2025-05-06") == own


def test_raw_root_serial_data(tmp_path: Path) -> None:
    root = tmp_path / "BBG 2026" / "raw"
    (root / "2026-05-26").mkdir(parents=True)
    serial = _touch(root / "serial_data_RP06-2545005-OB.csv")
    assert find_nearest_albedo(root / "2026-05-26") == serial


def test_does_not_climb_past_raw_root(tmp_path: Path) -> None:
    _touch(tmp_path / "panel_albedo.csv")          # a sibling dataset's level
    (tmp_path / "raw" / "2025-05-06").mkdir(parents=True)
    assert find_nearest_albedo(tmp_path / "raw" / "2025-05-06") is None


def test_two_candidates_in_one_folder_refused(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    (root / "d").mkdir(parents=True)
    _touch(root / "panel_albedo.csv")
    _touch(root / "serial_data_X.csv")
    with pytest.raises(ValueError, match="keep exactly one"):
        find_nearest_albedo(root / "d")
