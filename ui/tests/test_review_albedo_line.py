"""Review page: the albedo line names the CSV in force and its band values,
and Browse follows raw data that lives outside the project."""
from __future__ import annotations

from pathlib import Path

import ui.views.metadata_review as mr
from ui.views.source_select import _outside_project

_CFG = {"panel": {"band_wavelength_ranges": {
    "Green": [548, 572], "Red": [634, 666],
    "RedEdge": [714, 746], "NIR": [834, 886]}}}


def _write_csv(tmp_path: Path, value: float) -> Path:
    csv = tmp_path / "serial_data_RP06.csv"
    rows = "\n".join(f"{wl},{value}" for wl in range(500, 900))
    csv.write_text(f"wavelength,albedo\n{rows}\n", encoding="utf-8")
    return csv


def test_albedo_line_shows_path_and_four_bands(tmp_path: Path) -> None:
    line = mr._albedo_line(_CFG, _write_csv(tmp_path, 0.5))
    assert "serial_data_RP06.csv" in line and str(tmp_path) in line
    for band in ("Green", "Red", "RedEdge", "NIR"):
        assert f"{band} 0.5000" in line


def test_albedo_line_survives_unusable_csv(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("nope\n1\n", encoding="utf-8")
    assert "unusable" in mr._albedo_line(_CFG, bad)
    assert "no CSV" in mr._albedo_line(_CFG, None)


def test_outside_project(tmp_path: Path) -> None:
    assert _outside_project(tmp_path)
    assert not _outside_project(Path(__file__).parent)
    assert not _outside_project(tmp_path / "missing")
