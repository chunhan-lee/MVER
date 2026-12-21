"""Tool-level settings file is shared by the basemap and panel-albedo sections."""
from __future__ import annotations

from pathlib import Path

from ui.services.basemap import load_preference, save_preference
from ui.services.config import read_ui_settings, update_ui_settings
from ui.state import BasemapPreference


def test_missing_file_reads_as_empty(tmp_path: Path) -> None:
    assert read_ui_settings(tmp_path / "absent.json") == {}


def test_update_merges_instead_of_replacing(tmp_path: Path) -> None:
    path = tmp_path / ".ui_settings.json"
    update_ui_settings({"panel_albedo_csv": "a.csv"}, path)
    update_ui_settings({"online_source": "osm"}, path)
    assert read_ui_settings(path) == {
        "panel_albedo_csv": "a.csv", "online_source": "osm"}


def test_saving_basemap_keeps_albedo_setting(tmp_path: Path) -> None:
    path = tmp_path / ".ui_settings.json"
    update_ui_settings({"panel_albedo_csv": "new_panel.csv"}, path)
    save_preference(BasemapPreference(online_source="osm"), path)
    assert read_ui_settings(path)["panel_albedo_csv"] == "new_panel.csv"
    assert load_preference(path).online_source == "osm"
