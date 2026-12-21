"""Tool-level settings (US4): preferred online basemap source + custom basemap,
and the calibration panel's albedo CSV.

Persisted to `ui/.ui_settings.json` — a tool preference, not a per-run choice
(FR-012/FR-013). The review map re-reads it on every render, so a saved change
shows up on the next screen without a restart.
"""
from __future__ import annotations

import logging
from pathlib import Path

from nicegui import ui

from ui.services.basemap import load_preference, save_preference
from ui.services.config import load_cfg, read_ui_settings, update_ui_settings
from ui.state import BasemapPreference
from ui.views.file_picker import pick_file

logger = logging.getLogger(__name__)

_SOURCES = {
    "esri_satellite": "Satellite — Esri World Imagery (default)",
    "osm": "OpenStreetMap",
}
_IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
_NONE = "— none —"


def render_settings() -> None:
    """Render the settings page and persist edits on Save."""
    pref = load_preference()
    state = {"custom": pref.custom_basemap_path}

    ui.label("Settings").classes("text-lg font-bold")
    ui.label("Basemap shown under the flight path and plot boundaries during review.") \
        .classes("text-sm text-muted")

    source = ui.select(_SOURCES, value=pref.online_source,
                        label="Preferred online source").classes("w-96 mt-2")

    ui.label("Custom basemap — a georeferenced image (GeoTIFF) takes priority "
             "over the online source when set.").classes("text-sm text-muted mt-4")
    path_label = ui.label(str(state["custom"] or _NONE)).classes("text-sm")

    async def _browse() -> None:
        picked = await pick_file(str(state["custom"] or ""), _IMAGE_EXTS)
        if picked is not None:
            state["custom"] = picked
            path_label.set_text(str(picked))

    def _clear() -> None:
        state["custom"] = None
        path_label.set_text(_NONE)

    with ui.row().classes("gap-2"):
        ui.button("Choose…", on_click=_browse).props("outline color=primary")
        ui.button("Clear", on_click=_clear).props("flat")

    def _save() -> None:
        path = save_preference(BasemapPreference(
            online_source=source.value, custom_basemap_path=state["custom"]))
        ui.notify(f"Saved → {path}", type="positive")

    ui.button("Save", on_click=_save).props("color=primary").classes("mt-4")

    _render_albedo_setting()


def _band_albedo_summary(csv_path: Path) -> str:
    """Band-integrated albedo for a candidate CSV, or the reason it is unusable."""
    from ui.services.pipeline_runner import band_albedo

    values = band_albedo(csv_path, load_cfg())
    return "  ".join(f"{band} {a:.3f}" for band, a in values.items())


def _render_albedo_setting() -> None:
    """Panel albedo CSV — the reflectance of the calibration panel in use."""
    default = str(load_cfg()["paths"].get("panel_albedo_csv", ""))
    state = {"csv": read_ui_settings().get("panel_albedo_csv")}

    ui.label("Calibration panel").classes("text-lg font-bold mt-8")
    ui.label("Spectral albedo CSV (columns: wavelength, albedo) of the reflectance "
             "panel used on the flights. Fallback only: a panel_albedo.csv or "
             "serial_data_*.csv in the date's raw-image folder, or in the raw folder "
             "above it, is used first -- so each dataset carries its own panel.").classes("text-sm text-muted")
    ui.label(f"Default when unset: {default}").classes("text-xs text-muted")

    csv_label = ui.label(str(state["csv"] or _NONE)).classes("text-sm mt-2")
    check_label = ui.label("").classes("text-sm")

    def _check() -> None:
        if not state["csv"]:
            check_label.set_text("")
            return
        try:
            check_label.set_text(f"Band albedo → {_band_albedo_summary(Path(state['csv']))}")
            check_label.classes(replace="text-sm text-positive")
        except Exception as exc:  # unreadable / wrong columns / no data in a band
            check_label.set_text(f"Unusable CSV: {exc}")
            check_label.classes(replace="text-sm text-negative")

    async def _browse() -> None:
        picked = await pick_file(str(state["csv"] or default), (".csv",))
        if picked is not None:
            state["csv"] = picked
            csv_label.set_text(str(picked))
            _check()

    def _clear() -> None:
        state["csv"] = None
        csv_label.set_text(_NONE)
        check_label.set_text("")

    with ui.row().classes("gap-2"):
        ui.button("Choose…", on_click=_browse).props("outline color=primary")
        ui.button("Clear", on_click=_clear).props("flat")

    def _save() -> None:
        path = update_ui_settings(
            {"panel_albedo_csv": str(state["csv"]) if state["csv"] else None})
        ui.notify(f"Saved → {path}", type="positive")

    ui.button("Save", on_click=_save).props("color=primary").classes("mt-4")

    _check()
