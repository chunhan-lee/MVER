"""UI-facing domain models. Per data-model.md.

Frozen dataclasses for snapshots/config; `DateReviewItem` is mutable because its
status and panel edits change over the review/run lifecycle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SourceMode = Literal["single", "batch"]
ReviewStatus = Literal["pending", "confirmed", "running", "succeeded", "failed"]
OnlineSource = Literal["esri_satellite", "osm"]


@dataclass(frozen=True)
class RunConfiguration:
    """Researcher's chosen inputs and options for a run."""

    raw_source: Path
    source_mode: SourceMode
    shapefile: Path
    generate_report: bool = True
    diagnostic_vi: str = "NDVI"
    export_plot_crops: bool = False
    crop_selections: tuple[str, ...] = ()


@dataclass(frozen=True)
class MetadataSummary:
    """Display-ready flight/camera metadata for one date (a snapshot)."""

    camera: str
    location: str
    altitude_m: float
    flight_path: tuple[tuple[float, float], ...]  # ordered (lon, lat)
    bands: tuple[str, ...]
    n_captures: int
    camera_id: str = "dji_m3m"   # pipeline.cameras name; the review page differs by camera


@dataclass(frozen=True)
class PanelPolygon:
    """One band's calibration-panel outline in image pixel coords (col, row)."""

    band: str
    vertices: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class PanelOverride:
    """Persisted per-date panel correction (serialized to panel_override.json).

    `capture_key` names the photo the boxes were drawn on. Without it the
    polygons are unusable: a date can hold several panel captures and the
    panel sits in a different place in each.
    """

    date: str
    capture_key: str
    linked: bool = False
    polygons: dict[str, list[list[float]]] = field(default_factory=dict)


@dataclass(frozen=True)
class VICatalogEntry:
    """One vegetation index shown on the catalog page (indice_list.csv row)."""

    name: str
    description: str
    formula: str
    reference: str
    source: Literal["builtin", "custom"]
    valid: bool


@dataclass(frozen=True)
class BasemapPreference:
    """Tool-level basemap setting (persisted to ui/.ui_settings.json)."""

    online_source: OnlineSource = "esri_satellite"
    custom_basemap_path: Path | None = None


@dataclass(frozen=True)
class BasemapChoice:
    """Resolved basemap for the review map (return value of resolve_basemap;
    not persisted). Exactly one of image_path/tile_url is set for
    custom/tile; 'none' sets neither and always carries unavailable_reason."""

    kind: Literal["custom", "tile", "none"]
    image_path: Path | None
    tile_url: str | None
    unavailable_reason: str | None


@dataclass
class DateReviewItem:
    """Per-date reviewable state (mutable across the review/run lifecycle)."""

    date: str  # canonical YYYY-MM-DD
    raw_dir: Path
    output_dir: Path | None = None  # exact run output folder (no date appended)
    panel_available: bool = False
    metadata: MetadataSummary | None = None
    panel_capture_key: str = ""  # which panel capture is selected
    panel_positions: dict[str, PanelPolygon] = field(default_factory=dict)
    panel_confirmed: bool = False
    panel_linked: bool = False  # default: adjust each band independently
    has_saved_override: bool = False
    skip: bool = False  # batch: exclude this date from the run
    status: ReviewStatus = "pending"
    failure_reason: str | None = None
