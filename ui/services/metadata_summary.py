"""Build a display-ready MetadataSummary from a Step-1 metadata DataFrame."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ui.state import MetadataSummary

logger = logging.getLogger(__name__)


def panel_status(summary: MetadataSummary, date_item: Any) -> str:
    """The review pages' "Panel available" line: a non-M3M camera picks its own panel in Step 2."""
    if summary.camera_id != "dji_m3m":
        return "chosen automatically in Step 2 (ground frames)"
    return "yes" if date_item.panel_available else "no"


def build_metadata_summary(metadata_df: pd.DataFrame, cfg: dict[str, Any]) -> MetadataSummary:
    """Summarize flight/camera metadata for display (no pipeline execution)."""
    lat = metadata_df.get("GpsLatitude")
    lon = metadata_df.get("GpsLongitude")
    alt = metadata_df.get("RelativeAltitude")

    flight_path = tuple(
        (float(lo), float(la))
        for lo, la in zip(lon, lat)
        if pd.notna(lo) and pd.notna(la)
    ) if lat is not None and lon is not None else ()

    location = (
        f"{float(lat.mean()):.5f}, {float(lon.mean()):.5f}"
        if flight_path else "unknown"
    )

    bands = tuple(cfg.get("sensor", {}).get("bands", {}).keys()) or (
        "Green", "Red", "RedEdge", "NIR")

    from pipeline.cameras import active_camera

    camera = active_camera()   # set by Step 1 (run_step_1 detects it from the folder)
    return MetadataSummary(
        camera=camera.label,
        camera_id=camera.name,
        location=location,
        altitude_m=float(alt.median()) if alt is not None and alt.notna().any() else 0.0,
        flight_path=flight_path,
        bands=bands,
        n_captures=int(len(metadata_df)),
    )
