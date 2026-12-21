"""
03_geolocation/geodataframe_builder.py
======================================
Convert FootprintResult list + metadata into a per-capture GeoDataFrame.

Each row represents one retained capture.  The geometry column contains the
UTM footprint polygon.  Additional metadata columns (RTK flag, irradiance,
etc.) can be carried over from the source metadata DataFrame.

Typical usage
-------------
    from pipeline.geolocation.geodataframe_builder import (
        build_capture_geodataframe,
        save_geodataframe,
    )

    gdf = build_capture_geodataframe(
        metadata_df=meta,
        footprint_results=fps,
        retained_idx=report.retained_idx,
    )
    save_geodataframe(gdf, "results/capture_footprints.gpkg")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Union

import geopandas as gpd
import pandas as pd

from pipeline.geolocation.footprint import FootprintResult

logger = logging.getLogger(__name__)

__all__ = [
    "build_capture_geodataframe",
    "save_geodataframe",
]


# ---------------------------------------------------------------------------
# Default columns carried from metadata_df (always included when present)
# ---------------------------------------------------------------------------

_DEFAULT_META_COLUMNS = [
    "CaptureUUID",
    "capture_idx",
    "RtkFlag",
    "UTCAtExposure",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_capture_geodataframe(
    metadata_df: pd.DataFrame,
    footprint_results: List[FootprintResult],
    retained_idx: Optional[List[int]] = None,
    epsg: int = 32632,
    extra_columns: Optional[List[str]] = None,
) -> gpd.GeoDataFrame:
    """Build a per-capture GeoDataFrame from metadata and footprint results.

    Parameters
    ----------
    metadata_df : pd.DataFrame
        Full metadata DataFrame (one row per capture).
    footprint_results : list[FootprintResult]
        Footprint results aligned to *retained_idx* (or all rows if None).
        Length must match the number of retained rows.
    retained_idx : list[int] or None
        Integer row indices into *metadata_df* for retained captures.
        If ``None``, all rows are used.
    epsg : int
        EPSG code of the footprint CRS (default: UTM 32N).
    extra_columns : list[str] or None
        Additional columns from *metadata_df* to include in the output
        beyond the default set (CaptureUUID, capture_idx, RtkFlag).

    Returns
    -------
    gpd.GeoDataFrame
        Columns: CaptureUUID, capture_idx, geometry (Polygon), VZA_deg,
        GSD_m, center_lat, center_lon, altitude_agl, RtkFlag, plus any
        requested *extra_columns*.

    Raises
    ------
    ValueError
        If the number of footprint results does not match retained rows.
    """
    if retained_idx is not None:
        meta_subset = metadata_df.iloc[retained_idx].reset_index(drop=True)
    else:
        meta_subset = metadata_df.reset_index(drop=True)

    if len(footprint_results) != len(meta_subset):
        raise ValueError(
            f"Mismatch: {len(footprint_results)} footprint results "
            f"vs {len(meta_subset)} metadata rows."
        )

    # Empty input: return empty GeoDataFrame with correct CRS
    if len(footprint_results) == 0:
        gdf = gpd.GeoDataFrame(
            columns=["CaptureUUID", "capture_idx", "geometry"],
            geometry="geometry",
            crs=f"EPSG:{epsg}",
        )
        logger.info("Built empty GeoDataFrame (0 captures), CRS=EPSG:%d", epsg)
        return gdf

    # Merge default + extra column lists (de-duplicated)
    carry_cols = list(_DEFAULT_META_COLUMNS)
    if extra_columns:
        for col in extra_columns:
            if col not in carry_cols:
                carry_cols.append(col)

    rows: list[dict] = []
    for i, fp in enumerate(footprint_results):
        meta_row = meta_subset.iloc[i]
        row: dict = {
            "geometry": fp.footprint,
            "VZA_deg": fp.vza_deg,
            "GSD_m": fp.gsd_m,
            "center_lat": fp.center_lat,
            "center_lon": fp.center_lon,
            "altitude_agl": fp.altitude_agl,
        }

        # Carry over metadata columns
        for col in carry_cols:
            if col in meta_subset.columns:
                row[col] = meta_row[col]

        rows.append(row)

    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=f"EPSG:{epsg}")

    # Reorder columns: metadata first, then footprint-derived, then geometry
    preferred_order = [
        "CaptureUUID", "capture_idx",
        "VZA_deg", "GSD_m",
        "center_lat", "center_lon", "altitude_agl",
        "RtkFlag",
    ]
    if extra_columns:
        preferred_order.extend(
            c for c in extra_columns if c not in preferred_order
        )
    preferred_order.append("geometry")

    final_cols = [c for c in preferred_order if c in gdf.columns]
    remaining = [c for c in gdf.columns if c not in final_cols]
    gdf = gdf[final_cols + remaining]

    logger.info(
        "Built GeoDataFrame: %d captures, CRS=EPSG:%d, columns=%s",
        len(gdf), epsg, list(gdf.columns),
    )

    return gdf


def save_geodataframe(
    gdf: gpd.GeoDataFrame,
    output_path: Union[str, Path],
    driver: str = "GPKG",
    layer: str = "capture_footprints",
) -> Path:
    """Save the capture GeoDataFrame to disk.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        The GeoDataFrame to save.
    output_path : str or Path
        Output file path (e.g. ``results/capture_footprints.gpkg``).
    driver : str
        OGR driver name.  Default ``"GPKG"`` (GeoPackage).
    layer : str
        Layer name within the file.

    Returns
    -------
    Path
        Resolved output path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver=driver, layer=layer)
    logger.info(
        "Saved GeoDataFrame -> %s (layer=%s, %d rows)",
        output_path, layer, len(gdf),
    )
    return output_path
