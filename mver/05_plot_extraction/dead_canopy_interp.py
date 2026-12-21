"""
05_plot_extraction/dead_canopy_interp.py
=========================================
Dead canopy detection and position interpolation.

When a plant dies mid-season the canopy disappears from the image.
SAM2 cannot lock onto it, and NDVI drops below 5%.  Without correction,
the extraction polygon falls back to the raw shapefile projection, which
may be slightly offset from the true plot position due to GPS drift.

This module estimates the positional correction for a dead plot by
using its grid neighbours (left / right / up / down in the 8×10 ROW×COL
grid).  Each live neighbour provides an empirical correction vector:

    correction_i = sam2_centroid_i_px − shapefile_centroid_i_px

The dead plot's corrected polygon is obtained by translating the
shapefile-projected polygon by the weighted mean of neighbour corrections
(inverse grid-distance weights).

Architecture: called as a post-processing pass within run_pipeline.py
after the first extraction round for each capture has collected centroids
for all live plots.  Reflectance bands must still be in scope.

Public API
----------
is_dead_canopy(result, threshold)      — classify a result as dead
collect_live_centroid(...)             — update per-capture centroid maps
interpolate_dead_canopy(...)           — compute corrected polygon
apply_dead_canopy_extraction(...)      — re-extract with corrected polygon
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import geopandas as gpd

logger = logging.getLogger(__name__)

__all__ = [
    "DeadCanopyRecord",
    "is_dead_canopy",
    "collect_live_centroid",
    "interpolate_dead_canopy",
    "apply_dead_canopy_extraction",
]

# Threshold: fraction of plot pixels that are vegetation
DEAD_VEG_COVERAGE_THRESHOLD = 0.05


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class DeadCanopyRecord:
    """Per-plot record for the dead-canopy interpolation pass.

    Attributes
    ----------
    plot_id : str
        The dead/missing plot identifier.
    shapefile_centroid_px : np.ndarray, shape (2,)
        Centroid of the shapefile-projected polygon BEFORE SAM2 / inset,
        in image pixel coordinates [col, row].
    shapefile_polygon_px : np.ndarray, shape (N, 2)
        Full shapefile-projected polygon (before inset).
    polygon_area_m2 : float
        Polygon area in UTM space, used by inset_polygon_by_distance().
    result_index : int
        Index in the all_extraction_results list for in-place update.
    """

    plot_id: str
    shapefile_centroid_px: np.ndarray
    shapefile_polygon_px: np.ndarray
    polygon_area_m2: float
    result_index: int


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def is_dead_canopy(
    vegetation_coverage: float,
    threshold: float = DEAD_VEG_COVERAGE_THRESHOLD,
) -> bool:
    """Return True when a plot's vegetation coverage indicates plant death."""
    return vegetation_coverage < threshold


def collect_live_centroid(
    plot_id: str,
    final_polygon_px: np.ndarray,
    shapefile_polygon_px: np.ndarray,
    cap_live_centroids: dict[str, np.ndarray],
    cap_shapefile_centroids: dict[str, np.ndarray],
) -> None:
    """Store centroids for a successfully extracted live plot.

    Called during the first extraction pass for each live (non-dead) plot.

    Parameters
    ----------
    plot_id : str
    final_polygon_px : np.ndarray, (N, 2)
        Polygon used for final extraction (after SAM2 + inset).
    shapefile_polygon_px : np.ndarray, (N, 2)
        Polygon immediately after project_polygon_to_pixels() (before SAM2).
    cap_live_centroids : dict  — mutated in-place
    cap_shapefile_centroids : dict  — mutated in-place
    """
    valid_final = final_polygon_px[~np.isnan(final_polygon_px).any(axis=1)]
    valid_shp = shapefile_polygon_px[~np.isnan(shapefile_polygon_px).any(axis=1)]
    if len(valid_final) >= 3:
        cap_live_centroids[plot_id] = valid_final.mean(axis=0)
    if len(valid_shp) >= 3:
        cap_shapefile_centroids[plot_id] = valid_shp.mean(axis=0)


def _get_grid_neighbours(
    plot_id: str,
    plots_gdf: gpd.GeoDataFrame,
) -> list[str]:
    """Return plot IDs of the 4 cardinal grid neighbours (ROW±1, COL±1).

    Requires the GeoDataFrame to contain 'ROW' and 'COL' integer columns
    and a 'plot_id' string column.

    Returns the subset of neighbours that actually exist in the shapefile.
    """
    row_col = plots_gdf.loc[plots_gdf["plot_id"] == plot_id, ["ROW", "COL"]]
    if row_col.empty:
        return []
    r, c = int(row_col.iloc[0]["ROW"]), int(row_col.iloc[0]["COL"])

    neighbour_ids = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        mask = (plots_gdf["ROW"] == r + dr) & (plots_gdf["COL"] == c + dc)
        matched = plots_gdf.loc[mask, "plot_id"]
        if not matched.empty:
            neighbour_ids.append(str(matched.iloc[0]))
    return neighbour_ids


def interpolate_dead_canopy(
    record: DeadCanopyRecord,
    plots_gdf: gpd.GeoDataFrame,
    cap_live_centroids: dict[str, np.ndarray],
    cap_shapefile_centroids: dict[str, np.ndarray],
) -> tuple[Optional[np.ndarray], int, float]:
    """Estimate the corrected polygon for a dead/missing plot.

    Algorithm
    ---------
    1. Find up to 4 cardinal grid neighbours.
    2. For each live neighbour that has both a SAM2 centroid and a
       shapefile centroid:
         correction_i = live_centroid_i - shapefile_centroid_i  [pixels]
    3. Weighted average (weight = 1, all direct neighbours have equal
       grid distance = 1).
    4. Translate record.shapefile_polygon_px by mean_correction.

    Parameters
    ----------
    record : DeadCanopyRecord
    plots_gdf : GeoDataFrame  (must have 'ROW', 'COL', 'plot_id')
    cap_live_centroids : dict  plot_id → SAM2 final centroid [col, row]
    cap_shapefile_centroids : dict  plot_id → shapefile projected centroid

    Returns
    -------
    corrected_polygon_px : np.ndarray (N, 2) or None (if no neighbours)
    n_neighbours : int  number of valid neighbours used
    correction_magnitude_px : float  length of applied correction vector
    """
    neighbours = _get_grid_neighbours(record.plot_id, plots_gdf)
    if not neighbours:
        logger.debug("Plot %s: no grid neighbours found.", record.plot_id)
        return None, 0, 0.0

    corrections = []
    for nb_id in neighbours:
        live_c = cap_live_centroids.get(nb_id)
        shp_c = cap_shapefile_centroids.get(nb_id)
        if live_c is None or shp_c is None:
            continue
        corrections.append(live_c - shp_c)

    if not corrections:
        logger.debug(
            "Plot %s: neighbours found (%s) but none are live in this capture.",
            record.plot_id, neighbours,
        )
        return None, 0, 0.0

    mean_correction = np.mean(corrections, axis=0)  # shape (2,) [dcol, drow]
    magnitude = float(np.linalg.norm(mean_correction))

    corrected_polygon = record.shapefile_polygon_px + mean_correction
    n_nb = len(corrections)
    logger.debug(
        "Plot %s: dead canopy interpolated from %d neighbours. "
        "Correction: [%.1f, %.1f] px (|%.1f| px).",
        record.plot_id, n_nb,
        mean_correction[0], mean_correction[1], magnitude,
    )
    return corrected_polygon, n_nb, magnitude


def apply_dead_canopy_extraction(
    record: DeadCanopyRecord,
    corrected_polygon_px: np.ndarray,
    reflectance_bands: dict[str, np.ndarray],
    camera_params,
    inset_distance_m: float,
    ndvi_threshold: float,
    n_neighbours: int,
    correction_magnitude_px: float,
    all_extraction_results: list,
) -> None:
    """Re-extract a dead plot using the interpolated polygon and update its result.

    Applies metric inset to the corrected polygon, rasterises, computes
    vegetation statistics, and updates the PlotExtractionResult in-place.
    The result is marked dead_canopy=True, position_interpolated=True.

    Parameters
    ----------
    record : DeadCanopyRecord
    corrected_polygon_px : np.ndarray (N, 2)
        Translated shapefile polygon from interpolate_dead_canopy().
    reflectance_bands : dict[str, np.ndarray]
    camera_params : CameraParams
    inset_distance_m : float
        Metric inset buffer [m] to apply before extraction.
    ndvi_threshold : float
    n_neighbours : int
    correction_magnitude_px : float
    all_extraction_results : list[PlotExtractionResult]
        Mutated in-place at record.result_index.
    """
    from .alignment_refine import inset_polygon_by_distance
    from .image_geo import rasterize_polygon_mask

    W = camera_params.image_width
    H = camera_params.image_height

    # Apply metric inset (same as live path)
    inset_px, inset_meta = inset_polygon_by_distance(
        polygon_px=corrected_polygon_px,
        polygon_area_m2=record.polygon_area_m2,
        inset_distance_m=inset_distance_m,
    )
    pixel_coords = inset_px

    plot_mask = rasterize_polygon_mask(pixel_coords, W, H)
    n_total = int(plot_mask.sum())
    if n_total == 0:
        logger.debug(
            "Plot %s dead canopy: zero pixels after interpolation — keeping original result.",
            record.plot_id,
        )
        return

    # Exclude NaN pixels
    valid_mask = plot_mask.copy()
    for arr in reflectance_bands.values():
        valid_mask &= ~np.isnan(arr)

    # NDVI vegetation mask
    _NIR, _RED = "NIR", "Red"
    if _NIR in reflectance_bands and _RED in reflectance_bands:
        nir = reflectance_bands[_NIR]
        red = reflectance_bands[_RED]
        denom = nir + red
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = np.where(denom != 0.0, (nir - red) / denom, np.nan)
        veg_mask = valid_mask & np.isfinite(ndvi) & (ndvi > ndvi_threshold)
    else:
        veg_mask = valid_mask

    n_vegetation = int(veg_mask.sum())
    veg_coverage = n_vegetation / max(n_total, 1)

    # Per-band statistics
    band_means: dict[str, float] = {}
    band_stds: dict[str, float] = {}
    band_medians: dict[str, float] = {}
    for band_name, arr in reflectance_bands.items():
        pixels = arr[veg_mask] if n_vegetation > 0 else arr[valid_mask]
        if pixels.size == 0:
            band_means[band_name] = float("nan")
            band_stds[band_name] = float("nan")
            band_medians[band_name] = float("nan")
        else:
            band_means[band_name] = float(np.nanmean(pixels))
            band_stds[band_name] = float(np.nanstd(pixels))
            band_medians[band_name] = float(np.nanmedian(pixels))

    # Crop bbox
    rows_in, cols_in = np.where(plot_mask)
    crop_bbox = (
        int(rows_in.min()), int(rows_in.max()) + 1,
        int(cols_in.min()), int(cols_in.max()) + 1,
    ) if rows_in.size > 0 else (0, 0, 0, 0)

    # Update the result in-place
    res = all_extraction_results[record.result_index]
    res.band_means = band_means
    res.band_stds = band_stds
    res.band_medians = band_medians
    res.n_total_pixels = n_total
    res.n_vegetation_pixels = n_vegetation
    res.vegetation_coverage = float(veg_coverage)
    res.crop_bbox = crop_bbox
    res.dead_canopy = True
    res.position_interpolated = True
    res.interp_n_neighbors = n_neighbours
    res.interp_correction_px = float(correction_magnitude_px)

    logger.debug(
        "Plot %s dead canopy re-extracted: veg_coverage=%.3f  n_veg=%d  correction=%.1fpx.",
        record.plot_id, veg_coverage, n_vegetation, correction_magnitude_px,
    )
