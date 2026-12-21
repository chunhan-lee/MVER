"""
04_plot_selection/spatial_match.py
==================================
Step 4.1: Compute spatial intersections between capture footprints and field plots.

For every (capture, plot) pair whose footprint overlap exceeds a configurable
coverage threshold, compute:

- **coverage_ratio** — fraction of the plot area covered by the footprint.
- **nadir_distance_m** — Euclidean distance from the camera nadir point to
  the plot centroid (metres, in the projected CRS).
- **view_zenith_deg** — off-nadir viewing angle from the camera to the
  plot centroid: ``arctan(nadir_distance / altitude_agl)`` in degrees.

Typical usage
-------------
    from pipeline.plot_selection.spatial_match import (
        load_plot_boundaries,
        compute_spatial_matches,
    )

    plots_gdf = load_plot_boundaries("data/shapefiles/dip_plots_c_2025_32632")
    matches   = compute_spatial_matches(captures_gdf, plots_gdf)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import geopandas as gpd
import numpy as np
import pandas as pd

from pipeline.geolocation.solar_position import compute_solar_angles

logger = logging.getLogger(__name__)

__all__ = [
    "load_plot_boundaries",
    "compute_spatial_matches",
]


# ---------------------------------------------------------------------------
# Load plot boundaries
# ---------------------------------------------------------------------------

def load_plot_boundaries(
    shapefile_path: Union[str, Path],
    epsg: int = 32632,
    plot_id_column: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """Read the field-plot boundary shapefile and ensure consistent CRS.

    Parameters
    ----------
    shapefile_path : str or Path
        Path to the shapefile **without extension**, or with ``.shp``.
        The function appends ``.shp`` if the path has no suffix.
    epsg : int
        Target CRS EPSG code (default 32632 = WGS 84 / UTM zone 32N).
    plot_id_column : str or None
        Name of the column to use as ``plot_id``.  If *None*, the function
        auto-detects the first column whose name contains "plot" or "id"
        (case-insensitive), falling back to the DataFrame index.

    Returns
    -------
    gpd.GeoDataFrame
        Columns: ``plot_id`` (str), ``geometry`` (Polygon), plus any
        original attributes.

    Raises
    ------
    FileNotFoundError
        If the shapefile does not exist.
    ValueError
        If *plot_id_column* is provided but not found in the shapefile.
    """
    path = Path(shapefile_path)
    if path.suffix.lower() != ".shp":
        # Append rather than with_suffix(): plot names like "plots_3.0" have a
        # spurious ".0" suffix that with_suffix() would eat.
        path = path.with_name(path.name + ".shp")
    if not path.exists():
        raise FileNotFoundError(f"Shapefile not found: {path}")

    plots_gdf = gpd.read_file(path)
    logger.info(
        "Loaded shapefile: %d plots, CRS=%s, columns=%s",
        len(plots_gdf), plots_gdf.crs, list(plots_gdf.columns),
    )

    # Reproject if needed
    if plots_gdf.crs is None:
        logger.warning("Shapefile has no CRS; assigning EPSG:%d", epsg)
        plots_gdf = plots_gdf.set_crs(epsg=epsg)
    elif plots_gdf.crs.to_epsg() != epsg:
        logger.info(
            "Reprojecting plots from EPSG:%s to EPSG:%d",
            plots_gdf.crs.to_epsg(), epsg,
        )
        plots_gdf = plots_gdf.to_crs(epsg=epsg)

    # Resolve plot_id column
    if plot_id_column is not None:
        if plot_id_column not in plots_gdf.columns:
            raise ValueError(
                f"Column '{plot_id_column}' not found in shapefile. "
                f"Available: {list(plots_gdf.columns)}"
            )
        plots_gdf = plots_gdf.rename(columns={plot_id_column: "plot_id"})
    elif "plot_id" not in plots_gdf.columns:
        # Auto-detect
        candidate = _auto_detect_plot_id_column(plots_gdf)
        if candidate is not None:
            logger.info("Auto-detected plot_id column: '%s'", candidate)
            plots_gdf = plots_gdf.rename(columns={candidate: "plot_id"})
        else:
            logger.warning(
                "No plot_id column found; using row index as plot_id."
            )
            plots_gdf["plot_id"] = [
                f"plot_{i:04d}" for i in range(len(plots_gdf))
            ]

    plots_gdf["plot_id"] = plots_gdf["plot_id"].astype(str)
    plots_gdf = _dedupe_plot_id(plots_gdf)

    logger.info(
        "Plot boundaries ready: %d plots, CRS=EPSG:%d",
        len(plots_gdf), epsg,
    )
    return plots_gdf


def _dedupe_plot_id(plots_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Rebuild ``plot_id`` from ROW/COL if the shapefile's own values collide.

    Seen on an external-validation shapefile where every row carried the same
    placeholder plot_id ("2100") — every downstream step (assignment output,
    QC, report plots, GeoPackage join) silently collapsed onto one id. The
    ML-canopy grid assignment already requires unique, reliable ROW/COL
    columns to function at all (see strategy4_image_lattice.py), so they are
    the natural fallback identity — this only needs to *detect* the collision
    and re-derive from data that's already trustworthy.
    """
    dup_mask = plots_gdf["plot_id"].duplicated(keep=False)
    if not dup_mask.any():
        return plots_gdf

    n_dup = int(dup_mask.sum())
    sample = plots_gdf.loc[dup_mask, "plot_id"].iloc[0]

    if "ROW" not in plots_gdf.columns or "COL" not in plots_gdf.columns:
        raise ValueError(
            f"Shapefile plot_id has {n_dup} duplicate value(s) (e.g. {sample!r}) "
            "and there are no ROW/COL columns to rebuild a unique id from. "
            "Fix the shapefile's plot_id attribute."
        )

    row_col = list(zip(plots_gdf["ROW"], plots_gdf["COL"]))
    if len(set(row_col)) != len(plots_gdf):
        raise ValueError(
            f"Shapefile plot_id has {n_dup} duplicate value(s) (e.g. {sample!r}) "
            "and (ROW, COL) is not unique either — cannot build a unique "
            "per-plot label. Fix the shapefile's plot_id/ROW/COL attributes."
        )

    logger.warning(
        "Shapefile plot_id has %d duplicate value(s) (e.g. %r used %d times) — "
        "rebuilding plot_id from the shapefile's own ROW/COL columns instead "
        "(e.g. 'R%dC%d').",
        n_dup, sample, n_dup, row_col[0][0], row_col[0][1],
    )
    plots_gdf = plots_gdf.copy()
    plots_gdf["plot_id"] = [f"R{r}C{c}" for r, c in row_col]
    return plots_gdf


# ---------------------------------------------------------------------------
# Spatial matching
# ---------------------------------------------------------------------------

def compute_spatial_matches(
    captures_gdf: gpd.GeoDataFrame,
    plots_gdf: gpd.GeoDataFrame,
    min_coverage_ratio: float = 0.80,
    altitude_col: str = "altitude_agl",
    rtk_flag_required: Optional[int] = 50,
) -> pd.DataFrame:
    """Compute capture-plot spatial matches with coverage and viewing geometry.

    For each plot, find all captures whose footprint intersects the plot,
    compute coverage ratio, and keep only those exceeding *min_coverage_ratio*.
    RTK quality filtering is applied when *rtk_flag_required* is set.

    Parameters
    ----------
    captures_gdf : gpd.GeoDataFrame
        Per-capture GeoDataFrame (from Step 3.2).  Required columns:
        ``CaptureUUID``, ``geometry`` (footprint polygon), ``altitude_agl``.
        Optional: ``RtkFlag``, ``center_lat``, ``center_lon``.
    plots_gdf : gpd.GeoDataFrame
        Plot boundary GeoDataFrame.  Required columns:
        ``plot_id``, ``geometry``.
    min_coverage_ratio : float
        Minimum fraction of the plot area that must be covered (0..1).
    altitude_col : str
        Column name for the flight altitude in *captures_gdf*.
    rtk_flag_required : int or None
        Required RTK flag value (50 = Fixed).  Captures without this flag
        are excluded.  Set to ``None`` to skip RTK filtering.

    Returns
    -------
    pd.DataFrame
        One row per qualified (capture, plot) pair, columns:

        - ``plot_id`` (str)
        - ``CaptureUUID`` (str)
        - ``coverage_ratio`` (float, 0..1)
        - ``nadir_distance_m`` (float, metres)
        - ``view_zenith_deg`` (float, degrees) -- view zenith angle
        - ``view_azimuth_deg`` (float, degrees) -- bearing from plot centroid
          to camera, 0=North clockwise
        - ``solar_zenith_deg``, ``solar_azimuth_deg`` (float, degrees)
        - ``relative_azimuth_deg`` (float, degrees, 0..180) -- |solar - view|
        - ``plot_area_m2`` (float)

        Sorted by (plot_id, nadir_distance_m ascending).
        Empty DataFrame if no matches found.

    Raises
    ------
    ValueError
        If required columns are missing from the input GeoDataFrames.
    """
    _validate_captures_gdf(captures_gdf, altitude_col)
    _validate_plots_gdf(plots_gdf)

    # RTK filter
    working_gdf = captures_gdf.copy()
    if rtk_flag_required is not None and "RtkFlag" in working_gdf.columns:
        n_before = len(working_gdf)
        working_gdf = working_gdf[
            working_gdf["RtkFlag"] == rtk_flag_required
        ].copy()
        n_dropped = n_before - len(working_gdf)
        if n_dropped > 0:
            logger.info(
                "RTK filter: dropped %d captures (RtkFlag != %d), %d remain.",
                n_dropped, rtk_flag_required, len(working_gdf),
            )

    if len(working_gdf) == 0 or len(plots_gdf) == 0:
        logger.warning("Empty input: %d captures, %d plots.", len(working_gdf), len(plots_gdf))
        return _empty_matches_df()

    # Pre-compute plot areas and centroids
    plot_areas = plots_gdf.geometry.area
    plot_centroids = plots_gdf.geometry.centroid

    # Spatial join (inner) to find intersecting pairs
    # Use overlay to get the intersection geometry directly
    matches: list[dict] = []
    solar_angle_cache: dict[str, tuple[float, float]] = {}

    for plot_idx in range(len(plots_gdf)):
        plot_row = plots_gdf.iloc[plot_idx]
        plot_geom = plot_row.geometry
        plot_id = plot_row["plot_id"]
        plot_area = plot_areas.iloc[plot_idx]
        centroid = plot_centroids.iloc[plot_idx]

        if plot_area <= 0:
            logger.warning("Plot '%s' has zero area — skipping.", plot_id)
            continue

        for cap_idx in range(len(working_gdf)):
            cap_row = working_gdf.iloc[cap_idx]
            cap_geom = cap_row.geometry

            if not cap_geom.intersects(plot_geom):
                continue

            # Coverage ratio
            intersection = cap_geom.intersection(plot_geom)
            coverage_ratio = intersection.area / plot_area

            if coverage_ratio < min_coverage_ratio:
                continue

            # Nadir distance (camera center to plot centroid)
            # FootprintResult stores center_e / center_n in the GeoDataFrame
            # as the centroid of the footprint geometry (camera nadir projected)
            cap_centroid = cap_geom.centroid
            nadir_distance_m = _euclidean_distance(
                cap_centroid.x, cap_centroid.y,
                centroid.x, centroid.y,
            )

            # Observation angle (view zenith)
            altitude = cap_row[altitude_col]
            obs_angle_deg = _compute_observation_angle(nadir_distance_m, altitude)

            # View azimuth: bearing from plot centroid to camera, 0=North CW
            view_azimuth_deg = _compute_bearing_deg(
                centroid.x, centroid.y, cap_centroid.x, cap_centroid.y,
            )

            # Solar position (cached per capture -- identical across plots)
            cap_uuid = cap_row["CaptureUUID"]
            if cap_uuid not in solar_angle_cache:
                solar_angle_cache[cap_uuid] = _compute_solar_angles_safe(cap_row)
            solar_zenith_deg, solar_azimuth_deg = solar_angle_cache[cap_uuid]

            relative_azimuth_deg = _fold_relative_azimuth(
                solar_azimuth_deg, view_azimuth_deg,
            )

            matches.append({
                "plot_id": plot_id,
                "CaptureUUID": cap_row["CaptureUUID"],
                "coverage_ratio": coverage_ratio,
                "nadir_distance_m": nadir_distance_m,
                "view_zenith_deg": obs_angle_deg,
                "view_azimuth_deg": view_azimuth_deg,
                "solar_zenith_deg": solar_zenith_deg,
                "solar_azimuth_deg": solar_azimuth_deg,
                "relative_azimuth_deg": relative_azimuth_deg,
                "plot_area_m2": plot_area,
            })

    if len(matches) == 0:
        logger.warning(
            "No qualified matches found (min_coverage=%.2f).", min_coverage_ratio,
        )
        return _empty_matches_df()

    df = pd.DataFrame(matches)
    df = df.sort_values(
        ["plot_id", "nadir_distance_m"], ascending=[True, True],
    ).reset_index(drop=True)

    # Summary statistics
    n_plots_matched = df["plot_id"].nunique()
    n_plots_total = plots_gdf["plot_id"].nunique()
    n_unmatched = n_plots_total - n_plots_matched

    logger.info(
        "Spatial match: %d qualified pairs, %d/%d plots matched "
        "(coverage >= %.0f%%), %d plots unmatched.",
        len(df), n_plots_matched, n_plots_total,
        min_coverage_ratio * 100, n_unmatched,
    )

    if n_unmatched > 0:
        matched_ids = set(df["plot_id"].unique())
        all_ids = set(plots_gdf["plot_id"].unique())
        unmatched = sorted(all_ids - matched_ids)
        logger.warning("Unmatched plots: %s", unmatched[:20])

    return df


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _auto_detect_plot_id_column(gdf: gpd.GeoDataFrame) -> Optional[str]:
    """Try to find a suitable plot ID column by name heuristics."""
    candidates = [c for c in gdf.columns if c.lower() != "geometry"]
    # Priority 1: exact or near-exact matches
    for pattern in ["plot_id", "plotid", "plot_no", "plotno", "plot"]:
        for col in candidates:
            if col.lower() == pattern:
                return col
    # Priority 2: contains 'id' or 'plot'
    for col in candidates:
        lower = col.lower()
        if "plot" in lower or "id" in lower:
            return col
    # Priority 3: first string-like column
    for col in candidates:
        if gdf[col].dtype == object:
            return col
    return None


def _validate_captures_gdf(
    gdf: gpd.GeoDataFrame,
    altitude_col: str,
) -> None:
    """Ensure required columns exist in the captures GeoDataFrame."""
    required = {"CaptureUUID", "geometry", altitude_col}
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(
            f"captures_gdf missing required columns: {missing}"
        )


def _validate_plots_gdf(gdf: gpd.GeoDataFrame) -> None:
    """Ensure required columns exist in the plots GeoDataFrame."""
    required = {"plot_id", "geometry"}
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(
            f"plots_gdf missing required columns: {missing}"
        )


def _euclidean_distance(
    x1: float, y1: float,
    x2: float, y2: float,
) -> float:
    """Euclidean distance between two 2D points."""
    return float(np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2))


def _compute_observation_angle(
    nadir_distance_m: float,
    altitude_agl: float,
) -> float:
    """Off-nadir observation angle from camera to a ground target.

    Parameters
    ----------
    nadir_distance_m : float
        Horizontal distance from camera nadir to target [m].
    altitude_agl : float
        Camera altitude above ground level [m].

    Returns
    -------
    float
        Observation angle [degrees].  0 = directly below camera.
    """
    if altitude_agl <= 0:
        return 90.0
    return float(np.degrees(np.arctan(nadir_distance_m / altitude_agl)))


def _compute_bearing_deg(
    from_e: float, from_n: float,
    to_e: float, to_n: float,
) -> float:
    """Compass bearing (0=North, clockwise) from one point to another.

    Parameters
    ----------
    from_e, from_n : float
        Origin point easting/northing [m], projected CRS.
    to_e, to_n : float
        Target point easting/northing [m], projected CRS.

    Returns
    -------
    float
        Bearing in degrees, [0, 360).
    """
    bearing = np.degrees(np.arctan2(to_e - from_e, to_n - from_n)) % 360.0
    return float(bearing) if bearing < 360.0 else 0.0  # guard fp rounding to exactly 360.0


def _compute_solar_angles_safe(cap_row: pd.Series) -> tuple[float, float]:
    """Compute solar (zenith, azimuth) for a capture row; NaN on missing data."""
    lat = cap_row.get("center_lat")
    lon = cap_row.get("center_lon")
    utc_iso = cap_row.get("UTCAtExposure")
    if lat is None or lon is None or utc_iso is None or pd.isna(utc_iso):
        return float("nan"), float("nan")
    try:
        return compute_solar_angles(float(lat), float(lon), str(utc_iso))
    except (ValueError, TypeError) as exc:
        logger.warning("Solar angle computation failed: %s", exc)
        return float("nan"), float("nan")


def _fold_relative_azimuth(solar_azimuth_deg: float, view_azimuth_deg: float) -> float:
    """Relative azimuth between sun and sensor, folded to [0, 180] degrees."""
    if np.isnan(solar_azimuth_deg) or np.isnan(view_azimuth_deg):
        return float("nan")
    diff = abs(solar_azimuth_deg - view_azimuth_deg) % 360
    return float(diff if diff <= 180 else 360 - diff)


def _empty_matches_df() -> pd.DataFrame:
    """Return an empty DataFrame with the standard matches schema."""
    return pd.DataFrame(columns=[
        "plot_id", "CaptureUUID", "coverage_ratio",
        "nadir_distance_m", "view_zenith_deg",
        "view_azimuth_deg", "solar_zenith_deg", "solar_azimuth_deg",
        "relative_azimuth_deg", "plot_area_m2",
    ])
