"""
06_vi_calculation/aggregator.py
================================
Step 6.2 + 6.3: Plot-level vegetation-index and reflectance aggregation.

Computes per-plot statistics (mean, median, std, pixel_count,
vegetation_coverage) for every requested VI **and** the four raw
reflectance bands, producing tidy DataFrames ready for CSV export.

Three output levels are supported (mirroring Step 5 Output B/C/D):

- **VI Output B** — Representative-capture VI stats per plot.
- **VI Output C** — All-captures VI stats per (plot, capture) pair.
- **VI Output D** — cos(obs_angle)-weighted VI average per plot.

Typical usage
-------------
    from pipeline.vi_calculation.aggregator import (
        compute_vi_for_plot_pixels,
        build_vi_output_b,
        build_vi_output_c,
        build_vi_output_d,
    )

    vi_results = compute_vi_for_plot_pixels(
        band_pixels={"Green": g, "Red": r, "RedEdge": re, "NIR": n},
        vi_names=["NDVI", "GNDVI", "EVI2"],
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .indices import compute_all_vi

logger = logging.getLogger(__name__)

__all__ = [
    "PlotVIResult",
    "compute_vi_for_plot_pixels",
    "aggregate_vi_stats",
    "build_vi_output_b",
    "build_vi_output_c",
    "build_vi_output_d",
]

# M3M band ordering
_BAND_ORDER = ["Green", "Red", "RedEdge", "NIR"]

# Mapping from config band names to function argument names
_BAND_ARG_MAP = {
    "Green": "green",
    "Red": "red",
    "RedEdge": "red_edge",
    "NIR": "nir",
}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class PlotVIResult:
    """VI computation results for one (capture, plot) pair.

    Attributes
    ----------
    plot_id : str
        Field plot identifier.
    capture_uuid : str
        Capture identifier.
    view_zenith_deg : float
        Off-nadir observation angle [deg] (view zenith angle).
    view_azimuth_deg : float
        Bearing from plot centroid to camera, 0=North clockwise [deg].
    solar_zenith_deg : float
        Solar zenith angle at capture time [deg].
    solar_azimuth_deg : float
        Solar azimuth angle at capture time, 0=North clockwise [deg].
    relative_azimuth_deg : float
        Relative sun-sensor azimuth, folded to [0, 180] [deg].
    vi_means : dict[str, float]
        Mean VI value per index (vegetation pixels).
    vi_medians : dict[str, float]
        Median VI value per index.
    vi_stds : dict[str, float]
        Standard deviation per index.
    band_means : dict[str, float]
        Mean reflectance per band (vegetation pixels).
    band_medians : dict[str, float]
        Median reflectance per band.
    band_stds : dict[str, float]
        Std reflectance per band.
    n_vegetation_pixels : int
        Number of valid vegetation pixels used in the computation.
    vegetation_coverage : float
        Fraction of plot pixels classified as vegetation.
    """

    plot_id: str
    capture_uuid: str
    view_zenith_deg: float
    view_azimuth_deg: float = float("nan")
    solar_zenith_deg: float = float("nan")
    solar_azimuth_deg: float = float("nan")
    relative_azimuth_deg: float = float("nan")
    vi_means: dict[str, float] = field(default_factory=dict)
    vi_medians: dict[str, float] = field(default_factory=dict)
    vi_stds: dict[str, float] = field(default_factory=dict)
    band_means: dict[str, float] = field(default_factory=dict)
    band_medians: dict[str, float] = field(default_factory=dict)
    band_stds: dict[str, float] = field(default_factory=dict)
    n_vegetation_pixels: int = 0
    vegetation_coverage: float = 0.0


# ---------------------------------------------------------------------------
# Pixel-level VI computation
# ---------------------------------------------------------------------------


def compute_vi_for_plot_pixels(
    band_pixels: dict[str, np.ndarray],
    vi_names: list[str],
    vegetation_mask: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Compute vegetation indices for extracted plot pixels.

    Parameters
    ----------
    band_pixels : dict[str, np.ndarray]
        Reflectance arrays ``{band_name: 1-D or 2-D array}``.
        Must include Green, Red, RedEdge, NIR.
    vi_names : list[str]
        VI names to compute (case-insensitive).
    vegetation_mask : np.ndarray or None
        Boolean mask — if provided, non-vegetation pixels are set to NaN
        in the result arrays.

    Returns
    -------
    dict[str, np.ndarray]
        ``{VI_NAME: array}`` for each successfully computed VI.
    """
    kwargs = {}
    for band, arg in _BAND_ARG_MAP.items():
        if band not in band_pixels:
            logger.warning("Missing band '%s' — VI computation may fail.", band)
            continue
        arr = band_pixels[band].astype(np.float32, copy=False)
        kwargs[arg] = arr

    # Ensure all 4 band args are present; fill missing with NaN arrays
    if kwargs:
        ref_shape = next(iter(kwargs.values())).shape
    else:
        return {}

    for arg in _BAND_ARG_MAP.values():
        if arg not in kwargs:
            kwargs[arg] = np.full(ref_shape, np.nan, dtype=np.float32)

    vi_arrays = compute_all_vi(vi_names, **kwargs)

    # Apply vegetation mask if provided
    if vegetation_mask is not None:
        for vi_name, arr in vi_arrays.items():
            vi_arrays[vi_name] = np.where(vegetation_mask, arr, np.nan)

    return vi_arrays


# ---------------------------------------------------------------------------
# Statistics aggregation
# ---------------------------------------------------------------------------


def aggregate_vi_stats(
    vi_arrays: dict[str, np.ndarray],
    band_pixels: dict[str, np.ndarray],
    vegetation_mask: Optional[np.ndarray] = None,
    plot_id: str = "",
    capture_uuid: str = "",
    view_zenith_deg: float = 0.0,
    view_azimuth_deg: float = float("nan"),
    solar_zenith_deg: float = float("nan"),
    solar_azimuth_deg: float = float("nan"),
    relative_azimuth_deg: float = float("nan"),
) -> PlotVIResult:
    """Aggregate pixel-level VI and reflectance values into plot statistics.

    Parameters
    ----------
    vi_arrays : dict[str, np.ndarray]
        Output of ``compute_vi_for_plot_pixels()``.
    band_pixels : dict[str, np.ndarray]
        Reflectance arrays for the four bands.
    vegetation_mask : np.ndarray or None
        If provided, only vegetation pixels contribute to band stats.
    plot_id, capture_uuid : str
        Identifiers for the result.
    view_zenith_deg : float
        Observation angle [deg].
    view_azimuth_deg, solar_zenith_deg, solar_azimuth_deg, relative_azimuth_deg : float
        BRDF viewing/illumination geometry [deg]. See ``PlotVIResult``.

    Returns
    -------
    PlotVIResult
        Aggregated statistics.
    """
    vi_means: dict[str, float] = {}
    vi_medians: dict[str, float] = {}
    vi_stds: dict[str, float] = {}

    for vi_name, arr in vi_arrays.items():
        valid = arr[np.isfinite(arr)]
        if len(valid) > 0:
            vi_means[vi_name] = float(np.mean(valid))
            vi_medians[vi_name] = float(np.median(valid))
            vi_stds[vi_name] = float(np.std(valid))
        else:
            vi_means[vi_name] = np.nan
            vi_medians[vi_name] = np.nan
            vi_stds[vi_name] = np.nan

    # Band-level reflectance stats
    band_means: dict[str, float] = {}
    band_medians: dict[str, float] = {}
    band_stds: dict[str, float] = {}

    for band in _BAND_ORDER:
        if band not in band_pixels:
            continue
        arr = band_pixels[band].astype(np.float32, copy=False)
        if vegetation_mask is not None:
            arr = np.where(vegetation_mask, arr, np.nan)
        valid = arr[np.isfinite(arr)]
        if len(valid) > 0:
            band_means[band] = float(np.mean(valid))
            band_medians[band] = float(np.median(valid))
            band_stds[band] = float(np.std(valid))
        else:
            band_means[band] = np.nan
            band_medians[band] = np.nan
            band_stds[band] = np.nan

    # Pixel counts
    if vegetation_mask is not None:
        n_veg = int(np.sum(vegetation_mask))
        n_total = int(vegetation_mask.size)
        veg_cov = n_veg / n_total if n_total > 0 else 0.0
    else:
        # All pixels are used
        sample_arr = next(iter(vi_arrays.values()), np.array([]))
        n_veg = int(np.sum(np.isfinite(sample_arr)))
        n_total = int(sample_arr.size) if sample_arr.size > 0 else 0
        veg_cov = n_veg / n_total if n_total > 0 else 0.0

    return PlotVIResult(
        plot_id=plot_id,
        capture_uuid=capture_uuid,
        view_zenith_deg=view_zenith_deg,
        view_azimuth_deg=view_azimuth_deg,
        solar_zenith_deg=solar_zenith_deg,
        solar_azimuth_deg=solar_azimuth_deg,
        relative_azimuth_deg=relative_azimuth_deg,
        vi_means=vi_means,
        vi_medians=vi_medians,
        vi_stds=vi_stds,
        band_means=band_means,
        band_medians=band_medians,
        band_stds=band_stds,
        n_vegetation_pixels=n_veg,
        vegetation_coverage=veg_cov,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _result_to_row(r: PlotVIResult) -> dict:
    """Convert a PlotVIResult to a flat dict for DataFrame construction."""
    row: dict = {
        "plot_id": r.plot_id,
        "capture_uuid": r.capture_uuid,
        "view_zenith_deg": r.view_zenith_deg,
        "view_azimuth_deg": r.view_azimuth_deg,
        "solar_zenith_deg": r.solar_zenith_deg,
        "solar_azimuth_deg": r.solar_azimuth_deg,
        "relative_azimuth_deg": r.relative_azimuth_deg,
    }

    # Band reflectance columns
    for band in _BAND_ORDER:
        if band in r.band_means:
            row[f"{band}_mean"] = r.band_means[band]
            row[f"{band}_std"] = r.band_stds.get(band, np.nan)
            row[f"{band}_median"] = r.band_medians.get(band, np.nan)

    # VI columns
    for vi_name in sorted(r.vi_means.keys()):
        row[f"{vi_name}_mean"] = r.vi_means[vi_name]
        row[f"{vi_name}_std"] = r.vi_stds.get(vi_name, np.nan)
        row[f"{vi_name}_median"] = r.vi_medians.get(vi_name, np.nan)

    row["n_vegetation_pixels"] = r.n_vegetation_pixels
    row["vegetation_coverage"] = r.vegetation_coverage

    return row


# ---------------------------------------------------------------------------
# Output B — Representative-capture VI per plot
# ---------------------------------------------------------------------------


def build_vi_output_b(
    vi_results: list[PlotVIResult],
    assignment_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build VI Output B: representative-capture VI stats per plot.

    Parameters
    ----------
    vi_results : list[PlotVIResult]
        VI computation results for all (capture, plot) pairs.
    assignment_df : pd.DataFrame
        From ``select_representative_captures``.  Columns:
        ``plot_id``, ``representative_capture_uuid``.

    Returns
    -------
    pd.DataFrame
        One row per plot with band + VI statistics.
    """
    rep_set = set(
        zip(
            assignment_df["plot_id"].astype(str),
            assignment_df["representative_capture_uuid"].astype(str),
        )
    )

    rows = [
        _result_to_row(r)
        for r in vi_results
        if (r.plot_id, r.capture_uuid) in rep_set
    ]

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("plot_id").reset_index(drop=True)

    logger.info("VI Output B: %d representative plot rows.", len(df))
    return df


# ---------------------------------------------------------------------------
# Output C — All-captures VI
# ---------------------------------------------------------------------------


def build_vi_output_c(
    vi_results: list[PlotVIResult],
) -> pd.DataFrame:
    """Build VI Output C: per-band + VI stats for all qualified captures.

    Parameters
    ----------
    vi_results : list[PlotVIResult]
        VI computation results for all (capture, plot) pairs.

    Returns
    -------
    pd.DataFrame
        One row per (plot, capture) pair, sorted by plot_id and obs angle.
    """
    rows = [_result_to_row(r) for r in vi_results]

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(
            ["plot_id", "view_zenith_deg"],
        ).reset_index(drop=True)

    logger.info("VI Output C: %d total rows.", len(df))
    return df


# ---------------------------------------------------------------------------
# Output D — cos-weighted average VI per plot
# ---------------------------------------------------------------------------


def build_vi_output_d(
    vi_results: list[PlotVIResult],
    vi_names: Optional[list[str]] = None,
    band_names: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Build VI Output D: cos(obs_angle)-weighted average per plot.

    Parameters
    ----------
    vi_results : list[PlotVIResult]
        VI results for all (capture, plot) pairs.
    vi_names : list[str] or None
        VI names to include.  Defaults to all present in results.
    band_names : list[str] or None
        Band names to include.  Defaults to ``_BAND_ORDER``.

    Returns
    -------
    pd.DataFrame
        One row per plot with weighted-average band + VI values.
    """
    if band_names is None:
        band_names = _BAND_ORDER

    # Discover all VI names from results if not specified
    if vi_names is None:
        vi_name_set: set[str] = set()
        for r in vi_results:
            vi_name_set.update(r.vi_means.keys())
        vi_names = sorted(vi_name_set)

    # Group by plot_id
    plot_groups: dict[str, list[PlotVIResult]] = {}
    for r in vi_results:
        plot_groups.setdefault(r.plot_id, []).append(r)

    rows: list[dict] = []
    for plot_id in sorted(plot_groups):
        group = plot_groups[plot_id]

        angles = np.array([r.view_zenith_deg for r in group])
        weights = np.cos(np.radians(angles))
        weight_sum = weights.sum()

        if weight_sum <= 0:
            logger.warning("Plot '%s': zero weight sum — skipping.", plot_id)
            continue

        row: dict = {"plot_id": plot_id}

        # Weighted band means
        for band in band_names:
            means = np.array([
                r.band_means.get(band, np.nan) for r in group
            ])
            valid = np.isfinite(means)
            if valid.any():
                row[f"{band}_weighted_mean"] = float(
                    np.average(means[valid], weights=weights[valid]),
                )
            else:
                row[f"{band}_weighted_mean"] = np.nan

        # Weighted VI means. Internal vi_means dict is keyed by VI name
        # in upper case (compute_all_vi normalises via name.upper()); the
        # incoming vi_names list from config can be mixed case (e.g.
        # "CIGreen"), so look up case-insensitively.
        for vi_name in vi_names:
            key = vi_name if vi_name in group[0].vi_means else vi_name.upper()
            means = np.array([
                r.vi_means.get(key, np.nan) for r in group
            ])
            valid = np.isfinite(means)
            if valid.any():
                row[f"{vi_name}_weighted_mean"] = float(
                    np.average(means[valid], weights=weights[valid]),
                )
            else:
                row[f"{vi_name}_weighted_mean"] = np.nan

        row["n_captures"] = len(group)
        row["mean_view_zenith_deg"] = float(angles.mean())
        row["mean_view_azimuth_deg"] = _circular_mean_deg(
            [r.view_azimuth_deg for r in group]
        )
        row["mean_solar_zenith_deg"] = _nanmean(
            [r.solar_zenith_deg for r in group]
        )
        row["mean_solar_azimuth_deg"] = _circular_mean_deg(
            [r.solar_azimuth_deg for r in group]
        )
        row["mean_relative_azimuth_deg"] = _nanmean(
            [r.relative_azimuth_deg for r in group]
        )
        row["total_vegetation_pixels"] = sum(
            r.n_vegetation_pixels for r in group
        )

        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("plot_id").reset_index(drop=True)

    logger.info("VI Output D: %d plots with weighted-average VI.", len(df))
    return df


def _nanmean(values: list[float]) -> float:
    """Mean ignoring NaN; NaN if no finite values."""
    arr = np.asarray(values, dtype=float)
    valid = arr[np.isfinite(arr)]
    return float(valid.mean()) if valid.size > 0 else np.nan


def _circular_mean_deg(angles_deg: list[float]) -> float:
    """Circular mean of compass-bearing angles [deg, 0-360), NaN-safe."""
    arr = np.radians(np.asarray(angles_deg, dtype=float))
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.nan
    mean_angle = np.arctan2(np.sin(valid).mean(), np.cos(valid).mean())
    deg = np.degrees(mean_angle) % 360.0
    return float(deg) if deg < 360.0 else 0.0  # guard fp rounding to exactly 360.0
