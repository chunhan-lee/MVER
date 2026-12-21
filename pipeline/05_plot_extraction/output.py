"""
05_plot_extraction/output.py
=============================
Step 5.4: Assemble plot-level reflectance outputs (Output A–D).

Output types
------------
- **Output A** — Representative plot crop images (4-band arrays).
- **Output B** — Representative image per-band reflectance statistics.
- **Output C** — All qualified images per-band reflectance with obs angle.
- **Output D** — Multi-angle cos-weighted average reflectance per plot.

Typical usage
-------------
    from pipeline.plot_extraction.output import (
        build_output_b_representative,
        build_output_c_all_captures,
        build_output_d_weighted_average,
    )

    df_b = build_output_b_representative(results, assignment_df)
    df_c = build_output_c_all_captures(results)
    df_d = build_output_d_weighted_average(results)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "build_output_b_representative",
    "build_output_c_all_captures",
    "build_output_d_weighted_average",
    "save_plot_crop_png",
]

# M3M band ordering for consistent column output
_BAND_ORDER = ["Green", "Red", "RedEdge", "NIR"]


# ---------------------------------------------------------------------------
# Output B — Representative reflectance
# ---------------------------------------------------------------------------


def build_output_b_representative(
    results: list,
    assignment_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build Output B: per-band reflectance stats from representative captures.

    Parameters
    ----------
    results : list[PlotExtractionResult]
        Extraction results for all (capture, plot) pairs.
    assignment_df : pd.DataFrame
        From ``select_representative_captures`` — one row per plot with
        ``plot_id`` and ``representative_capture_uuid``.

    Returns
    -------
    pd.DataFrame
        One row per plot, columns: plot_id, capture_uuid,
        {band}_mean, {band}_std, {band}_median,
        n_vegetation_pixels, vegetation_coverage.
    """
    # 建立 representative (plot_id, capture_uuid) 集合
    rep_set = set(
        zip(
            assignment_df["plot_id"].astype(str),
            assignment_df["representative_capture_uuid"].astype(str),
        )
    )

    rows: list[dict] = []
    for r in results:
        if (r.plot_id, r.capture_uuid) not in rep_set:
            continue
        row = _result_to_row(r)
        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("plot_id").reset_index(drop=True)

    logger.info("Output B: %d representative plot reflectance rows.", len(df))
    return df


# ---------------------------------------------------------------------------
# Output C — All-captures reflectance
# ---------------------------------------------------------------------------


def build_output_c_all_captures(
    results: list,
) -> pd.DataFrame:
    """Build Output C: per-band reflectance for all qualified captures.

    Parameters
    ----------
    results : list[PlotExtractionResult]
        Extraction results for all (capture, plot) pairs.

    Returns
    -------
    pd.DataFrame
        One row per (plot, capture) pair, columns: plot_id, capture_uuid,
        view_zenith_deg, {band}_mean, {band}_std,
        n_vegetation_pixels, vegetation_coverage.
    """
    rows = [_result_to_row(r) for r in results]
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(
            ["plot_id", "view_zenith_deg"],
        ).reset_index(drop=True)

    logger.info("Output C: %d total reflectance rows.", len(df))
    return df


# ---------------------------------------------------------------------------
# Output D — Multi-angle weighted average
# ---------------------------------------------------------------------------


def build_output_d_weighted_average(
    results: list,
    band_names: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Build Output D: cos(obs_angle)-weighted average reflectance per plot.

    Parameters
    ----------
    results : list[PlotExtractionResult]
        Extraction results for all (capture, plot) pairs.
    band_names : list[str] or None
        Band names to include. Defaults to ``_BAND_ORDER``.

    Returns
    -------
    pd.DataFrame
        One row per plot, columns: plot_id,
        {band}_weighted_mean, n_captures, mean_view_zenith_deg,
        total_vegetation_pixels.
    """
    if band_names is None:
        band_names = _BAND_ORDER

    # Group results by plot_id
    plot_groups: dict[str, list] = {}
    for r in results:
        plot_groups.setdefault(r.plot_id, []).append(r)

    rows: list[dict] = []
    for plot_id in sorted(plot_groups):
        group = plot_groups[plot_id]

        # cos(obs_angle) 加權
        angles = np.array([r.view_zenith_deg for r in group])
        weights = np.cos(np.radians(angles))
        weight_sum = weights.sum()

        if weight_sum <= 0:
            logger.warning("Plot '%s': zero weight sum — skipping.", plot_id)
            continue

        row: dict = {"plot_id": plot_id}

        for band in band_names:
            means = np.array([
                r.band_means.get(band, np.nan) for r in group
            ])
            valid = np.isfinite(means)
            if valid.any():
                w = weights[valid]
                row[f"{band}_weighted_mean"] = float(
                    np.average(means[valid], weights=w)
                )
            else:
                row[f"{band}_weighted_mean"] = np.nan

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

    logger.info(
        "Output D: %d plots with weighted-average reflectance.", len(df),
    )
    return df


# ---------------------------------------------------------------------------
# Output A helper — save crop to PNG (with polygon overlay)
# ---------------------------------------------------------------------------


def save_plot_crop_png(
    crop_data: dict,
    output_path: Path | str,
    rgb_bands: tuple[str, str, str] = ("NIR", "Red", "Green"),
    percentile_stretch: tuple[float, float] = (2.0, 98.0),
    mask_color: tuple[int, int, int] = (255, 0, 0),
    mask_thickness: int = 2,
) -> None:
    """Save a false-colour crop PNG with polygon overlay.

    The image covers a 1.5x expanded bounding rectangle of the original
    plot polygon, with the *scaled* extraction polygon drawn as a red
    outline.

    Parameters
    ----------
    crop_data : dict
        Output of ``extract_plot_crop()``.  Must contain:
        ``'crops'`` (band arrays), ``'mask_polygon_px'`` (Nx2 pixel
        coords relative to crop).
    output_path : Path or str
        Output PNG file path.
    rgb_bands : tuple[str, str, str]
        Band names for R, G, B channels (false colour).
    percentile_stretch : tuple[float, float]
        Percentile range for contrast stretching.
    mask_color : tuple[int, int, int]
        RGB colour for polygon outline (default: red).
    mask_thickness : int
        Line thickness for polygon outline [pixels].
    """
    import cv2

    crop_bands = crop_data["crops"]
    mask_px = crop_data["mask_polygon_px"]

    channels: list[np.ndarray] = []
    for band in rgb_bands:
        if band not in crop_bands:
            logger.warning("Band '%s' not in crop — using zeros.", band)
            h, w = next(iter(crop_bands.values())).shape
            channels.append(np.zeros((h, w), dtype=np.uint8))
            continue

        arr = crop_bands[band].copy()
        valid = np.isfinite(arr)

        if valid.any():
            lo = np.percentile(arr[valid], percentile_stretch[0])
            hi = np.percentile(arr[valid], percentile_stretch[1])
            if hi > lo:
                arr = np.clip((arr - lo) / (hi - lo), 0, 1)
            else:
                arr = np.zeros_like(arr)
        else:
            arr = np.zeros_like(arr)

        arr = np.where(valid, arr, 0)
        channels.append((arr * 255).astype(np.uint8))

    rgb = np.stack(channels, axis=-1)  # (H, W, 3) in R, G, B
    bgr = rgb[:, :, ::-1].copy()  # cv2 needs contiguous BGR

    # 繪製紅色 extraction polygon 邊緣
    valid_pts = mask_px[~np.isnan(mask_px).any(axis=1)]
    if len(valid_pts) >= 3:
        pts = np.round(valid_pts).astype(np.int32).reshape((-1, 1, 2))
        bgr_color = (mask_color[2], mask_color[1], mask_color[0])
        cv2.polylines(
            bgr, [pts], isClosed=True,
            color=bgr_color, thickness=mask_thickness,
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), bgr)
    logger.debug("Saved plot crop: %s", output_path)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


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


def _result_to_row(r) -> dict:
    """Convert a PlotExtractionResult to a flat dict for DataFrame."""
    row: dict = {
        "plot_id": r.plot_id,
        "capture_uuid": r.capture_uuid,
        "view_zenith_deg": r.view_zenith_deg,
        "view_azimuth_deg": r.view_azimuth_deg,
        "solar_zenith_deg": r.solar_zenith_deg,
        "solar_azimuth_deg": r.solar_azimuth_deg,
        "relative_azimuth_deg": r.relative_azimuth_deg,
    }

    for band in _BAND_ORDER:
        if band in r.band_means:
            row[f"{band}_mean"] = r.band_means[band]
            row[f"{band}_std"] = r.band_stds.get(band, np.nan)
            row[f"{band}_median"] = r.band_medians.get(band, np.nan)

    row["n_vegetation_pixels"] = r.n_vegetation_pixels
    row["vegetation_coverage"] = r.vegetation_coverage

    return row
