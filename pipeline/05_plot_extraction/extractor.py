"""
05_plot_extraction/extractor.py
================================
Step 5.2 + 5.3: Plot-level pixel extraction with vegetation masking.

Uses centroid-based polygon scaling (``shapely.affinity.scale``) to shrink
the plot polygon before projection, which is more robust to small
projection / GPS rotation errors than metric ``polygon.buffer()``.

Optionally applies CV-based alignment refinement (``alignment_refine``)
to correct minor rotation and translation offsets between the projected
polygon and the actual crop visible in the image.

For each (capture, plot) pair, this module:
1. Scales the polygon around its centroid (default 80 %).
2. Projects the scaled polygon to image pixel coordinates.
3. *(Optional)* Refines alignment via vegetation contour analysis.
4. Rasterizes the polygon into a plot mask.
5. Computes NDVI and applies a vegetation threshold.
6. Extracts per-band reflectance statistics for vegetation pixels.

Typical usage
-------------
    from pipeline.plot_extraction.extractor import (
        extract_plot_reflectance, extract_plots_for_capture,
    )

    result = extract_plot_reflectance(
        reflectance_bands={"Green": g, "Red": r, "RedEdge": re, "NIR": nir},
        plot_polygon=polygon,
        camera_params=params,
        scale_factor=0.8,
        enable_refine=True,
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import affinity
from shapely.geometry import Polygon

from .alignment_refine import refine_projected_polygon
from .alignment_refine import lock_polygon_to_canopy_from_ndvi
from .alignment_refine import inset_polygon_by_distance
from .image_geo import (
    CameraParams,
    project_polygon_to_pixels,
    rasterize_polygon_mask,
)

logger = logging.getLogger(__name__)

__all__ = [
    "PlotExtractionResult",
    "scale_polygon_by_centroid",
    "extract_plot_reflectance",
    "extract_plots_for_capture",
    "extract_plot_crop",
]

# Band names used for NDVI computation
_NIR_BAND = "NIR"
_RED_BAND = "Red"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class PlotExtractionResult:
    """Extraction result for one (capture, plot) pair.

    Attributes
    ----------
    plot_id : str
        Field plot identifier.
    capture_uuid : str
        Capture identifier.
    view_zenith_deg : float
        Off-nadir observation angle from camera to plot centroid [deg]
        (view zenith angle).
    view_azimuth_deg : float
        Bearing from plot centroid to camera, 0=North clockwise [deg].
    solar_zenith_deg : float
        Solar zenith angle at capture time [deg].
    solar_azimuth_deg : float
        Solar azimuth angle at capture time, 0=North clockwise [deg].
    relative_azimuth_deg : float
        Relative sun-sensor azimuth, folded to [0, 180] [deg].
    band_means : dict[str, float]
        Mean reflectance per band (vegetation pixels only).
    band_stds : dict[str, float]
        Standard deviation of reflectance per band.
    band_medians : dict[str, float]
        Median reflectance per band.
    n_total_pixels : int
        Total pixels within the plot mask (before vegetation filter).
    n_vegetation_pixels : int
        Pixels passing the NDVI vegetation threshold.
    vegetation_coverage : float
        Fraction of plot pixels classified as vegetation (0..1).
    crop_bbox : tuple[int, int, int, int]
        Bounding box ``(row_min, row_max, col_min, col_max)`` for plot crop.
    refine_meta : dict | None
        Alignment-refinement metadata (``None`` when refinement disabled).
    """

    plot_id: str
    capture_uuid: str
    view_zenith_deg: float
    view_azimuth_deg: float = float("nan")
    solar_zenith_deg: float = float("nan")
    solar_azimuth_deg: float = float("nan")
    relative_azimuth_deg: float = float("nan")
    band_means: dict[str, float] = field(default_factory=dict)
    band_stds: dict[str, float] = field(default_factory=dict)
    band_medians: dict[str, float] = field(default_factory=dict)
    n_total_pixels: int = 0
    n_vegetation_pixels: int = 0
    vegetation_coverage: float = 0.0
    crop_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    refine_meta: dict | None = None
    # Dead canopy fields (set when plant mortality is detected)
    dead_canopy: bool = False
    position_interpolated: bool = False
    interp_n_neighbors: int = 0
    interp_correction_px: float = 0.0


# ---------------------------------------------------------------------------
# NDVI + vegetation masking
# ---------------------------------------------------------------------------


def _compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Compute NDVI from NIR and Red reflectance arrays.

    Division by zero produces NaN.
    """
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(denom != 0.0, (nir - red) / denom, np.nan)
    return ndvi.astype(np.float32)


def _create_vegetation_mask(
    ndvi: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Boolean mask: True where NDVI > threshold and finite."""
    return np.isfinite(ndvi) & (ndvi > threshold)


# ---------------------------------------------------------------------------
# Polygon helper
# ---------------------------------------------------------------------------


def scale_polygon_by_centroid(
    polygon: Polygon,
    factor: float = 0.8,
) -> Polygon:
    """Scale a polygon around its centroid.

    Parameters
    ----------
    polygon : Polygon
        Input polygon in projected CRS.
    factor : float
        Scale factor.  0.8 = shrink to 80 % of the original extent.

    Returns
    -------
    Polygon
        Scaled polygon with the same centroid.
    """
    return affinity.scale(polygon, xfact=factor, yfact=factor, origin="centroid")


# ---------------------------------------------------------------------------
# Single-plot extraction
# ---------------------------------------------------------------------------


def extract_plot_reflectance(
    reflectance_bands: dict[str, np.ndarray],
    plot_polygon: Polygon,
    camera_params: CameraParams,
    plot_id: str = "",
    capture_uuid: str = "",
    view_zenith_deg: float = 0.0,
    view_azimuth_deg: float = float("nan"),
    solar_zenith_deg: float = float("nan"),
    solar_azimuth_deg: float = float("nan"),
    relative_azimuth_deg: float = float("nan"),
    scale_factor: float = 0.8,
    ndvi_threshold: float = 0.20,
    min_vegetation_coverage: float = 0.30,
    enable_refine: bool = True,
    enable_boundary_correction: bool = False,
    boundary_inset_m: float = 0.25,
    enable_canopy_lock: bool = False,
    enable_rigid_refine_when_canopy_off: bool = True,
    canopy_inset_m: float | None = None,
    enable_sam2_canopy_lock: bool = False,
    sam2_config: "SAM2CanopyConfig | None" = None,
) -> Optional[PlotExtractionResult]:
    """Extract vegetation pixel reflectance from one capture for one plot.

    Parameters
    ----------
    reflectance_bands : dict[str, np.ndarray]
        Calibrated reflectance images ``{band_name: (H, W) float32}``.
        Must include at least 'NIR' and 'Red' for NDVI computation.
    plot_polygon : Polygon
        Plot boundary in the same projected CRS as *camera_params*.
    camera_params : CameraParams
        Camera position, orientation, and intrinsics.
    plot_id : str
        Plot identifier for logging and result.
    capture_uuid : str
        Capture identifier for logging and result.
    view_zenith_deg : float
        Pre-computed observation angle [deg].
    scale_factor : float
        Polygon shrink factor around centroid (0.8 = 80 %).
    ndvi_threshold : float
        NDVI threshold for vegetation classification.
    min_vegetation_coverage : float
        Minimum vegetation fraction; log WARNING if below this.
    enable_refine : bool
        When True, apply CV-based alignment refinement to correct
        minor rotation / translation from GPS inaccuracy.
    enable_boundary_correction : bool
        When True, use NDVI canopy contour to estimate a corrected
        four-corner plot boundary.
    boundary_inset_m : float
        Inward inset distance [m] applied to the corrected boundary.
    enable_canopy_lock : bool
        When True, aggressively lock extraction polygon to false-color canopy
        component. Shapefile is used as location/area prior only.
    enable_rigid_refine_when_canopy_off : bool
        When canopy lock is disabled, apply rigid visual refine
        (rotation + translation) before inset.
    canopy_inset_m : float | None
        Inward inset distance [m] for canopy-lock polygon. If None,
        falls back to ``boundary_inset_m``.

    Returns
    -------
    PlotExtractionResult or None
        None if the scaled polygon is empty or has zero plot pixels.
    """
    # 步驟 1: 以中心點為基準內縮
    scaled = scale_polygon_by_centroid(plot_polygon, scale_factor)
    if scaled.is_empty or scaled.area <= 0:
        logger.warning(
            "Plot '%s': empty after scale (factor=%.2f) — skipping.",
            plot_id, scale_factor,
        )
        return None

    # 步驟 2: 投影至影像像素座標
    pixel_coords = project_polygon_to_pixels(scaled, camera_params)

    # 步驟 2.5: CV-based alignment refinement
    rigid_refine_meta: dict | None = None
    should_run_rigid_refine = (
        enable_refine and (enable_canopy_lock or enable_rigid_refine_when_canopy_off)
    )
    if should_run_rigid_refine:
        pixel_coords, rigid_refine_meta = refine_projected_polygon(
            reflectance_bands=reflectance_bands,
            polygon_px=pixel_coords,
            ndvi_threshold=ndvi_threshold,
        )

    boundary_meta: dict | None = None
    canopy_meta: dict | None = None
    if canopy_inset_m is None:
        canopy_inset_m = boundary_inset_m

    sam2_meta: dict | None = None
    canopy_applied = False
    if enable_sam2_canopy_lock:
        from .sam2_canopy import lock_polygon_to_canopy_sam2, SAM2CanopyConfig
        _cfg = sam2_config or SAM2CanopyConfig()
        pixel_coords, sam2_meta = lock_polygon_to_canopy_sam2(
            reflectance_bands=reflectance_bands,
            polygon_px=pixel_coords,
            polygon_area_m2=float(scaled.area),
            inset_distance_m=canopy_inset_m,
            config=_cfg,
        )
        if sam2_meta.get("applied", False):
            canopy_meta = sam2_meta
            canopy_applied = True

    if not canopy_applied and enable_canopy_lock:
        pixel_coords, canopy_meta = lock_polygon_to_canopy_from_ndvi(
            reflectance_bands=reflectance_bands,
            polygon_px=pixel_coords,
            polygon_area_m2=float(scaled.area),
            inset_distance_m=canopy_inset_m,
            ndvi_threshold=ndvi_threshold,
            detection_source="false_color",
        )
        canopy_applied = bool(canopy_meta and canopy_meta.get("applied", False))
        if not canopy_applied:
            pixel_coords, inset_meta = inset_polygon_by_distance(
                polygon_px=pixel_coords,
                polygon_area_m2=float(scaled.area),
                inset_distance_m=canopy_inset_m,
            )
            boundary_meta = {
                "applied": True,
                "reason": "fallback old refine (reproject + micro-rotation + inset)",
                "inset_meta": inset_meta,
            }
    else:
        pixel_coords, inset_meta = inset_polygon_by_distance(
            polygon_px=pixel_coords,
            polygon_area_m2=float(scaled.area),
            inset_distance_m=boundary_inset_m,
        )
        boundary_meta = {
            "applied": True,
            "reason": (
                "direct inset after rigid refine"
                if should_run_rigid_refine
                else "direct inset from projected shapefile (rigid refine disabled)"
            ),
            "inset_meta": inset_meta,
        }

    refine_meta: dict | None = None
    if (
        rigid_refine_meta is not None
        or boundary_meta is not None
        or canopy_meta is not None
        or sam2_meta is not None
    ):
        refine_meta = {
            "rigid_refine": rigid_refine_meta,
            "boundary_correction": boundary_meta,
            "canopy_lock": canopy_meta,
            "sam2_lock": sam2_meta,
        }

    # 步驟 3: 建立 plot mask
    W = camera_params.image_width
    H = camera_params.image_height
    plot_mask = rasterize_polygon_mask(pixel_coords, W, H)

    n_total = int(plot_mask.sum())
    if n_total == 0:
        logger.warning(
            "Plot '%s': zero pixels in mask (scaled polygon outside image).",
            plot_id,
        )
        return None

    # 計算 bounding box
    rows_in, cols_in = np.where(plot_mask)
    crop_bbox = (
        int(rows_in.min()), int(rows_in.max()) + 1,
        int(cols_in.min()), int(cols_in.max()) + 1,
    )

    # 步驟 4: 排除 NaN 像素
    valid_mask = plot_mask.copy()
    for band_img in reflectance_bands.values():
        valid_mask &= ~np.isnan(band_img)

    # 步驟 5: 植被遮罩（NDVI）
    if _NIR_BAND in reflectance_bands and _RED_BAND in reflectance_bands:
        ndvi = _compute_ndvi(
            reflectance_bands[_NIR_BAND],
            reflectance_bands[_RED_BAND],
        )
        veg_mask = valid_mask & _create_vegetation_mask(ndvi, ndvi_threshold)
    else:
        logger.warning(
            "Plot '%s': NIR/Red bands not found, skipping NDVI mask.", plot_id,
        )
        veg_mask = valid_mask

    n_veg = int(veg_mask.sum())
    veg_coverage = n_veg / n_total if n_total > 0 else 0.0

    if veg_coverage < min_vegetation_coverage:
        logger.warning(
            "Plot '%s' (capture %s): veg coverage %.1f%% < %.1f%% threshold.",
            plot_id, capture_uuid,
            veg_coverage * 100, min_vegetation_coverage * 100,
        )

    # 步驟 6: 提取像素值 + 計算統計
    band_means: dict[str, float] = {}
    band_stds: dict[str, float] = {}
    band_medians: dict[str, float] = {}

    if n_veg > 0:
        for band_name, band_img in reflectance_bands.items():
            pixels = band_img[veg_mask]
            band_means[band_name] = float(np.nanmean(pixels))
            band_stds[band_name] = float(np.nanstd(pixels))
            band_medians[band_name] = float(np.nanmedian(pixels))
    else:
        for band_name in reflectance_bands:
            band_means[band_name] = np.nan
            band_stds[band_name] = np.nan
            band_medians[band_name] = np.nan

    return PlotExtractionResult(
        plot_id=plot_id,
        capture_uuid=capture_uuid,
        view_zenith_deg=view_zenith_deg,
        view_azimuth_deg=view_azimuth_deg,
        solar_zenith_deg=solar_zenith_deg,
        solar_azimuth_deg=solar_azimuth_deg,
        relative_azimuth_deg=relative_azimuth_deg,
        band_means=band_means,
        band_stds=band_stds,
        band_medians=band_medians,
        n_total_pixels=n_total,
        n_vegetation_pixels=n_veg,
        vegetation_coverage=veg_coverage,
        crop_bbox=crop_bbox,
        refine_meta=refine_meta,
    )


# ---------------------------------------------------------------------------
# Per-capture batch extraction
# ---------------------------------------------------------------------------


def extract_plots_for_capture(
    capture_uuid: str,
    reflectance_bands: dict[str, np.ndarray],
    camera_params: CameraParams,
    plot_matches: pd.DataFrame,
    plots_gdf: gpd.GeoDataFrame,
    scale_factor: float = 0.8,
    ndvi_threshold: float = 0.20,
    min_vegetation_coverage: float = 0.30,
    enable_refine: bool = True,
    enable_boundary_correction: bool = False,
    boundary_inset_m: float = 0.25,
    enable_canopy_lock: bool = False,
    enable_rigid_refine_when_canopy_off: bool = True,
    canopy_inset_m: float | None = None,
    enable_sam2_canopy_lock: bool = False,
    sam2_config: "SAM2CanopyConfig | None" = None,
) -> list[PlotExtractionResult]:
    """Extract all matched plots from one capture's calibrated images.

    Parameters
    ----------
    capture_uuid : str
        Capture identifier.
    reflectance_bands : dict[str, np.ndarray]
        Calibrated reflectance ``{band_name: (H, W) float32}``.
    camera_params : CameraParams
        Camera position, orientation, and intrinsics.
    plot_matches : pd.DataFrame
        Subset of matches_df for this capture.  Required columns:
        ``plot_id``, ``view_zenith_deg``.
    plots_gdf : gpd.GeoDataFrame
        Plot boundary GeoDataFrame with ``plot_id`` and ``geometry``.
    scale_factor : float
        Polygon shrink factor around centroid (0.8 = 80 %).
    ndvi_threshold, min_vegetation_coverage : float
        Extraction parameters (see ``extract_plot_reflectance``).
    enable_refine : bool
        When True, apply CV-based alignment refinement.
    enable_boundary_correction : bool
        When True, apply NDVI-based four-corner boundary correction.
    boundary_inset_m : float
        Inward inset distance [m] for corrected boundary.
    enable_canopy_lock : bool
        When True, aggressively lock extraction polygon to false-color canopy
        component.
    enable_rigid_refine_when_canopy_off : bool
        When canopy lock is disabled, apply rigid visual refine before inset.
    canopy_inset_m : float | None
        Inward inset distance [m] for canopy-lock polygon.

    Returns
    -------
    list[PlotExtractionResult]
        One result per successfully extracted plot.
    """
    plot_geom_map = dict(
        zip(plots_gdf["plot_id"].astype(str), plots_gdf.geometry)
    )

    results: list[PlotExtractionResult] = []

    for _, match_row in plot_matches.iterrows():
        pid = str(match_row["plot_id"])
        obs_angle = float(match_row["view_zenith_deg"])
        view_azimuth = float(match_row.get("view_azimuth_deg", float("nan")))
        solar_zenith = float(match_row.get("solar_zenith_deg", float("nan")))
        solar_azimuth = float(match_row.get("solar_azimuth_deg", float("nan")))
        relative_azimuth = float(match_row.get("relative_azimuth_deg", float("nan")))

        polygon = plot_geom_map.get(pid)
        if polygon is None:
            logger.warning("Plot '%s' not found in plots_gdf — skipping.", pid)
            continue

        result = extract_plot_reflectance(
            reflectance_bands=reflectance_bands,
            plot_polygon=polygon,
            camera_params=camera_params,
            plot_id=pid,
            capture_uuid=capture_uuid,
            view_zenith_deg=obs_angle,
            view_azimuth_deg=view_azimuth,
            solar_zenith_deg=solar_zenith,
            solar_azimuth_deg=solar_azimuth,
            relative_azimuth_deg=relative_azimuth,
            scale_factor=scale_factor,
            ndvi_threshold=ndvi_threshold,
            min_vegetation_coverage=min_vegetation_coverage,
            enable_refine=enable_refine,
            enable_boundary_correction=enable_boundary_correction,
            boundary_inset_m=boundary_inset_m,
            enable_canopy_lock=enable_canopy_lock,
            enable_rigid_refine_when_canopy_off=enable_rigid_refine_when_canopy_off,
            canopy_inset_m=canopy_inset_m,
            enable_sam2_canopy_lock=enable_sam2_canopy_lock,
            sam2_config=sam2_config,
        )

        if result is not None:
            results.append(result)

    logger.info(
        "Capture %s: extracted %d/%d plots.",
        capture_uuid, len(results), len(plot_matches),
    )
    return results


# ---------------------------------------------------------------------------
# Plot crop extraction (for Output A — expanded bbox + polygon overlay)
# ---------------------------------------------------------------------------


def extract_plot_crop(
    reflectance_bands: dict[str, np.ndarray],
    plot_polygon: Polygon,
    camera_params: CameraParams,
    scale_factor: float = 0.8,
    bbox_expand: float = 1.5,
    enable_refine: bool = True,
    enable_boundary_correction: bool = False,
    boundary_inset_m: float = 0.25,
    enable_canopy_lock: bool = False,
    enable_rigid_refine_when_canopy_off: bool = True,
    canopy_inset_m: float | None = None,
    ndvi_threshold: float = 0.20,
) -> Optional[dict]:
    """Extract a plot crop with expanded bounding box and polygon overlay info.

    Returns a dict containing **unmasked** crop arrays, the scaled polygon
    in crop-relative pixel coordinates (for drawing an outline), and the
    image-space bounding box.

    Parameters
    ----------
    reflectance_bands : dict[str, np.ndarray]
        Calibrated reflectance ``{band_name: (H, W) float32}``.
    plot_polygon : Polygon
        Plot boundary polygon (original — scaling applied internally).
    camera_params : CameraParams
        Camera position, orientation, and intrinsics.
    scale_factor : float
        Centroid scaling factor (0.8 = 80 %).
    bbox_expand : float
        Expand the minimum bounding box of the **original** polygon
        by this factor (1.5 = 150 %).
    enable_refine : bool
        When True, apply CV-based alignment refinement.
    enable_boundary_correction : bool
        When True, use NDVI canopy contour to replace polygon with
        corrected 4-corner boundary.
    boundary_inset_m : float
        Inward inset distance [m] applied after boundary correction.
    enable_canopy_lock : bool
        When True, aggressively lock extraction polygon to false-color canopy
        component.
    enable_rigid_refine_when_canopy_off : bool
        When canopy lock is disabled, apply rigid visual refine
        (rotation + translation) before inset.
    canopy_inset_m : float | None
        Inward inset distance [m] for canopy-lock polygon.
    ndvi_threshold : float
        NDVI threshold used by correction.

    Returns
    -------
    dict or None
        * ``'crops'``:  ``{band: (h, w) float32}``  (raw, unmasked)
        * ``'mask_polygon_px'``:  ``np.ndarray (N, 2)``  scaled polygon in
          crop-relative coords ``[[col, row], ...]``
        * ``'bbox'``:  ``(r_min, r_max, c_min, c_max)`` in full-image coords
        * ``'refine_meta'``: refinement metadata dict (or ``None``)

        Returns *None* when the polygon is entirely outside the image.
    """
    scaled = scale_polygon_by_centroid(plot_polygon, scale_factor)
    if scaled.is_empty:
        return None

    # 投影原始 polygon（用於 bounding box）和 scaled polygon（用於遮罩繪製）
    orig_px = project_polygon_to_pixels(plot_polygon, camera_params)
    scaled_px = project_polygon_to_pixels(scaled, camera_params)

    # CV-based alignment refinement
    refine_meta: dict | None = None
    should_run_rigid_refine = (
        enable_refine and (enable_canopy_lock or enable_rigid_refine_when_canopy_off)
    )
    if should_run_rigid_refine:
        scaled_px, refine_meta = refine_projected_polygon(
            reflectance_bands=reflectance_bands,
            polygon_px=scaled_px,
            ndvi_threshold=ndvi_threshold,
        )

    boundary_meta: dict | None = None
    canopy_meta: dict | None = None
    if canopy_inset_m is None:
        canopy_inset_m = boundary_inset_m

    canopy_applied = False
    if enable_canopy_lock:
        scaled_px, canopy_meta = lock_polygon_to_canopy_from_ndvi(
            reflectance_bands=reflectance_bands,
            polygon_px=scaled_px,
            polygon_area_m2=float(scaled.area),
            inset_distance_m=canopy_inset_m,
            ndvi_threshold=ndvi_threshold,
            detection_source="false_color",
        )
        canopy_applied = bool(canopy_meta and canopy_meta.get("applied", False))
        if not canopy_applied:
            scaled_px, inset_meta = inset_polygon_by_distance(
                polygon_px=scaled_px,
                polygon_area_m2=float(scaled.area),
                inset_distance_m=canopy_inset_m,
            )
            boundary_meta = {
                "applied": True,
                "reason": "fallback old refine (reproject + micro-rotation + inset)",
                "inset_meta": inset_meta,
            }
    else:
        scaled_px, inset_meta = inset_polygon_by_distance(
            polygon_px=scaled_px,
            polygon_area_m2=float(scaled.area),
            inset_distance_m=boundary_inset_m,
        )
        boundary_meta = {
            "applied": True,
            "reason": (
                "direct inset after rigid refine"
                if should_run_rigid_refine
                else "direct inset from projected shapefile (rigid refine disabled)"
            ),
            "inset_meta": inset_meta,
        }

    if refine_meta is not None or boundary_meta is not None or canopy_meta is not None:
        refine_meta = {
            "rigid_refine": refine_meta,
            "boundary_correction": boundary_meta,
            "canopy_lock": canopy_meta,
        }

    W = camera_params.image_width
    H = camera_params.image_height

    # 確認 scaled mask 有效
    mask = rasterize_polygon_mask(scaled_px, W, H)
    if mask.sum() == 0:
        return None

    # 使用原始 polygon 計算 bounding box
    valid_orig = orig_px[~np.isnan(orig_px).any(axis=1)]
    if len(valid_orig) < 3:
        return None

    col_min_o = valid_orig[:, 0].min()
    col_max_o = valid_orig[:, 0].max()
    row_min_o = valid_orig[:, 1].min()
    row_max_o = valid_orig[:, 1].max()

    # 以中心為基準擴大 bbox
    ctr_c = (col_min_o + col_max_o) / 2.0
    ctr_r = (row_min_o + row_max_o) / 2.0
    half_w = (col_max_o - col_min_o) / 2.0 * bbox_expand
    half_h = (row_max_o - row_min_o) / 2.0 * bbox_expand

    r_min = max(0, int(ctr_r - half_h))
    r_max = min(H, int(ctr_r + half_h) + 1)
    c_min = max(0, int(ctr_c - half_w))
    c_max = min(W, int(ctr_c + half_w) + 1)

    if r_max <= r_min or c_max <= c_min:
        return None

    # 裁切各波段（原始值，不做 mask）
    crops: dict[str, np.ndarray] = {}
    for band_name, band_img in reflectance_bands.items():
        crops[band_name] = band_img[r_min:r_max, c_min:c_max].copy()

    # Scaled polygon 偏移到 crop 相對座標
    mask_rel = scaled_px.copy()
    mask_rel[:, 0] -= c_min
    mask_rel[:, 1] -= r_min

    return {
        "crops": crops,
        "mask_polygon_px": mask_rel,
        "bbox": (r_min, r_max, c_min, c_max),
        "refine_meta": refine_meta,
    }
