"""Gap-fraction extraction over the whole plot polygon (flag-gated, off by default).

Why this exists: ``vegetation_coverage`` in ``results_C`` is counted inside the SAM2 mask, so bare
soil, shade and walkways never enter its denominator and it overestimates canopy closure. A gap
fraction has to be measured over the plot *geometry*: the shapefile polygon, shrunk and refined by
``_final_assignment`` and projected into the image. This module classifies every valid pixel of
that polygon into vegetation / soil x sunlit / shaded and returns the fractions.

Classification (all thresholds are parameters, none is fitted here):
  vegetation  NDVI > ``ndvi_threshold`` (hard) and a linear NDVI mixing score (soft)
  shaded      mean of the four bands below ``shade_frac`` x the ``sun_percentile`` of its own class
Pixels with a NaN in any band (alignment borders, flagged defects) are not valid and leave the
denominator, so the fractions are of valid polygon pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

__all__ = ["extract_gap_fractions", "GAP_COLUMNS", "CURVE_COLUMNS"]

GAP_COLUMNS = ("n_poly_px", "n_valid_px", "f_valid", "f_veg_hard", "f_veg_soft",
               "f_veg_sunlit", "f_veg_shaded", "f_soil_sunlit", "f_soil_shaded")
_BANDS = ("Green", "Red", "RedEdge", "NIR")
# Threshold-sensitivity curves and percentiles: the fixed NDVI > 0.20 split cannot separate gaps in a
# closed canopy (shaded ground still reads NDVI > 0.2), so the classifier threshold is chosen from these
# distributions, not assumed. f_ndvi_lt_* / f_nir_lt_* = fraction of valid pixels below the threshold.
NDVI_CURVE = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
NIR_CURVE = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
PCTS = (1, 5, 25, 50, 75, 95)
CURVE_COLUMNS = (
    tuple(f"f_ndvi_lt_{int(round(t * 100)):03d}" for t in NDVI_CURVE)
    + tuple(f"f_nir_lt_{int(round(t * 100)):03d}" for t in NIR_CURVE)
    + tuple(f"ndvi_p{q:02d}" for q in PCTS) + tuple(f"nir_p{q:02d}" for q in PCTS)
    + tuple(f"red_p{q:02d}" for q in PCTS))


def _polygon_window(polygon_px: np.ndarray, shape: tuple[int, int]):
    """Rasterise the polygon inside its own bounding window; returns (mask, y0, x0)."""
    h, w = shape
    pts = np.asarray(polygon_px, dtype=np.float64)
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) < 3:
        return None
    x0, y0 = max(0, int(np.floor(pts[:, 0].min()))), max(0, int(np.floor(pts[:, 1].min())))
    x1, y1 = min(w, int(np.ceil(pts[:, 0].max())) + 1), min(h, int(np.ceil(pts[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    local = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted = np.round(pts - [x0, y0]).astype(np.int32)
    cv2.fillPoly(local, [shifted], 1)
    return local.astype(bool), y0, x0


def _shade_split(brightness: np.ndarray, members: np.ndarray, shade_frac: float,
                 sun_percentile: float) -> tuple[int, int]:
    """(sunlit, shaded) counts of one class; shaded = below shade_frac x the class's sunlit reference.

    The reference is a high percentile, not the median: with half the class in shade the median sits
    between the two modes and the shade is not separated. A class that is mostly shade has its
    reference pulled down, so its shade is under-counted.
    """
    if not members.any():
        return 0, 0
    b = brightness[members]
    shaded = int(np.count_nonzero(b < shade_frac * np.percentile(b, sun_percentile)))
    return int(b.size) - shaded, shaded


def extract_gap_fractions(
    polygon_px: np.ndarray,
    bands: dict[str, np.ndarray],
    ndvi_threshold: float = 0.20,
    soft_soil: float = 0.15,
    soft_veg: float = 0.80,
    shade_frac: float = 0.50,
    sun_percentile: float = 75.0,
) -> dict[str, float]:
    """Vegetation / soil x sunlit / shaded fractions of the valid pixels inside one polygon.

    Args:
        polygon_px: (N, 2) polygon vertices as (x, y) in the coordinates of ``bands``.
        bands: reflectance arrays keyed Green / Red / RedEdge / NIR, all H x W.
        ndvi_threshold: NDVI above this is vegetation (hard classification).
        soft_soil: NDVI of pure soil for the linear mixing score.
        soft_veg: NDVI of full canopy for the linear mixing score.
        shade_frac: a pixel is shaded below this fraction of its class's sunlit brightness.
        sun_percentile: percentile of the class brightness taken as the sunlit reference.

    Returns:
        Dict with the keys of ``GAP_COLUMNS``; fractions are NaN when no valid pixel is left.
    """
    nan = {k: float("nan") for k in GAP_COLUMNS}
    ref = bands["NIR"]
    win = _polygon_window(polygon_px, ref.shape[:2])
    if win is None:
        return {**nan, "n_poly_px": 0, "n_valid_px": 0}
    mask, y0, x0 = win
    sl = (slice(y0, y0 + mask.shape[0]), slice(x0, x0 + mask.shape[1]))
    stack = np.stack([bands[b][sl] for b in _BANDS]).astype(np.float64)       # 4 x h x w
    valid = mask & np.isfinite(stack).all(axis=0)
    n_poly, n_valid = int(mask.sum()), int(valid.sum())
    if n_valid == 0:
        return {**nan, "n_poly_px": n_poly, "n_valid_px": 0, "f_valid": 0.0}

    red, nir = stack[1], stack[3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    ndvi = np.where(np.isfinite(ndvi), ndvi, -1.0)                              # no signal = not vegetation
    veg = valid & (ndvi > ndvi_threshold)
    soil = valid & ~veg
    brightness = stack.mean(axis=0)
    soft = np.clip((ndvi[valid] - soft_soil) / (soft_veg - soft_soil), 0.0, 1.0)
    v_sun, v_shd = _shade_split(brightness, veg, shade_frac, sun_percentile)
    s_sun, s_shd = _shade_split(brightness, soil, shade_frac, sun_percentile)
    return {
        "n_poly_px": n_poly, "n_valid_px": n_valid, "f_valid": n_valid / n_poly,
        "f_veg_hard": int(veg.sum()) / n_valid, "f_veg_soft": float(soft.mean()),
        "f_veg_sunlit": v_sun / n_valid, "f_veg_shaded": v_shd / n_valid,
        "f_soil_sunlit": s_sun / n_valid, "f_soil_shaded": s_shd / n_valid,
        **_curves(ndvi[valid], nir[valid], red[valid]),
    }


def _curves(ndvi: np.ndarray, nir: np.ndarray, red: np.ndarray) -> dict[str, float]:
    """Threshold-sensitivity fractions and percentiles of the valid pixels (see CURVE_COLUMNS)."""
    out: dict[str, float] = {}
    for t in NDVI_CURVE:
        out[f"f_ndvi_lt_{int(round(t * 100)):03d}"] = float(np.mean(ndvi < t))
    for t in NIR_CURVE:
        out[f"f_nir_lt_{int(round(t * 100)):03d}"] = float(np.mean(nir < t))
    for name, arr in (("ndvi", ndvi), ("nir", nir), ("red", red)):
        for q, v in zip(PCTS, np.percentile(arr, PCTS)):
            out[f"{name}_p{q:02d}"] = float(v)
    return out
