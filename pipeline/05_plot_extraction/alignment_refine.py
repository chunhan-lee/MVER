"""
05_plot_extraction/alignment_refine.py
========================================
CV-based refinement of projected plot polygons.

Corrects minor rotation and translation errors caused by GPS positioning
inaccuracy.  Uses NDVI vegetation masking + contour analysis to align
the projected polygon with the actual crop pattern in the image.

Algorithm
---------
1. Extract a search region (expanded bbox) around the projected polygon.
2. Compute NDVI → binary vegetation mask with morphological cleanup.
3. Find the dominant vegetation contour (nearest to polygon centroid).
4. Compare ``cv2.minAreaRect`` orientations and centroids.
5. Clamp corrections within configurable limits.
6. Apply rotation + translation to the polygon pixel coordinates.

Typical usage
-------------
    from pipeline.plot_extraction.alignment_refine import (
        refine_projected_polygon,
    )

    corrected_px, meta = refine_projected_polygon(
        reflectance_bands=bands,
        polygon_px=projected_vertices,
    )
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "refine_projected_polygon",
    "correct_plot_boundary_from_ndvi",
    "lock_polygon_to_canopy_from_ndvi",
    "inset_polygon_by_distance",
]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _compute_ndvi_local(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Compute NDVI from local crop region arrays."""
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(denom != 0.0, (nir - red) / denom, np.nan)
    return ndvi.astype(np.float32)


def _compute_savi_local(
    nir: np.ndarray,
    red: np.ndarray,
    l_factor: float = 0.5,
) -> np.ndarray:
    """Compute SAVI from local crop region arrays."""
    denom = nir + red + l_factor
    with np.errstate(divide="ignore", invalid="ignore"):
        savi = np.where(denom != 0.0, ((nir - red) / denom) * (1.0 + l_factor), np.nan)
    return savi.astype(np.float32)


def _long_axis_angle(rect: tuple) -> float:
    """Get angle of the long axis from ``cv2.minAreaRect`` output.

    Parameters
    ----------
    rect : tuple
        ``((cx, cy), (w, h), angle)`` from ``cv2.minAreaRect``.
        ``angle`` is in ``[-90, 0)`` degrees.

    Returns
    -------
    float
        Angle of the long axis in degrees.
    """
    (_cx, _cy), (w, h), angle = rect
    if w < h:
        # Height is the longer side; its angle is rotated 90°.
        return angle + 90.0
    return angle


def _normalize_angle(angle: float) -> float:
    """Normalize *angle* to the ``[-90, 90)`` range."""
    while angle >= 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return angle


def _apply_rotation_translation(
    polygon_px: np.ndarray,
    center: np.ndarray,
    rotation_deg: float,
    shift_col: float,
    shift_row: float,
) -> np.ndarray:
    """Apply rotation around *center* + translation to polygon vertices.

    Parameters
    ----------
    polygon_px : np.ndarray, shape (N, 2)
        ``[[col, row], ...]`` pixel coordinates.
    center : np.ndarray, shape (2,)
        Centre of rotation ``[col, row]``.
    rotation_deg : float
        Rotation angle [degrees], positive = counter-clockwise.
    shift_col, shift_row : float
        Translation in pixels.

    Returns
    -------
    np.ndarray, shape (N, 2)
        Corrected pixel coordinates.
    """
    corrected = polygon_px.copy()
    valid = ~np.isnan(polygon_px).any(axis=1)

    if not valid.any():
        return corrected

    theta = np.radians(rotation_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    pts = corrected[valid] - center
    rotated = np.column_stack([
        pts[:, 0] * cos_t - pts[:, 1] * sin_t,
        pts[:, 0] * sin_t + pts[:, 1] * cos_t,
    ])
    corrected[valid] = rotated + center + np.array([shift_col, shift_row])
    return corrected


def _estimate_meter_per_pixel(
    polygon_px: np.ndarray,
    polygon_area_m2: float,
) -> float:
    """Estimate ground metres-per-pixel from projected polygon area."""
    if polygon_area_m2 <= 0:
        return float("nan")

    valid = polygon_px[~np.isnan(polygon_px).any(axis=1)]
    if len(valid) < 3:
        return float("nan")

    poly_area_px = cv2.contourArea(
        valid.astype(np.float32).reshape(-1, 1, 2),
    )
    if poly_area_px <= 0:
        return float("nan")

    return float(np.sqrt(polygon_area_m2 / poly_area_px))


def _contour_centroid(contour: np.ndarray) -> np.ndarray | None:
    """Compute contour centroid in local (col, row) coordinates."""
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    return np.array([
        moments["m10"] / moments["m00"],
        moments["m01"] / moments["m00"],
    ], dtype=np.float64)


def _select_target_canopy_contour(
    contours: list[np.ndarray],
    polygon_mask_u8: np.ndarray,
    expected_area_px: float,
    poly_center_local: np.ndarray,
    min_contour_area_ratio: float,
) -> tuple[np.ndarray | None, dict]:
    """Select the canopy contour best matching polygon location + area.

    Score balances:
    1) overlap with projected polygon mask,
    2) area similarity to projected polygon,
    3) centroid proximity to projected polygon center.
    """
    min_area = max(expected_area_px * min_contour_area_ratio, 1.0)
    best_contour = None
    best_score = -float("inf")
    best_meta = {
        "selected_score": 0.0,
        "selected_overlap_ratio": 0.0,
        "selected_area_ratio": 0.0,
        "selected_centroid_distance_px": float("inf"),
        "selected_contour_area_px": 0.0,
    }

    diag_px = max(np.sqrt(expected_area_px), 1.0)

    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if contour_area < min_area:
            continue

        centroid = _contour_centroid(contour)
        if centroid is None:
            continue

        contour_mask = np.zeros_like(polygon_mask_u8, dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], contourIdx=-1, color=255, thickness=-1)

        overlap_px = float(np.count_nonzero(
            (contour_mask > 0) & (polygon_mask_u8 > 0),
        ))
        overlap_ratio = overlap_px / max(contour_area, 1.0)

        area_ratio = min(contour_area, expected_area_px) / max(
            contour_area,
            expected_area_px,
            1.0,
        )

        dist_px = float(np.hypot(
            centroid[0] - poly_center_local[0],
            centroid[1] - poly_center_local[1],
        ))
        dist_score = 1.0 / (1.0 + dist_px / diag_px)

        score = 0.55 * overlap_ratio + 0.30 * area_ratio + 0.15 * dist_score
        if score > best_score:
            best_score = score
            best_contour = contour
            best_meta = {
                "selected_score": float(score),
                "selected_overlap_ratio": float(overlap_ratio),
                "selected_area_ratio": float(area_ratio),
                "selected_centroid_distance_px": float(dist_px),
                "selected_contour_area_px": float(contour_area),
            }

    return best_contour, best_meta


def _inset_polygon_by_rect_axes(
    polygon_px: np.ndarray,
    inset_px: float,
    min_side_px: float,
) -> tuple[np.ndarray, float, bool]:
    """Inset polygon inward along its local rect axes.

    The polygon is transformed to the local axes of ``minAreaRect``, scaled
    anisotropically, and transformed back. This keeps the original polygon
    topology while shrinking all sides inward.
    """
    valid = ~np.isnan(polygon_px).any(axis=1)
    if valid.sum() < 3 or inset_px <= 0:
        return polygon_px.copy(), 0.0, False

    pts = polygon_px[valid].astype(np.float32)
    rect = cv2.minAreaRect(pts.reshape(-1, 1, 2))
    (cx, cy), (w, h), angle = rect

    if w <= 0 or h <= 0:
        return polygon_px.copy(), 0.0, False

    max_inset = max((min(w, h) - min_side_px) / 2.0, 0.0)
    inset_px = float(np.clip(inset_px, 0.0, max_inset))
    if inset_px <= 0:
        return polygon_px.copy(), 0.0, False

    sx = float((w - 2.0 * inset_px) / w)
    sy = float((h - 2.0 * inset_px) / h)

    theta = np.radians(angle)
    c = np.cos(theta)
    s = np.sin(theta)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)

    center = np.array([cx, cy], dtype=np.float64)
    corrected = polygon_px.copy()
    local = (corrected[valid] - center) @ R.T
    local[:, 0] *= sx
    local[:, 1] *= sy
    corrected[valid] = local @ R + center

    return corrected, inset_px, True


def inset_polygon_by_distance(
    polygon_px: np.ndarray,
    polygon_area_m2: float,
    inset_distance_m: float,
    min_side_px: float = 4.0,
) -> tuple[np.ndarray, dict]:
    """Inset polygon by metric distance using polygon area-based m/px estimate."""
    meta = {
        "applied": False,
        "reason": "",
        "inset_applied": False,
        "inset_px": 0.0,
        "meter_per_px": float("nan"),
    }

    meter_per_px = _estimate_meter_per_pixel(polygon_px, polygon_area_m2)
    meta["meter_per_px"] = meter_per_px

    if inset_distance_m <= 0:
        meta["reason"] = "inset skipped (distance <= 0)"
        meta["applied"] = True
        return polygon_px.copy(), meta

    if not np.isfinite(meter_per_px) or meter_per_px <= 0:
        meta["reason"] = "inset skipped due invalid meter_per_px"
        return polygon_px.copy(), meta

    inset_px = float(inset_distance_m / meter_per_px)
    corrected, inset_px_used, inset_applied = _inset_polygon_by_rect_axes(
        polygon_px=polygon_px,
        inset_px=inset_px,
        min_side_px=min_side_px,
    )

    if inset_applied:
        meta["inset_applied"] = True
        meta["inset_px"] = float(inset_px_used)
        meta["applied"] = True
        meta["reason"] = "inset applied"
        return corrected, meta

    meta["reason"] = "inset skipped due very small side length"
    return polygon_px.copy(), meta


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def refine_projected_polygon(
    reflectance_bands: dict[str, np.ndarray],
    polygon_px: np.ndarray,
    ndvi_threshold: float = 0.20,
    search_expand: float = 2.0,
    max_rotation_deg: float = 5.0,
    max_shift_px: float = 20.0,
    morph_kernel_size: int = 5,
    min_contour_area_ratio: float = 0.1,
) -> tuple[np.ndarray, dict]:
    """Refine projected polygon alignment using vegetation contour analysis.

    Detects the actual crop region in the image and computes a small
    rotation + translation correction to better align the projected
    polygon with the real crop boundary.

    Parameters
    ----------
    reflectance_bands : dict[str, np.ndarray]
        Calibrated reflectance images ``{band_name: (H, W) float32}``.
    polygon_px : np.ndarray, shape (N, 2)
        Projected polygon vertices ``[[col, row], ...]`` in pixel coords.
    ndvi_threshold : float
        NDVI threshold for vegetation detection.
    search_expand : float
        Expand factor for the search region around the polygon bbox
        (2.0 = double each half-width).
    max_rotation_deg : float
        Maximum allowed rotation correction [degrees].
    max_shift_px : float
        Maximum allowed translation shift [pixels].
    morph_kernel_size : int
        Kernel size for morphological closing / opening.
    min_contour_area_ratio : float
        Minimum contour area relative to polygon pixel area.

    Returns
    -------
    tuple[np.ndarray, dict]
        - Corrected polygon pixel coordinates ``(N, 2)``.
        - Refinement metadata dict with keys:
          ``rotation_deg``, ``shift_col``, ``shift_row``,
          ``applied`` (bool), ``reason`` (str).
    """
    meta: dict = {
        "rotation_deg": 0.0,
        "shift_col": 0.0,
        "shift_row": 0.0,
        "applied": False,
        "reason": "",
    }

    # ── Validate inputs ───────────────────────────────────────────────
    valid_pts = polygon_px[~np.isnan(polygon_px).any(axis=1)]
    if len(valid_pts) < 3:
        meta["reason"] = "fewer than 3 valid polygon vertices"
        return polygon_px.copy(), meta

    if "NIR" not in reflectance_bands or "Red" not in reflectance_bands:
        meta["reason"] = "NIR/Red bands not available for NDVI"
        return polygon_px.copy(), meta

    H, W = reflectance_bands["NIR"].shape

    # ── Step 1: Compute search region (expanded bbox) ─────────────────
    col_min_p = valid_pts[:, 0].min()
    col_max_p = valid_pts[:, 0].max()
    row_min_p = valid_pts[:, 1].min()
    row_max_p = valid_pts[:, 1].max()

    ctr_c = (col_min_p + col_max_p) / 2.0
    ctr_r = (row_min_p + row_max_p) / 2.0
    half_w = (col_max_p - col_min_p) / 2.0 * search_expand
    half_h = (row_max_p - row_min_p) / 2.0 * search_expand

    r_min = max(0, int(ctr_r - half_h))
    r_max = min(H, int(ctr_r + half_h) + 1)
    c_min = max(0, int(ctr_c - half_w))
    c_max = min(W, int(ctr_c + half_w) + 1)

    if r_max <= r_min or c_max <= c_min:
        meta["reason"] = "search region empty"
        return polygon_px.copy(), meta

    # ── Step 2: NDVI → binary vegetation mask ─────────────────────────
    nir_crop = reflectance_bands["NIR"][r_min:r_max, c_min:c_max]
    red_crop = reflectance_bands["Red"][r_min:r_max, c_min:c_max]
    ndvi = _compute_ndvi_local(nir_crop, red_crop)

    veg_mask_u8 = (np.isfinite(ndvi) & (ndvi > ndvi_threshold)).astype(
        np.uint8,
    ) * 255

    # ── Step 3: Morphological cleanup ─────────────────────────────────
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size),
    )
    veg_mask_u8 = cv2.morphologyEx(veg_mask_u8, cv2.MORPH_CLOSE, kernel)
    veg_mask_u8 = cv2.morphologyEx(veg_mask_u8, cv2.MORPH_OPEN, kernel)

    # ── Step 4: Find contours ─────────────────────────────────────────
    contours, _ = cv2.findContours(
        veg_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        meta["reason"] = "no vegetation contours found"
        return polygon_px.copy(), meta

    # ── Step 5: Select the best contour ───────────────────────────────
    poly_center_local = np.array([ctr_c - c_min, ctr_r - r_min])
    poly_pts_local = (
        np.round(valid_pts - [c_min, r_min])
        .astype(np.int32)
        .reshape(-1, 1, 2)
    )
    poly_area_px = max(cv2.contourArea(poly_pts_local), 1.0)
    min_area = poly_area_px * min_contour_area_ratio

    best_contour = None
    best_dist = float("inf")

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cnt_cx = M["m10"] / M["m00"]
        cnt_cy = M["m01"] / M["m00"]
        dist = float(np.hypot(cnt_cx - poly_center_local[0],
                              cnt_cy - poly_center_local[1]))
        if dist < best_dist:
            best_dist = dist
            best_contour = cnt

    if best_contour is None:
        meta["reason"] = "no suitable vegetation contour found"
        return polygon_px.copy(), meta

    # ── Step 6: Compare minAreaRect orientations + centres ────────────
    veg_rect = cv2.minAreaRect(best_contour)
    poly_rect = cv2.minAreaRect(
        (valid_pts - [c_min, r_min]).astype(np.float32).reshape(-1, 1, 2),
    )

    veg_angle = _long_axis_angle(veg_rect)
    poly_angle = _long_axis_angle(poly_rect)
    rotation_diff = _normalize_angle(veg_angle - poly_angle)

    # Clamp rotation
    if abs(rotation_diff) > max_rotation_deg:
        rotation_diff = float(
            np.clip(rotation_diff, -max_rotation_deg, max_rotation_deg),
        )
        logger.debug(
            "Rotation clamped to %.2f deg (limit ±%.1f).",
            rotation_diff, max_rotation_deg,
        )

    # ── Step 7: Compute translation correction ───────────────────────
    veg_cx, veg_cy = veg_rect[0]
    poly_cx, poly_cy = poly_rect[0]
    shift_col = float(veg_cx - poly_cx)
    shift_row = float(veg_cy - poly_cy)

    shift_mag = float(np.hypot(shift_col, shift_row))
    if shift_mag > max_shift_px:
        scale = max_shift_px / shift_mag
        shift_col *= scale
        shift_row *= scale
        logger.debug(
            "Translation clamped: (%.1f, %.1f) px (limit %.1f px).",
            shift_col, shift_row, max_shift_px,
        )

    # ── Step 8: Apply correction ──────────────────────────────────────
    correction_center = np.array([
        poly_cx + c_min,
        poly_cy + r_min,
    ])
    corrected = _apply_rotation_translation(
        polygon_px=polygon_px,
        center=correction_center,
        rotation_deg=rotation_diff,
        shift_col=shift_col,
        shift_row=shift_row,
    )

    meta["rotation_deg"] = float(rotation_diff)
    meta["shift_col"] = float(shift_col)
    meta["shift_row"] = float(shift_row)
    meta["applied"] = True
    meta["reason"] = "correction applied"

    logger.debug(
        "Polygon refined: rotation=%.2f deg, shift=(%.1f, %.1f) px.",
        rotation_diff, shift_col, shift_row,
    )

    return corrected, meta


def correct_plot_boundary_from_ndvi(
    reflectance_bands: dict[str, np.ndarray],
    polygon_px: np.ndarray,
    polygon_area_m2: float,
    inset_distance_m: float = 0.25,
    ndvi_threshold: float = 0.20,
    search_expand: float = 2.0,
    morph_kernel_size: int = 5,
    min_contour_area_ratio: float = 0.1,
    max_rotation_deg: float = 3.0,
    max_shift_px: float = 12.0,
    max_shift_ratio: float = 0.35,
    min_side_px: float = 4.0,
) -> tuple[np.ndarray, dict]:
    """Correct plot boundary from NDVI canopy and inset all sides inward.

    Workflow
    --------
    1) Detect dominant vegetation contour around projected plot.
    2) Use contour ``minAreaRect`` four corners as corrected boundary.
    3) Convert inward inset from metres to pixels and shrink all 4 sides.

    Parameters
    ----------
    reflectance_bands : dict[str, np.ndarray]
        Calibrated reflectance images, must include ``NIR`` and ``Red``.
    polygon_px : np.ndarray
        Projected polygon vertices in image pixel coordinates ``(N, 2)``.
    polygon_area_m2 : float
        Polygon area in projected CRS [m^2], used for m/px estimation.
    inset_distance_m : float
        Inward buffer distance [m] applied to all four sides.
    ndvi_threshold : float
        NDVI threshold used to detect canopy mask.
    search_expand : float
        Expansion factor for NDVI search bbox around projected polygon.
    morph_kernel_size : int
        Morphological close/open kernel size.
    min_contour_area_ratio : float
        Minimum contour area ratio relative to projected polygon area.
    min_side_px : float
        Minimum side length after inset [pixels].

    Returns
    -------
    tuple[np.ndarray, dict]
        Corrected polygon pixel coordinates and metadata.
    """
    meta: dict = {
        "applied": False,
        "reason": "",
        "rotation_deg": 0.0,
        "shift_col": 0.0,
        "shift_row": 0.0,
        "inset_applied": False,
        "inset_px": 0.0,
        "meter_per_px": float("nan"),
    }

    valid_pts = polygon_px[~np.isnan(polygon_px).any(axis=1)]
    if len(valid_pts) < 3:
        meta["reason"] = "fewer than 3 valid polygon vertices"
        return polygon_px.copy(), meta

    if "NIR" not in reflectance_bands or "Red" not in reflectance_bands:
        meta["reason"] = "NIR/Red bands not available for NDVI"
        return polygon_px.copy(), meta

    H, W = reflectance_bands["NIR"].shape

    col_min_p = valid_pts[:, 0].min()
    col_max_p = valid_pts[:, 0].max()
    row_min_p = valid_pts[:, 1].min()
    row_max_p = valid_pts[:, 1].max()

    ctr_c = (col_min_p + col_max_p) / 2.0
    ctr_r = (row_min_p + row_max_p) / 2.0
    half_w = (col_max_p - col_min_p) / 2.0 * search_expand
    half_h = (row_max_p - row_min_p) / 2.0 * search_expand

    r_min = max(0, int(ctr_r - half_h))
    r_max = min(H, int(ctr_r + half_h) + 1)
    c_min = max(0, int(ctr_c - half_w))
    c_max = min(W, int(ctr_c + half_w) + 1)

    if r_max <= r_min or c_max <= c_min:
        meta["reason"] = "search region empty"
        return polygon_px.copy(), meta

    nir_crop = reflectance_bands["NIR"][r_min:r_max, c_min:c_max]
    red_crop = reflectance_bands["Red"][r_min:r_max, c_min:c_max]
    ndvi = _compute_ndvi_local(nir_crop, red_crop)

    veg_mask_u8 = (np.isfinite(ndvi) & (ndvi > ndvi_threshold)).astype(
        np.uint8,
    ) * 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size),
    )
    veg_mask_u8 = cv2.morphologyEx(veg_mask_u8, cv2.MORPH_CLOSE, kernel)
    veg_mask_u8 = cv2.morphologyEx(veg_mask_u8, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        veg_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        meta["reason"] = "no vegetation contours found"
        return polygon_px.copy(), meta

    poly_center_local = np.array([ctr_c - c_min, ctr_r - r_min])
    poly_pts_local = (
        np.round(valid_pts - [c_min, r_min])
        .astype(np.int32)
        .reshape(-1, 1, 2)
    )
    poly_area_px = max(cv2.contourArea(poly_pts_local), 1.0)
    min_area = poly_area_px * min_contour_area_ratio

    best_contour = None
    best_dist = float("inf")
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue

        cnt_cx = M["m10"] / M["m00"]
        cnt_cy = M["m01"] / M["m00"]
        dist = float(
            np.hypot(cnt_cx - poly_center_local[0], cnt_cy - poly_center_local[1])
        )
        if dist < best_dist:
            best_dist = dist
            best_contour = cnt

    if best_contour is None:
        meta["reason"] = "no suitable vegetation contour found"
        return polygon_px.copy(), meta

    veg_rect = cv2.minAreaRect(best_contour)
    poly_rect = cv2.minAreaRect(
        (valid_pts - [c_min, r_min]).astype(np.float32).reshape(-1, 1, 2),
    )

    veg_angle = _long_axis_angle(veg_rect)
    poly_angle = _long_axis_angle(poly_rect)
    rotation_diff = _normalize_angle(veg_angle - poly_angle)
    rotation_diff = float(
        np.clip(rotation_diff, -max_rotation_deg, max_rotation_deg),
    )

    veg_cx, veg_cy = veg_rect[0]
    poly_cx, poly_cy = poly_rect[0]
    shift_col = float(veg_cx - poly_cx)
    shift_row = float(veg_cy - poly_cy)

    shift_limit_ratio = max_shift_ratio * max(min(poly_rect[1]), 1.0)
    shift_limit = float(min(max_shift_px, shift_limit_ratio))
    shift_mag = float(np.hypot(shift_col, shift_row))
    if shift_mag > shift_limit > 0:
        scale = shift_limit / shift_mag
        shift_col *= scale
        shift_row *= scale

    correction_center = np.array([
        poly_cx + c_min,
        poly_cy + r_min,
    ])
    corrected = _apply_rotation_translation(
        polygon_px=polygon_px,
        center=correction_center,
        rotation_deg=rotation_diff,
        shift_col=shift_col,
        shift_row=shift_row,
    )

    meta["rotation_deg"] = float(rotation_diff)
    meta["shift_col"] = float(shift_col)
    meta["shift_row"] = float(shift_row)

    meter_per_px = _estimate_meter_per_pixel(polygon_px, polygon_area_m2)
    meta["meter_per_px"] = meter_per_px

    if np.isfinite(meter_per_px) and meter_per_px > 0 and inset_distance_m > 0:
        inset_px = float(inset_distance_m / meter_per_px)
        corrected, inset_px_used, inset_applied = _inset_polygon_by_rect_axes(
            polygon_px=corrected,
            inset_px=inset_px,
            min_side_px=min_side_px,
        )

        if inset_applied:
            meta["inset_applied"] = True
            meta["inset_px"] = inset_px_used
        else:
            meta["reason"] = "inset skipped due very small side length"
    else:
        if inset_distance_m <= 0:
            meta["reason"] = "inset skipped (distance <= 0)"
        else:
            meta["reason"] = "inset skipped due invalid meter_per_px"

    meta["applied"] = True
    if not meta["reason"]:
        meta["reason"] = "small pose correction from NDVI contour"

    logger.debug(
        "Boundary corrected from NDVI contour (inset_applied=%s, inset_px=%.2f).",
        meta["inset_applied"],
        meta["inset_px"],
    )
    return corrected, meta


def lock_polygon_to_canopy_from_ndvi(
    reflectance_bands: dict[str, np.ndarray],
    polygon_px: np.ndarray,
    polygon_area_m2: float,
    inset_distance_m: float = 0.25,
    ndvi_threshold: float = 0.20,
    detection_source: str = "false_color",
    fit_basis: str = "component",
    search_expand: float = 2.0,
    morph_kernel_size: int = 5,
    min_contour_area_ratio: float = 0.25,
    min_overlap_ratio: float = 0.10,
    min_area_similarity: float = 0.35,
    max_contour_area_ratio: float = 2.2,
    max_side_scale_from_prior: float = 1.35,
    max_shift_px: float = 35.0,
    max_shift_ratio: float = 1.0,
    min_side_px: float = 4.0,
    contour_eps_ratio: float = 0.01,
    extent_trim_quantile: float = 0.02,
    prior_center_tolerance_scale: float = 1.6,
    prior_area_min_ratio: float = 0.55,
    prior_area_max_ratio: float = 1.70,
    return_debug_images: bool = False,
) -> tuple[np.ndarray, dict]:
    """Aggressively lock projected polygon onto canopy from false-color source.

    Workflow:
    1) Build false-color contrast map from NIR/Red/Green.
    2) Binarize + morphology cleanup to form canopy-like regions.
    3) Select target component by overlap/area/centroid criteria.
    4) Fit minimum-area rectangle directly from component/edge mask points.
    5) Apply optional inset on fitted rectangle.
    """
    meta: dict = {
        "applied": False,
        "reason": "",
        "shift_col": 0.0,
        "shift_row": 0.0,
        "selected_score": 0.0,
        "selected_overlap_ratio": 0.0,
        "selected_area_ratio": 0.0,
        "selected_centroid_distance_px": float("inf"),
        "selected_contour_area_px": 0.0,
        "rejected": False,
        "inset_applied": False,
        "inset_px": 0.0,
        "meter_per_px": float("nan"),
        "source_index": "FALSE_COLOR",
        "fit_basis": "component",
    }

    valid_pts = polygon_px[~np.isnan(polygon_px).any(axis=1)]
    if len(valid_pts) < 3:
        meta["reason"] = "fewer than 3 valid polygon vertices"
        return polygon_px.copy(), meta

    if (
        "NIR" not in reflectance_bands
        or "Red" not in reflectance_bands
        or "Green" not in reflectance_bands
    ):
        meta["reason"] = "NIR/Red/Green bands required for false-color lock"
        return polygon_px.copy(), meta

    H, W = reflectance_bands["NIR"].shape

    col_min_p = valid_pts[:, 0].min()
    col_max_p = valid_pts[:, 0].max()
    row_min_p = valid_pts[:, 1].min()
    row_max_p = valid_pts[:, 1].max()

    ctr_c = (col_min_p + col_max_p) / 2.0
    ctr_r = (row_min_p + row_max_p) / 2.0
    half_w = (col_max_p - col_min_p) / 2.0 * search_expand
    half_h = (row_max_p - row_min_p) / 2.0 * search_expand

    r_min = max(0, int(ctr_r - half_h))
    r_max = min(H, int(ctr_r + half_h) + 1)
    c_min = max(0, int(ctr_c - half_w))
    c_max = min(W, int(ctr_c + half_w) + 1)

    if r_max <= r_min or c_max <= c_min:
        meta["reason"] = "search region empty"
        return polygon_px.copy(), meta

    nir_crop = reflectance_bands["NIR"][r_min:r_max, c_min:c_max]
    red_crop = reflectance_bands["Red"][r_min:r_max, c_min:c_max]
    green_crop = reflectance_bands["Green"][r_min:r_max, c_min:c_max]
    false_color_rgb_u8 = None

    def _norm_channel(channel: np.ndarray) -> np.ndarray:
        finite = channel[np.isfinite(channel)]
        if finite.size == 0:
            return np.zeros_like(channel, dtype=np.float32)
        lo = np.percentile(finite, 2.0)
        hi = np.percentile(finite, 98.0)
        if hi - lo < 1e-9:
            return np.zeros_like(channel, dtype=np.float32)
        return np.clip((channel - lo) / (hi - lo), 0.0, 1.0)

    nir_n = _norm_channel(nir_crop)
    red_n = _norm_channel(red_crop)
    green_n = _norm_channel(green_crop)
    false_color_rgb = np.stack([nir_n, red_n, green_n], axis=-1)
    false_color_rgb_u8 = np.nan_to_num(false_color_rgb * 255.0, nan=0.0).astype(np.uint8)

    source_map = nir_n - 0.5 * (red_n + green_n)
    source_map = np.where(np.isfinite(source_map), source_map, np.nan)

    if not np.isfinite(source_map).any():
        meta["rejected"] = True
        meta["reason"] = "FALSE_COLOR invalid in search window"
        return polygon_px.copy(), meta

    source_min = np.nanmin(source_map)
    source_max = np.nanmax(source_map)
    if source_max - source_min < 1e-6:
        meta["rejected"] = True
        meta["reason"] = "FALSE_COLOR contrast too low"
        return polygon_px.copy(), meta

    source_norm = np.clip((source_map - source_min) / (source_max - source_min), 0.0, 1.0)
    source_u8 = np.nan_to_num(source_norm * 255.0, nan=0.0).astype(np.uint8)

    otsu_thr, veg_mask_u8 = cv2.threshold(
        source_u8,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    # Safety floor based on user threshold semantics (NDVI-like scale).
    floor_thr = int(np.clip((ndvi_threshold + 1.0) * 0.5 * 255.0, 0, 255))
    thr_used = max(int(otsu_thr), floor_thr)
    veg_mask_u8 = (source_u8 >= thr_used).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size),
    )
    veg_mask_u8 = cv2.morphologyEx(veg_mask_u8, cv2.MORPH_CLOSE, kernel)
    veg_mask_u8 = cv2.morphologyEx(veg_mask_u8, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        veg_mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        meta["reason"] = "no vegetation contours found"
        return polygon_px.copy(), meta

    poly_pts_local = (
        np.round(valid_pts - [c_min, r_min])
        .astype(np.int32)
        .reshape(-1, 1, 2)
    )
    polygon_mask_u8 = np.zeros((r_max - r_min, c_max - c_min), dtype=np.uint8)
    cv2.fillPoly(polygon_mask_u8, [poly_pts_local], color=255)

    expected_area_px = max(float(cv2.contourArea(poly_pts_local)), 1.0)
    poly_center_local = np.array([ctr_c - c_min, ctr_r - r_min], dtype=np.float64)

    best_contour, score_meta = _select_target_canopy_contour(
        contours=contours,
        polygon_mask_u8=polygon_mask_u8,
        expected_area_px=expected_area_px,
        poly_center_local=poly_center_local,
        min_contour_area_ratio=min_contour_area_ratio,
    )
    meta.update(score_meta)

    if best_contour is None:
        meta["reason"] = "no suitable canopy contour found"
        return polygon_px.copy(), meta

    if meta["selected_overlap_ratio"] < min_overlap_ratio:
        meta["rejected"] = True
        meta["reason"] = "canopy lock rejected: overlap too low"
        return polygon_px.copy(), meta

    if meta["selected_area_ratio"] < min_area_similarity:
        meta["rejected"] = True
        meta["reason"] = "canopy lock rejected: area similarity too low"
        return polygon_px.copy(), meta

    if meta["selected_contour_area_px"] > expected_area_px * max_contour_area_ratio:
        meta["rejected"] = True
        meta["reason"] = "canopy lock rejected: contour area too large"
        return polygon_px.copy(), meta

    component_mask_u8 = np.zeros_like(veg_mask_u8, dtype=np.uint8)
    cv2.drawContours(component_mask_u8, [best_contour], contourIdx=-1, color=255, thickness=-1)

    edge_mask_u8 = cv2.Canny(component_mask_u8, threshold1=40, threshold2=120)
    fit_basis_name = fit_basis.strip().lower()
    if fit_basis_name not in {"component", "edge"}:
        fit_basis_name = "component"
    meta["fit_basis"] = fit_basis_name

    fit_pts_rc = np.column_stack(np.where(component_mask_u8 > 0))
    if fit_basis_name == "edge":
        edge_pts_rc = np.column_stack(np.where(edge_mask_u8 > 0))
        if len(edge_pts_rc) >= 12:
            fit_pts_rc = edge_pts_rc
        else:
            fit_basis_name = "component"
            meta["fit_basis"] = fit_basis_name

    if len(fit_pts_rc) < 12:
        meta["rejected"] = True
        meta["reason"] = "component detection failed: too few component pixels"
        return polygon_px.copy(), meta

    fit_pts = np.column_stack([fit_pts_rc[:, 1], fit_pts_rc[:, 0]]).astype(np.float64)

    fit_pts_for_rect = fit_pts
    trim_q = float(np.clip(extent_trim_quantile, 0.0, 0.20))
    if trim_q > 0.0 and len(fit_pts) >= 24:
        centered = fit_pts - fit_pts.mean(axis=0, keepdims=True)
        try:
            _u, _svals, vt = np.linalg.svd(centered, full_matrices=False)
            axes = vt[:2, :]
            local = centered @ axes.T
            lo = np.percentile(local, trim_q * 100.0, axis=0)
            hi = np.percentile(local, (1.0 - trim_q) * 100.0, axis=0)
            keep = (
                (local[:, 0] >= lo[0])
                & (local[:, 0] <= hi[0])
                & (local[:, 1] >= lo[1])
                & (local[:, 1] <= hi[1])
            )
            if int(np.count_nonzero(keep)) >= 12:
                fit_pts_for_rect = fit_pts[keep]
        except np.linalg.LinAlgError:
            fit_pts_for_rect = fit_pts

    rect = cv2.minAreaRect(fit_pts_for_rect.astype(np.float32).reshape(-1, 1, 2))
    contour_pts = cv2.boxPoints(rect).astype(np.float64)
    contour_pts[:, 0] += c_min
    contour_pts[:, 1] += r_min

    if contour_eps_ratio > 0:
        contour_poly = contour_pts.astype(np.float32).reshape(-1, 1, 2)
        perimeter = cv2.arcLength(contour_poly, closed=True)
        epsilon = float(contour_eps_ratio * perimeter)
        approx = cv2.approxPolyDP(contour_poly, epsilon=epsilon, closed=True)
        if len(approx) == 4:
            contour_pts = approx[:, 0, :].astype(np.float64)

    prior_rect = cv2.minAreaRect(valid_pts.astype(np.float32).reshape(-1, 1, 2))
    corr_rect = cv2.minAreaRect(contour_pts.astype(np.float32).reshape(-1, 1, 2))

    prior_long = max(float(max(prior_rect[1][0], prior_rect[1][1])), 1.0)
    prior_short = max(float(min(prior_rect[1][0], prior_rect[1][1])), 1.0)
    corr_long = max(float(max(corr_rect[1][0], corr_rect[1][1])), 1.0)
    corr_short = max(float(min(corr_rect[1][0], corr_rect[1][1])), 1.0)

    if (
        corr_long > prior_long * max_side_scale_from_prior
        or corr_short > prior_short * max_side_scale_from_prior
    ):
        meta["rejected"] = True
        meta["reason"] = "canopy lock rejected: side exceeds prior-size cap"
        return polygon_px.copy(), meta

    prior_center = np.array(prior_rect[0], dtype=np.float64)
    corr_center = np.array(corr_rect[0], dtype=np.float64)
    center_dist = float(np.linalg.norm(corr_center - prior_center))
    prior_diag = float(np.hypot(prior_long, prior_short))
    if center_dist > prior_diag * prior_center_tolerance_scale:
        meta["rejected"] = True
        meta["reason"] = "canopy lock rejected: center drift too large vs prior"
        return polygon_px.copy(), meta

    prior_area = max(float(cv2.contourArea(valid_pts.astype(np.float32).reshape(-1, 1, 2))), 1.0)
    corr_area = max(float(cv2.contourArea(contour_pts.astype(np.float32).reshape(-1, 1, 2))), 1.0)
    area_ratio_prior = corr_area / prior_area
    if area_ratio_prior < prior_area_min_ratio or area_ratio_prior > prior_area_max_ratio:
        meta["rejected"] = True
        meta["reason"] = "canopy lock rejected: area out of prior loose bounds"
        return polygon_px.copy(), meta

    corrected = contour_pts.copy()
    meta["shift_col"] = 0.0
    meta["shift_row"] = 0.0

    meter_per_px = _estimate_meter_per_pixel(polygon_px, polygon_area_m2)
    meta["meter_per_px"] = meter_per_px

    if np.isfinite(meter_per_px) and meter_per_px > 0 and inset_distance_m > 0:
        inset_px = float(inset_distance_m / meter_per_px)
        corrected, inset_px_used, inset_applied = _inset_polygon_by_rect_axes(
            polygon_px=corrected,
            inset_px=inset_px,
            min_side_px=min_side_px,
        )
        if inset_applied:
            meta["inset_applied"] = True
            meta["inset_px"] = inset_px_used
        else:
            meta["reason"] = "inset skipped due very small side length"
    else:
        if inset_distance_m <= 0:
            meta["reason"] = "inset skipped (distance <= 0)"
        else:
            meta["reason"] = "inset skipped due invalid meter_per_px"

    meta["applied"] = True
    if not meta["reason"]:
        meta["reason"] = f"canopy lock applied from {meta['source_index']} edges"

    if return_debug_images:
        meta["debug_images"] = {
            "row_min": int(r_min),
            "row_max": int(r_max),
            "col_min": int(c_min),
            "col_max": int(c_max),
            "source_map_u8": source_u8,
            "false_color_rgb_u8": false_color_rgb_u8,
            "binary_mask_u8": veg_mask_u8,
            "component_mask_u8": component_mask_u8,
            "edge_mask_u8": edge_mask_u8,
            "threshold_used": int(thr_used),
            "fit_basis": meta["fit_basis"],
        }

    logger.debug(
        "Canopy lock applied (FALSE_COLOR; score=%.3f, overlap=%.3f, area_ratio=%.3f).",
        meta["selected_score"],
        meta["selected_overlap_ratio"],
        meta["selected_area_ratio"],
    )
    return corrected, meta
