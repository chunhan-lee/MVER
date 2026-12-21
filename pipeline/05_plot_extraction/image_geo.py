"""
05_plot_extraction/image_geo.py
================================
Inverse perspective projection: UTM ground coordinates -> image pixel coordinates.

This is the inverse of the forward projection in ``03_geolocation/footprint.py``.
Given a camera's position and gimbal orientation, convert ground points
(UTM easting, northing) to pixel coordinates (column, row) in the image plane.

Also provides polygon projection and rasterization utilities for creating
plot boundary masks in image space.

Typical usage
-------------
    from pipeline.plot_extraction.image_geo import (
        CameraParams, ground_to_pixel, project_polygon_to_pixels,
        rasterize_polygon_mask,
    )

    params = CameraParams(cam_e=..., cam_n=..., ...)
    col, row = ground_to_pixel(easting, northing, params)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from pyproj import Proj
from shapely.geometry import Polygon

logger = logging.getLogger(__name__)

__all__ = [
    "grid_yaw_deg",
    "CameraParams",
    "resolve_intrinsics",
    "ground_to_pixel",
    "ground_to_pixel_batch",
    "project_polygon_to_pixels",
    "rasterize_polygon_mask",
]


# ---------------------------------------------------------------------------
# Camera parameters container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraParams:
    """Camera position, orientation, and intrinsics for one capture.

    Attributes
    ----------
    cam_e : float
        Camera nadir easting in the projected CRS [m].
    cam_n : float
        Camera nadir northing in the projected CRS [m].
    altitude_agl : float
        Flight altitude above ground level [m].
    gimbal_pitch : float
        GimbalPitchDegree: -90 = nadir, 0 = horizontal.
    gimbal_yaw : float
        Yaw clockwise from the grid north of the projected CRS (see
        :func:`grid_yaw_deg`), not the true-north GimbalYawDegree.
    gimbal_roll : float
        GimbalRollDegree: 0 = level.
    image_width : int
        Image width [pixels].
    image_height : int
        Image height [pixels].
    focal_length_px : float
        Calibrated focal length [pixels].  Used as fallback when
        *focal_length_x* / *focal_length_y* are not provided.
    principal_cx : float or None
        Actual principal-point X in the dewarped image [pixels].
        From DewarpData: ``CalibratedOpticalCenterX + dewarp_cx``.
        Defaults to ``image_width / 2`` when *None*.
    principal_cy : float or None
        Actual principal-point Y in the dewarped image [pixels].
        From DewarpData: ``CalibratedOpticalCenterY + dewarp_cy``.
        Defaults to ``image_height / 2`` when *None*.
    focal_length_x : float or None
        Focal length along the X (column) axis [pixels] from DewarpData *fx*.
        Defaults to *focal_length_px* when *None*.
    focal_length_y : float or None
        Focal length along the Y (row) axis [pixels] from DewarpData *fy*.
        Defaults to *focal_length_px* when *None*.
    h_matrix : np.ndarray or None
        3x3 CalibratedHMatrix that band alignment (Step 2.3) warped this frame
        with.  Its presence marks the frame as DJI's designed image plane:
        projection then uses the designed camera (image centre,
        *focal_length_px*) and ignores the lens intrinsics above.  The matrix
        itself is never applied to projected points.  ``None`` = the frame is
        only dewarped, so the lens intrinsics apply.
    """

    cam_e: float
    cam_n: float
    altitude_agl: float
    gimbal_pitch: float
    gimbal_yaw: float
    gimbal_roll: float
    image_width: int
    image_height: int
    focal_length_px: float
    principal_cx: float | None = None
    principal_cy: float | None = None
    focal_length_x: float | None = None
    focal_length_y: float | None = None
    h_matrix: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate h_matrix shape if provided."""
        if self.h_matrix is not None:
            h = np.asarray(self.h_matrix)
            if h.shape != (3, 3):
                raise ValueError(
                    f"h_matrix must be (3, 3), got {h.shape}"
                )
            # frozen dataclass — use object.__setattr__ for validation copy
            object.__setattr__(self, "h_matrix", h.astype(np.float64))


# ---------------------------------------------------------------------------
# Rotation matrix (matches 03_geolocation/footprint.py::_rotation_cam_to_enu)
# ---------------------------------------------------------------------------


def _rotation_cam_to_enu(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """Build 3x3 rotation matrix: camera frame -> ENU world frame.

    Identical to ``03_geolocation/footprint.py::_rotation_cam_to_enu``.
    Duplicated here to avoid coupling with private API.

    Camera frame (OpenCV / DJI): X=right, Y=down, Z=optical axis.
    World frame: ENU (East, North, Up).

    Returns R such that ``v_ENU = R @ v_cam``.
    """
    yaw = np.radians(yaw_deg)
    p = np.radians(pitch_deg + 90.0)  # 0 = nadir, 90 = horizontal
    roll = np.radians(roll_deg)

    R_nadir = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [-np.sin(yaw), -np.cos(yaw), 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)

    Rx_p = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(p), -np.sin(p)],
        [0.0, np.sin(p), np.cos(p)],
    ], dtype=np.float64)

    Rz_r = np.array([
        [np.cos(roll), -np.sin(roll), 0.0],
        [np.sin(roll), np.cos(roll), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    return R_nadir @ Rx_p @ Rz_r


# ---------------------------------------------------------------------------
# Resolve actual camera intrinsics
# ---------------------------------------------------------------------------


def resolve_intrinsics(
    params: CameraParams,
) -> tuple[float, float, float, float]:
    """Resolve actual (cx, cy, fx, fy) from *params*.

    A band-aligned frame (*h_matrix* set) is the designed camera: DJI's
    CalibratedHMatrix maps the real image plane into the designed one, whose
    centre is the image centre and whose focal length is
    ``CalibratedFocalLength``.  Otherwise the dewarp values are used when
    available, falling back to the same designed values.

    Returns
    -------
    tuple[float, float, float, float]
        ``(cx, cy, fx, fy)`` — principal point and per-axis focal lengths.
    """
    if params.h_matrix is not None:
        # The gimbal angles describe the designed axis, not this lens: projecting
        # with DewarpData and then applying H left a fixed ~0.6 deg offset.
        return (params.image_width / 2.0, params.image_height / 2.0,
                params.focal_length_px, params.focal_length_px)

    cx = (
        params.principal_cx
        if params.principal_cx is not None
        else params.image_width / 2.0
    )
    cy = (
        params.principal_cy
        if params.principal_cy is not None
        else params.image_height / 2.0
    )
    fx = (
        params.focal_length_x
        if params.focal_length_x is not None
        else params.focal_length_px
    )
    fy = (
        params.focal_length_y
        if params.focal_length_y is not None
        else params.focal_length_px
    )
    return cx, cy, fx, fy


# ---------------------------------------------------------------------------
# Single-point inverse projection
# ---------------------------------------------------------------------------


def grid_yaw_deg(yaw_deg: float, latitude: float, longitude: float, epsg: int = 32632) -> float:
    """Convert a true-north yaw into a yaw relative to the grid north of *epsg*.

    ``GimbalYawDegree`` is measured from true north, while plot polygons and
    camera positions are in a projected CRS whose north differs by the meridian
    convergence (about 1.5 deg at 10.9 E in UTM 32N).

    Args:
        yaw_deg: Clockwise degrees from true north.
        latitude: Camera latitude [deg].
        longitude: Camera longitude [deg].
        epsg: Projected CRS of the camera position.

    Returns:
        Clockwise degrees from grid north; *yaw_deg* unchanged if the position
        is missing.
    """
    if not (np.isfinite(latitude) and np.isfinite(longitude)):
        return yaw_deg
    factors = Proj(f"EPSG:{epsg}").get_factors(longitude, latitude)
    return yaw_deg - factors.meridian_convergence


def ground_to_pixel(
    easting: float,
    northing: float,
    params: CameraParams,
) -> tuple[float, float]:
    """Project a UTM ground point to image pixel coordinates.

    Parameters
    ----------
    easting : float
        UTM easting of the ground point [m].
    northing : float
        UTM northing of the ground point [m].
    params : CameraParams
        Camera position, orientation, and intrinsics.

    Returns
    -------
    tuple[float, float]
        ``(col, row)`` in pixel coordinates (fractional).
        Returns ``(NaN, NaN)`` if the point is behind the camera.
    """
    R = _rotation_cam_to_enu(
        params.gimbal_yaw, params.gimbal_pitch, params.gimbal_roll,
    )
    R_inv = R.T  # 正交矩陣的逆等於轉置

    # ENU 方向向量：相機 → 地面點
    d_enu = np.array([
        easting - params.cam_e,
        northing - params.cam_n,
        -params.altitude_agl,
    ])

    # 轉換到相機座標系
    d_cam = R_inv @ d_enu

    if d_cam[2] <= 0.0:
        return (np.nan, np.nan)

    cx, cy, fx, fy = resolve_intrinsics(params)

    col = d_cam[0] / d_cam[2] * fx + cx
    row = d_cam[1] / d_cam[2] * fy + cy

    return (float(col), float(row))


# ---------------------------------------------------------------------------
# Batch inverse projection
# ---------------------------------------------------------------------------


def ground_to_pixel_batch(
    eastings: np.ndarray,
    northings: np.ndarray,
    params: CameraParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Project multiple UTM ground points to pixel coordinates (vectorised).

    Parameters
    ----------
    eastings : np.ndarray, shape (N,)
        UTM eastings [m].
    northings : np.ndarray, shape (N,)
        UTM northings [m].
    params : CameraParams
        Camera position, orientation, and intrinsics.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(cols, rows)`` arrays, shape (N,).  Points behind the camera
        are set to NaN.
    """
    eastings = np.asarray(eastings, dtype=np.float64)
    northings = np.asarray(northings, dtype=np.float64)
    n = len(eastings)

    R = _rotation_cam_to_enu(
        params.gimbal_yaw, params.gimbal_pitch, params.gimbal_roll,
    )
    R_inv = R.T

    # (N, 3) direction vectors in ENU
    d_enu = np.column_stack([
        eastings - params.cam_e,
        northings - params.cam_n,
        np.full(n, -params.altitude_agl),
    ])

    # Transform to camera frame: (3, 3) @ (3, N) -> (3, N) -> (N, 3)
    d_cam = (R_inv @ d_enu.T).T

    cx, cy, fx, fy = resolve_intrinsics(params)

    valid = d_cam[:, 2] > 0.0
    cols = np.full(n, np.nan)
    rows = np.full(n, np.nan)

    cols[valid] = d_cam[valid, 0] / d_cam[valid, 2] * fx + cx
    rows[valid] = d_cam[valid, 1] / d_cam[valid, 2] * fy + cy

    return cols, rows


# ---------------------------------------------------------------------------
# Polygon projection and rasterization
# ---------------------------------------------------------------------------


def project_polygon_to_pixels(
    polygon: Polygon,
    params: CameraParams,
) -> np.ndarray:
    """Project a Shapely polygon's vertices to pixel coordinates.

    Parameters
    ----------
    polygon : Polygon
        Ground polygon in the same projected CRS as *params*.
    params : CameraParams
        Camera position, orientation, and intrinsics.

    Returns
    -------
    np.ndarray, shape (N, 2)
        Pixel coordinates ``[[col, row], ...]`` for each polygon vertex.
        Vertices behind the camera are NaN.
    """
    coords = np.array(polygon.exterior.coords[:-1])  # 排除閉合點
    cols, rows = ground_to_pixel_batch(coords[:, 0], coords[:, 1], params)
    return np.column_stack([cols, rows])


def rasterize_polygon_mask(
    pixel_coords: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Create a boolean mask from polygon pixel coordinates.

    Parameters
    ----------
    pixel_coords : np.ndarray, shape (N, 2)
        Polygon vertices as ``[[col, row], ...]``.
    image_width : int
        Output mask width [pixels].
    image_height : int
        Output mask height [pixels].

    Returns
    -------
    np.ndarray, shape (image_height, image_width), dtype bool
        True for pixels inside the polygon.
    """
    if np.any(np.isnan(pixel_coords)):
        logger.warning("Polygon has NaN vertices; mask may be incomplete.")
        pixel_coords = pixel_coords[~np.isnan(pixel_coords).any(axis=1)]

    if len(pixel_coords) < 3:
        logger.warning("Fewer than 3 valid vertices; returning empty mask.")
        return np.zeros((image_height, image_width), dtype=bool)

    mask = np.zeros((image_height, image_width), dtype=np.uint8)

    # cv2.fillPoly 需要 (x, y) = (col, row) 的 int32 陣列
    pts = np.round(pixel_coords).astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 1)

    return mask.astype(bool)
