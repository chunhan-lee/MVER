"""
03_geolocation/footprint.py
===========================
Compute the ground footprint polygon for a single DJI M3M capture.

Given the camera's GPS position, gimbal attitude, image dimensions, and sensor
parameters, this module projects the four image corners onto a flat ground
plane using perspective projection.

Flat-earth assumption: terrain is horizontal at the camera's AGL altitude.
Coordinate output: UTM (default EPSG:32632, configurable).

Typical usage
-------------
    from pipeline.geolocation.footprint import compute_footprint

    result = compute_footprint(
        lat=48.123, lon=11.456,
        altitude_agl=25.0,
        gimbal_pitch=-90.0, gimbal_yaw=30.0, gimbal_roll=0.0,
        image_width=2592, image_height=1944,
        focal_length_px=2170.0, pixel_size_m=2.0e-6,
        epsg=32632,
    )
    polygon = result.footprint   # Shapely Polygon in UTM 32N
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon

logger = logging.getLogger(__name__)

__all__ = [
    "FootprintResult",
    "compute_footprint",
    "batch_compute_footprints",
]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class FootprintResult:
    """Ground footprint and derived metadata for one M3M capture."""

    footprint: Polygon
    """Shapely Polygon representing the ground coverage in the target CRS."""

    center_e: float
    """UTM easting of the camera nadir point [m]."""

    center_n: float
    """UTM northing of the camera nadir point [m]."""

    center_lat: float
    """WGS84 latitude of the camera position [°]."""

    center_lon: float
    """WGS84 longitude of the camera position [°]."""

    vza_deg: float
    """View Zenith Angle [°]; 0 = looking straight down."""

    gsd_m: float
    """Ground Sample Distance at nadir [m/px]."""

    altitude_agl: float
    """Flight altitude above ground level [m]."""

    epsg: int
    """EPSG code of the output CRS."""


# ---------------------------------------------------------------------------
# Rotation matrix
# ---------------------------------------------------------------------------


def _rotation_cam_to_enu(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """
    Build a 3×3 rotation matrix from camera frame to ENU world frame.

    Camera frame (OpenCV / DJI convention):
        X_cam = image right  (column direction, positive right)
        Y_cam = image down   (row direction, positive down)
        Z_cam = optical axis (positive toward scene)

    World frame: ENU (East, North, Up).

    DJI M3M gimbal convention:
        Pitch -90° → nadir (camera looks straight down).
        Yaw    0°  → North, clockwise positive.
        Roll   0°  → level.

    Derivation
    ----------
    For a nadir camera (pitch = -90°) with heading ψ:
        X_cam →  (cos ψ, -sin ψ, 0)  in ENU  [East  when ψ = 0°]
        Y_cam → (-sin ψ, -cos ψ, 0)  in ENU  [South when ψ = 0°]
        Z_cam →  (0, 0, -1)          in ENU  [Down]

    Off-nadir is handled by a pitch correction Rx(p) where p = pitch + 90°
    (0° = nadir, 90° = horizontal), and a roll correction Rz(φ).

    Parameters
    ----------
    yaw_deg : float
        GimbalYawDegree — clockwise degrees from North.
    pitch_deg : float
        GimbalPitchDegree — degrees; -90 = nadir, 0 = horizontal.
    roll_deg : float
        GimbalRollDegree — degrees; 0 = level.

    Returns
    -------
    np.ndarray, shape (3, 3)
        R such that v_ENU = R @ v_cam.
    """
    yaw  = np.radians(yaw_deg)
    p    = np.radians(pitch_deg + 90.0)   # 0 = nadir, 90 = horizontal
    roll = np.radians(roll_deg)

    # Nadir baseline: yaw rotation only.
    # Columns = ENU directions of X_cam, Y_cam, Z_cam when pitch = nadir.
    R_nadir = np.array([
        [ np.cos(yaw),  -np.sin(yaw),  0.0],
        [-np.sin(yaw),  -np.cos(yaw),  0.0],
        [ 0.0,           0.0,         -1.0],
    ], dtype=np.float64)

    # Pitch correction: rotate around X_cam axis.
    # p > 0 tilts Z_cam from Down toward North (forward along drone heading).
    Rx_p = np.array([
        [1.0,  0.0,          0.0       ],
        [0.0,  np.cos(p),   -np.sin(p) ],
        [0.0,  np.sin(p),    np.cos(p) ],
    ], dtype=np.float64)

    # Roll correction: rotate around Z_cam axis (optical axis).
    Rz_r = np.array([
        [np.cos(roll), -np.sin(roll), 0.0],
        [np.sin(roll),  np.cos(roll), 0.0],
        [0.0,           0.0,          1.0],
    ], dtype=np.float64)

    return R_nadir @ Rx_p @ Rz_r


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------


def compute_footprint(
    lat: float,
    lon: float,
    altitude_agl: float,
    gimbal_pitch: float,
    gimbal_yaw: float,
    gimbal_roll: float,
    image_width: int,
    image_height: int,
    focal_length_px: float,
    pixel_size_m: float,
    principal_cx: float | None = None,
    principal_cy: float | None = None,
    focal_length_x: float | None = None,
    focal_length_y: float | None = None,
    epsg: int = 32632,
) -> FootprintResult:
    """
    Compute the ground footprint polygon for one M3M capture.

    Uses perspective projection with a flat-earth, horizontal ground plane.
    The output polygon is in the specified UTM CRS.

    Parameters
    ----------
    lat : float
        GPS latitude [degrees, WGS84].
    lon : float
        GPS longitude [degrees, WGS84].
    altitude_agl : float
        Camera altitude above ground level [m]; must be > 0.
    gimbal_pitch : float
        GimbalPitchDegree: -90 = nadir, 0 = horizontal.
    gimbal_yaw : float
        GimbalYawDegree: degrees clockwise from North.
    gimbal_roll : float
        GimbalRollDegree: degrees; positive = right side down.
    image_width : int
        Image width in pixels.
    image_height : int
        Image height in pixels.
    focal_length_px : float
        Calibrated focal length [pixels] (``CalibratedFocalLength`` XMP tag).
    pixel_size_m : float
        Physical pixel pitch [metres]; 2.0e-6 m for M3M multispectral.
    principal_cx : float or None
        Actual principal-point X [pixels] in the dewarped image.
        From DewarpData: ``CalibratedOpticalCenterX + dewarp_cx``.
        Defaults to ``image_width / 2`` when *None*.
    principal_cy : float or None
        Actual principal-point Y [pixels] in the dewarped image.
        From DewarpData: ``CalibratedOpticalCenterY + dewarp_cy``.
        Defaults to ``image_height / 2`` when *None*.
    focal_length_x : float or None
        Focal length along X axis [pixels] from DewarpData *fx*.
        Defaults to *focal_length_px* when *None*.
    focal_length_y : float or None
        Focal length along Y axis [pixels] from DewarpData *fy*.
        Defaults to *focal_length_px* when *None*.
    epsg : int
        EPSG code of the output CRS (default 32632 = WGS84/UTM Zone 32N).

    Returns
    -------
    FootprintResult
        Footprint polygon, centre coordinates, VZA, and GSD.

    Raises
    ------
    ValueError
        If ``altitude_agl`` is not positive.
    """
    if altitude_agl <= 0.0:
        raise ValueError(f"altitude_agl must be > 0, got {altitude_agl}")

    # ---- GPS → UTM --------------------------------------------------------
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    cam_e, cam_n = transformer.transform(lon, lat)

    # ---- Camera intrinsics (prefer dewarp-corrected values) --------
    cx = principal_cx if principal_cx is not None else image_width / 2.0
    cy = principal_cy if principal_cy is not None else image_height / 2.0
    fx = focal_length_x if focal_length_x is not None else focal_length_px
    fy = focal_length_y if focal_length_y is not None else focal_length_px

    # GSD [m/px] = altitude / effective_focal_length (geometric mean)
    f_eff = (fx * fy) ** 0.5
    gsd_m = altitude_agl / f_eff

    vza_deg = abs(90.0 + gimbal_pitch)

    # ---- Rotation matrix --------------------------------------------------
    # local import: plot_extraction imports this package at module level
    from pipeline.plot_extraction.image_geo import grid_yaw_deg

    R = _rotation_cam_to_enu(grid_yaw_deg(gimbal_yaw, lat, lon, epsg), gimbal_pitch, gimbal_roll)

    # ---- Project 4 image corners to ground --------------------------------
    # Corner order: TL, TR, BR, BL (counter-clockwise in image space)
    corners_px: list[tuple[float, float]] = [
        (0.0,               0.0               ),   # top-left
        (float(image_width), 0.0              ),   # top-right
        (float(image_width), float(image_height)), # bottom-right
        (0.0,               float(image_height)),  # bottom-left
    ]

    ground_coords: list[tuple[float, float]] = []

    for u, v in corners_px:
        # Ray in camera frame (homogeneous, Z = 1 plane convention)
        d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])

        # Rotate to ENU world frame
        d_enu = R @ d_cam   # (East, North, Up) components

        # Intersect with ground plane (Up = 0 in ENU).
        # Camera is at Up = altitude_agl above ground.
        # Parametric ray: (cam_e, cam_n, altitude_agl) + t * d_enu
        # Ground when Up-component = 0: altitude_agl + t * d_enu[2] = 0
        dz = d_enu[2]
        if dz >= 0.0:
            # Ray points upward or horizontally — no ground intersection.
            logger.warning(
                "Ray for corner (%.0f, %.0f) does not hit ground "
                "(d_enu_z = %.4f); using camera nadir as fallback.",
                u, v, dz,
            )
            ground_coords.append((cam_e, cam_n))
            continue

        t = -altitude_agl / dz
        ground_e = cam_e + t * d_enu[0]
        ground_n = cam_n + t * d_enu[1]
        ground_coords.append((ground_e, ground_n))

    footprint = Polygon(ground_coords)

    return FootprintResult(
        footprint=footprint,
        center_e=cam_e,
        center_n=cam_n,
        center_lat=lat,
        center_lon=lon,
        vza_deg=vza_deg,
        gsd_m=gsd_m,
        altitude_agl=altitude_agl,
        epsg=epsg,
    )


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------


def batch_compute_footprints(
    metadata_df,
    image_width: int = 2592,
    image_height: int = 1944,
    focal_length_px: float = 2170.0,
    pixel_size_m: float = 2.0e-6,
    epsg: int = 32632,
) -> list[FootprintResult]:
    """
    Compute footprints for all captures in a metadata DataFrame.

    Parameters
    ----------
    metadata_df : pd.DataFrame
        One row per capture, with columns:
        ``GpsLatitude``, ``GpsLongitude``, ``RelativeAltitude``
        (or ``AbsoluteAltitude``), ``GimbalPitchDegree``,
        ``GimbalYawDegree``, ``GimbalRollDegree``.
        If ``nir_CalibratedFocalLength`` is present, it overrides the default
        ``focal_length_px`` per capture.
        If ``nir_hmat_0..8`` are present the frame was band-aligned and the
        designed camera is used.  Otherwise ``dewarp_fx/fy/cx/cy`` and
        ``nir_CalibratedOpticalCenterX/Y``, when present, give the lens
        intrinsics.
    image_width, image_height : int
        Sensor resolution in pixels.
    focal_length_px : float
        Default calibrated focal length [pixels].
    pixel_size_m : float
        Physical pixel pitch [metres].
    epsg : int
        EPSG code of the output CRS.

    Returns
    -------
    list[FootprintResult]
        One result per successfully processed capture.
    """
    results: list[FootprintResult] = []
    n_total = len(metadata_df)

    for _, row in metadata_df.iterrows():
        lat   = row.get("GpsLatitude")
        lon   = row.get("GpsLongitude")
        alt   = row.get("RelativeAltitude") or row.get("AbsoluteAltitude")
        pitch = row.get("GimbalPitchDegree", -90.0)
        yaw   = row.get("GimbalYawDegree",    0.0)
        roll  = row.get("GimbalRollDegree",   0.0)
        fl    = row.get("nir_CalibratedFocalLength") or focal_length_px

        # Dewarp-corrected intrinsics (if available in metadata)
        dw_fx  = row.get("dewarp_fx")
        dw_fy  = row.get("dewarp_fy")
        dw_cx  = row.get("dewarp_cx")
        dw_cy  = row.get("dewarp_cy")
        opt_cx = row.get("nir_CalibratedOpticalCenterX")
        opt_cy = row.get("nir_CalibratedOpticalCenterY")

        # 計算實際 principal point: OpticalCenter + dewarp offset
        p_cx = (
            float(opt_cx) + float(dw_cx)
            if dw_cx is not None and opt_cx is not None
            else None
        )
        p_cy = (
            float(opt_cy) + float(dw_cy)
            if dw_cy is not None and opt_cy is not None
            else None
        )
        f_x = float(dw_fx) if dw_fx is not None else None
        f_y = float(dw_fy) if dw_fy is not None else None

        # A band-aligned frame is DJI's designed camera, not this lens
        # (see plot_extraction/image_geo.resolve_intrinsics).
        if all(pd.notna(row.get(f"nir_hmat_{i}")) for i in range(9)):
            p_cx = p_cy = f_x = f_y = None

        # Skip if any required field is missing
        if any(
            v is None or (isinstance(v, float) and np.isnan(float(v)))
            for v in [lat, lon, alt]
        ):
            logger.warning(
                "Missing GPS/altitude for capture %s — skipping.",
                row.get("CaptureUUID", "?"),
            )
            continue

        try:
            fp = compute_footprint(
                lat=float(lat),
                lon=float(lon),
                altitude_agl=float(alt),
                gimbal_pitch=float(pitch) if pitch is not None else -90.0,
                gimbal_yaw=float(yaw)   if yaw   is not None else  0.0,
                gimbal_roll=float(roll) if roll  is not None else  0.0,
                image_width=image_width,
                image_height=image_height,
                focal_length_px=float(fl),
                pixel_size_m=pixel_size_m,
                principal_cx=p_cx,
                principal_cy=p_cy,
                focal_length_x=f_x,
                focal_length_y=f_y,
                epsg=epsg,
            )
            results.append(fp)
        except Exception as exc:
            logger.error(
                "compute_footprint failed for %s: %s",
                row.get("CaptureUUID", "?"), exc,
            )

    logger.info(
        "Computed %d footprints from %d captures (%d skipped/failed).",
        len(results), n_total, n_total - len(results),
    )
    return results
