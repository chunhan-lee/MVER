"""MVER's Step 1 table for Altum-PT captures: one row per capture with the DJI-style columns.

MVER's geometry reads a gimbal yaw/pitch/roll (pitch -90 = nadir, roll = spin about the
optical axis), the height above ground and the dewarped intrinsics.  The Altum has
neither a gimbal nor a height record, so:

* the airframe attitude (XMP Yaw/Pitch/Roll) becomes a rotation matrix and is rewritten as
  the equivalent DJI yaw/pitch/roll, so VZA is the real off-nadir angle;
* ``RelativeAltitude`` is the GPS height minus the ground height of an external DEM.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.cameras.micasense_altum.calibration import ideal_camera
from pipeline.cameras.micasense_altum.captures import list_captures, read_capture, tilt_deg

__all__ = ["Attitude", "rotation_enu", "dji_angles", "ground_height", "build_metadata"]


class Attitude:
    """How the XMP Yaw/Pitch/Roll map onto a camera-to-ENU rotation.

    ``R = R_nadir(yaw_sign*yaw + yaw_offset) @ Rx(pitch_sign*pitch) @ Ry(roll_sign*roll)``
    (or Ry before Rx with ``roll_first``).  The tags are in Pix4D's ``Camera`` namespace and the
    defaults are Pix4D's published definition (see ``test_cameras.py``); the
    attitude was cross-checked against SfM camera poses.
    """

    def __init__(self, yaw_sign: float = 1.0, yaw_offset: float = 0.0, pitch_sign: float = 1.0,
                 roll_sign: float = -1.0, roll_first: bool = False, boresight: tuple = (0.0, 0.0, 0.0)):
        self.yaw_sign, self.yaw_offset, self.pitch_sign, self.roll_sign, self.roll_first = (
            yaw_sign, yaw_offset, pitch_sign, roll_sign, roll_first)
        # camera-frame rotation vector (deg) between the IMU attitude and the optical axis:
        # a property of how the sensor is mounted, so it is measured once and then fixed
        self.boresight = tuple(float(v) for v in boresight)


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _nadir(yaw_deg: float) -> np.ndarray:
    y = np.radians(yaw_deg)
    return np.array([[np.cos(y), -np.sin(y), 0], [-np.sin(y), -np.cos(y), 0], [0, 0, -1.0]])


def rotation_enu(yaw: float, pitch: float, roll: float, conv: Attitude) -> np.ndarray:
    """Camera (x right, y down, z forward) to ENU."""
    rp, rr = _rx(np.radians(conv.pitch_sign * pitch)), _ry(np.radians(conv.roll_sign * roll))
    tilt = rr @ rp if conv.roll_first else rp @ rr
    R = _nadir(conv.yaw_sign * yaw + conv.yaw_offset) @ tilt
    if any(conv.boresight):
        import cv2

        R = R @ cv2.Rodrigues(np.radians(np.asarray(conv.boresight, float)))[0]
    return R


def dji_angles(R: np.ndarray) -> tuple[float, float, float]:
    """The DJI ``(yaw, pitch, roll)`` whose ``R_nadir(yaw) @ Rx(pitch + 90) @ Rz(roll)`` equals ``R``.

    ``R_nadir(yaw) = Rw(yaw) @ diag(1, -1, -1)``; the optical axis ``d = R e_z`` fixes the yaw
    (direction of the tilt) and the pitch, the remaining spin about the axis is the roll.
    """
    d = R[:, 2]
    yaw = np.arctan2(d[0], d[1])
    p = np.arctan2(np.hypot(d[0], d[1]), -d[2])
    Rw_inv = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    M = _rx(-p) @ np.diag([1.0, -1.0, -1.0]) @ Rw_inv @ R
    roll = np.arctan2(M[1, 0], M[0, 0])
    return float(np.degrees(yaw) % 360.0), float(np.degrees(p) - 90.0), float(np.degrees(roll))


def ground_height(dem: Path) -> float:
    """Median DEM height (the reference of the external ground)."""
    import rasterio

    with rasterio.open(dem) as src:
        z = src.read(1, out_shape=(max(src.height // 8, 1), max(src.width // 8, 1)), masked=True)
    return float(np.ma.median(z))


def build_metadata(raw_dir: Path, ground_m: float, conv: Attitude) -> pd.DataFrame:
    """One row per captured frame that has a position fix (the ground frames have none)."""
    rows = []
    for cid, paths in list_captures(raw_dir).items():
        c = read_capture(paths)
        if c["xy_acc"] <= 0:
            continue
        R = rotation_enu(c["yaw"], c["pitch"], c["roll"], conv)
        yaw, pitch, roll = dji_angles(R)
        K = ideal_camera(c["bands"]["NIR"])
        row: dict[str, Any] = {
            "capture_idx": cid, "CaptureUUID": c["capture_id"], "GpsLatitude": c["lat"], "GpsLongitude": c["lon"],
            "AbsoluteAltitude": c["alt"], "RelativeAltitude": c["alt"] - ground_m,
            "GimbalYawDegree": yaw, "GimbalPitchDegree": pitch, "GimbalRollDegree": roll,
            "FlightXSpeed": 0.0, "FlightYSpeed": 0.0, "RtkFlag": 50, "RtkStdLat": c["xy_acc"], "RtkStdLon": c["xy_acc"],
            "RtkStdHgt": c["z_acc"], "SurveyingMode": 1, "FLAG_RTK": 0, "FLAG_SURVEY": 0,
            "VZA_deg": abs(90.0 + pitch), "tilt_deg": tilt_deg(c["pitch"], c["roll"]), "time": c["time"],
            "dewarp_fx": K[0, 0], "dewarp_fy": K[1, 1], "dewarp_cx": K[0, 2], "dewarp_cy": K[1, 2],
            "nir_CalibratedOpticalCenterX": 0.0, "nir_CalibratedOpticalCenterY": 0.0,
            "nir_CalibratedFocalLength": K[0, 0], "xmp_yaw": c["yaw"], "xmp_pitch": c["pitch"], "xmp_roll": c["roll"],
        }
        for name, prefix in (("Green", "green"), ("Red", "red"), ("RedEdge", "re"), ("NIR", "nir")):
            b = c["bands"][name]
            row[f"{prefix}_Irradiance"] = b["e_horizontal"]
            row[f"{prefix}_ExposureTime"] = b["exposure_s"]
            row[f"{prefix}_SensorGain"] = b["gain"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("capture_idx").reset_index(drop=True)
