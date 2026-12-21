"""
02_calibration/dewarp.py
========================
Lens distortion correction (dewarping) for DJI M3M multispectral images.

DJI official formula (Mavic 3M Image Processing Guide v1.0, p. 9):

Camera Intrinsic Matrix K:
    K = | fx   0   CenterX + cx |
        |  0  fy   CenterY + cy |
        |  0   0        1       |

where:
  - fx, fy  : focal lengths in pixels (from DewarpData)
  - cx, cy  : principal point offsets in pixels (from DewarpData)
  - CenterX : CalibratedOpticalCenterX (= 1296 for M3M, i.e. W/2)
  - CenterY : CalibratedOpticalCenterY (= 972  for M3M, i.e. H/2)

Distortion coefficients (OpenCV Brown-Conrady model):
    dist = [k1, k2, p1, p2, k3]

Correction uses cv2.undistort(image, K, dist_coeffs).

Each band carries its own DewarpData with independent fx/fy/cx/cy and
distortion coefficients.  Do NOT share one band's parameters with another.

Pre-computed remap approach (recommended for batch processing):

    map1, map2 = build_dewarp_maps(dewarp_params, center_x, center_y, H, W)
    corrected  = apply_dewarp_from_maps(image, map1, map2)

Single-image approach (simpler, same result):

    K    = build_camera_matrix(dewarp_params, center_x, center_y)
    dist = build_distortion_coeffs(dewarp_params)
    corrected = apply_dewarp(image, K, dist)

Convenience wrapper:

    corrected = apply_dewarp_from_meta(image, band_meta)
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Build camera intrinsics
# ---------------------------------------------------------------------------


def build_camera_matrix(
    dewarp_params: dict[str, float],
    center_x: float,
    center_y: float,
) -> np.ndarray:
    """
    Construct the 3x3 camera intrinsic matrix from DewarpData.

    Per the DJI M3M Image Processing Guide (p. 9):

        K = | fx   0   CenterX + cx |
            |  0  fy   CenterY + cy |
            |  0   0        1       |

    Parameters
    ----------
    dewarp_params : dict
        Parsed DewarpData dict with keys 'fx', 'fy', 'cx', 'cy'.
    center_x : float
        CalibratedOpticalCenterX [pixels] (nominal image centre, e.g. 1296).
    center_y : float
        CalibratedOpticalCenterY [pixels] (nominal image centre, e.g.  972).

    Returns
    -------
    np.ndarray, shape (3, 3), dtype float64
    """
    fx = dewarp_params["fx"]
    fy = dewarp_params["fy"]
    cx = dewarp_params["cx"]
    cy = dewarp_params["cy"]

    K = np.array(
        [
            [fx, 0.0, center_x + cx],
            [0.0, fy, center_y + cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K


def build_distortion_coeffs(
    dewarp_params: dict[str, float],
) -> np.ndarray:
    """
    Extract distortion coefficients in OpenCV order from DewarpData.

    OpenCV Brown-Conrady model order: (k1, k2, p1, p2, k3).

    Parameters
    ----------
    dewarp_params : dict
        Parsed DewarpData dict with keys 'k1', 'k2', 'p1', 'p2', 'k3'.

    Returns
    -------
    np.ndarray, shape (1, 5), dtype float64
    """
    k1 = dewarp_params.get("k1", 0.0)
    k2 = dewarp_params.get("k2", 0.0)
    p1 = dewarp_params.get("p1", 0.0)
    p2 = dewarp_params.get("p2", 0.0)
    k3 = dewarp_params.get("k3", 0.0)
    return np.array([[k1, k2, p1, p2, k3]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Undistortion helpers
# ---------------------------------------------------------------------------


def build_dewarp_maps(
    dewarp_params: dict[str, float],
    center_x: float,
    center_y: float,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pre-compute undistortion pixel-remap lookup tables.

    Using cv2.initUndistortRectifyMap produces two maps (map1, map2) that
    can be cached and applied repeatedly to many images of the same band
    via cv2.remap — faster than calling cv2.undistort per image.

    Parameters
    ----------
    dewarp_params : dict
        Parsed DewarpData dict ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3').
    center_x, center_y : float
        CalibratedOpticalCenterX/Y.
    height, width : int
        Image dimensions in pixels.

    Returns
    -------
    map1 : np.ndarray, shape (H, W), dtype float32
    map2 : np.ndarray, shape (H, W), dtype float32
        Pass both to cv2.remap to obtain the corrected image.
    """
    K = build_camera_matrix(dewarp_params, center_x, center_y)
    D = build_distortion_coeffs(dewarp_params)
    map1, map2 = cv2.initUndistortRectifyMap(
        K, D, None, K, (width, height), cv2.CV_32FC1
    )
    return map1, map2


def apply_dewarp(
    image: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """
    Correct lens distortion using pre-built camera matrix and distortion coefficients.

    Calls cv2.undistort with the same camera matrix for input and output
    (no field-of-view change).

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Input single-band image (uint16 or float).
    camera_matrix : np.ndarray, shape (3, 3)
        Camera intrinsic matrix K from :func:`build_camera_matrix`.
    dist_coeffs : np.ndarray, shape (1, 5)
        Distortion coefficients from :func:`build_distortion_coeffs`.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
        Undistorted image.
    """
    img_f32 = image.astype(np.float32)
    corrected = cv2.undistort(img_f32, camera_matrix, dist_coeffs, newCameraMatrix=None)
    return corrected


def apply_dewarp_from_maps(
    image: np.ndarray,
    map1: np.ndarray,
    map2: np.ndarray,
) -> np.ndarray:
    """
    Apply pre-computed undistortion maps via cv2.remap (fast batch variant).

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Input single-band image (uint16 or float).
    map1, map2 : np.ndarray
        Remap tables from :func:`build_dewarp_maps`.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
    """
    img_f32 = image.astype(np.float32)
    corrected = cv2.remap(img_f32, map1, map2, interpolation=cv2.INTER_LINEAR)
    return corrected


# ---------------------------------------------------------------------------
# Convenience: apply directly from per-band metadata dict
# ---------------------------------------------------------------------------


def apply_dewarp_from_meta(
    image: np.ndarray,
    band_meta: dict[str, Any],
) -> np.ndarray:
    """
    Convenience wrapper: undistort using parsed per-band metadata dict.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Raw single-band image.
    band_meta : dict
        As returned by ``pipeline.metadata.parser._parse_single_band``.
        Must contain 'DewarpData', 'CalibratedOpticalCenterX',
        'CalibratedOpticalCenterY'.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32

    Raises
    ------
    ValueError
        If required keys are missing from band_meta.
    """
    dewarp = band_meta.get("DewarpData")
    cx     = band_meta.get("CalibratedOpticalCenterX")
    cy     = band_meta.get("CalibratedOpticalCenterY")

    if dewarp is None:
        raise ValueError("DewarpData not found in band metadata.")
    if cx is None or cy is None:
        raise ValueError("CalibratedOpticalCenterX/Y not found in band metadata.")

    K = build_camera_matrix(dewarp, cx, cy)
    D = build_distortion_coeffs(dewarp)
    return apply_dewarp(image, K, D)
