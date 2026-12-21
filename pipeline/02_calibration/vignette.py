"""
02_calibration/vignette.py
==========================
Vignetting correction for DJI M3M multispectral images.

DJI official formula (Eq. 7 & 8, Mavic 3M Image Processing Guide v1.0):

    I_corrected(x, y) = I(x, y) * gain(r)

    gain(r) = 1.0 + k[0]*r + k[1]*r^2 + k[2]*r^3
                  + k[3]*r^4 + k[4]*r^5 + k[5]*r^6

    r = sqrt((x - CenterX)^2 + (y - CenterY)^2)

Where:
    - CenterX, CenterY : CalibratedOpticalCenterX/Y from XMP metadata [pixels]
    - k[0]..k[5]       : VignettingData polynomial coefficients from XMP metadata

The correction map can be pre-computed once per band (it only depends on the
camera coefficients and image dimensions, not on image content) and reused
across all captures.

Typical usage
-------------
    from pipeline.calibration.vignette import build_vignette_map, apply_vignette_correction

    # Pre-compute correction map (do this once per band)
    vmap = build_vignette_map(
        coeffs   = meta["bands"]["NIR"]["VignettingData"],
        center_x = meta["bands"]["NIR"]["CalibratedOpticalCenterX"],
        center_y = meta["bands"]["NIR"]["CalibratedOpticalCenterY"],
        height   = 1944,
        width    = 2592,
    )

    # Apply to raw DN image (uint16 or float)
    corrected = apply_vignette_correction(raw_dn_image, vmap)
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def build_vignette_map(
    coeffs: Sequence[float],
    center_x: float,
    center_y: float,
    height: int,
    width: int,
) -> np.ndarray:
    """
    Pre-compute the 2-D vignetting gain map for one band.

    The map represents the multiplicative correction factor for each pixel:
        gain(x, y) = 1 + k[0]*r + k[1]*r^2 + ... + k[5]*r^6
    where r is the Euclidean distance (in pixels) from (center_x, center_y).

    Parameters
    ----------
    coeffs : sequence of 6 floats
        Polynomial coefficients k[0]..k[5] from the VignettingData XMP tag.
    center_x : float
        Horizontal coordinate of the vignette centre (CalibratedOpticalCenterX).
    center_y : float
        Vertical coordinate of the vignette centre (CalibratedOpticalCenterY).
    height : int
        Image height in pixels.
    width : int
        Image width in pixels.

    Returns
    -------
    np.ndarray, shape (height, width), dtype float32
        Pixel-wise gain factors. Values > 1 indicate under-exposed periphery.

    Raises
    ------
    ValueError
        If coeffs does not contain exactly 6 elements.
    """
    if len(coeffs) != 6:
        raise ValueError(
            f"VignettingData must contain 6 coefficients, got {len(coeffs)}"
        )

    k = np.asarray(coeffs, dtype=np.float64)

    # Build pixel coordinate grids (origin at top-left corner)
    # cols → x axis, rows → y axis
    cols = np.arange(width,  dtype=np.float64)
    rows = np.arange(height, dtype=np.float64)
    xx, yy = np.meshgrid(cols, rows)

    # Euclidean distance from vignette centre  (Eq. 8)
    r = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)

    # Polynomial correction gain  (Eq. 7, expanded)
    # gain = 1 + k0*r + k1*r^2 + k2*r^3 + k3*r^4 + k4*r^5 + k5*r^6
    # Use Horner's method for numerical stability:
    #   gain = 1 + r*(k[0] + r*(k[1] + r*(k[2] + r*(k[3] + r*(k[4] + r*k[5])))))
    gain = k[5]
    for coef in reversed(k[:5]):
        gain = gain * r + coef
    gain = gain * r + 1.0

    gain_map = gain.astype(np.float32)

    # Sanity check: gain should be positive everywhere
    n_neg = int((gain_map <= 0).sum())
    if n_neg > 0:
        logger.warning(
            "Vignette map has %d pixels with gain <= 0 "
            "(center=%.1f,%.1f); check VignettingData coefficients.",
            n_neg, center_x, center_y,
        )

    return gain_map


def apply_vignette_correction(
    image: np.ndarray,
    vignette_map: np.ndarray,
) -> np.ndarray:
    """
    Apply pre-computed vignette gain map to a raw single-band image.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Raw DN values (uint16 or float).  Must be a 2-D single-band array.
    vignette_map : np.ndarray, shape (H, W), dtype float32
        Gain map from :func:`build_vignette_map`.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
        Vignette-corrected image in DN (float32).

    Raises
    ------
    ValueError
        If *image* and *vignette_map* have different shapes.
    """
    if image.shape != vignette_map.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match "
            f"vignette map shape {vignette_map.shape}."
        )

    corrected = image.astype(np.float32) * vignette_map
    return corrected


# ---------------------------------------------------------------------------
# Convenience: build map directly from per-band metadata dict
# ---------------------------------------------------------------------------


def build_vignette_map_from_meta(
    band_meta: dict,
    height: int,
    width: int,
) -> np.ndarray:
    """
    Build the vignette correction map from a parsed per-band metadata dict
    (as returned by ``pipeline.metadata.parser._parse_single_band``).

    Parameters
    ----------
    band_meta : dict
        Must contain keys 'VignettingData', 'CalibratedOpticalCenterX',
        'CalibratedOpticalCenterY'.
    height : int
        Image height in pixels (e.g. 1944 for M3M).
    width : int
        Image width in pixels (e.g. 2592 for M3M).

    Returns
    -------
    np.ndarray, shape (height, width), dtype float32
    """
    coeffs   = band_meta.get("VignettingData")
    center_x = band_meta.get("CalibratedOpticalCenterX")
    center_y = band_meta.get("CalibratedOpticalCenterY")

    if coeffs is None:
        raise ValueError("VignettingData not found in band metadata.")
    if center_x is None or center_y is None:
        raise ValueError(
            "CalibratedOpticalCenterX/Y not found in band metadata."
        )

    return build_vignette_map(
        coeffs   = coeffs,
        center_x = center_x,
        center_y = center_y,
        height   = height,
        width    = width,
    )
