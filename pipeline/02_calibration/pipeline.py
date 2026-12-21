"""
02_calibration/pipeline.py
===========================
End-to-end radiometric calibration pipeline for a single-band raw image.

Processing order:
    1. Dewarp  — lens distortion correction (cv2.undistort)
    2. Vignette — radial illumination fall-off correction
    3. DLS     — downwelling light sensor normalization → X_rel
    4. Empirical Line — convert X_rel to absolute reflectance (0–1)

Out-of-range handling:
    Pixels with reflectance < 0 or > 1 are set to NaN.  If > 5 % of valid
    (non-NaN) pixels fall outside [0, 1], a WARNING is logged.

Damaged rows:
    Rows lost to a stalled sensor readout are set to NaN (see ``_dead_row_mask``).

Typical usage
-------------
    from pipeline.calibration.pipeline import calibrate_single_band

    reflectance = calibrate_single_band(
        raw_image   = raw_uint16,
        band_meta   = meta["bands"]["Green"],
        calib_slope = coeffs["Green"].slope,
        calib_intercept = coeffs["Green"].intercept,
    )
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .dewarp import apply_dewarp_from_meta
from .vignette import build_vignette_map_from_meta, apply_vignette_correction
from .dls_correction import apply_dls_correction_from_meta

logger = logging.getLogger(__name__)

# Warn if more than this fraction of pixels are out of [0, 1]
_OOR_WARN_FRACTION: float = 0.05

# A stalled sensor readout leaves rows at DN 0 or scrambled. The black level is
# 3200, so a healthy pixel never reads below _DEAD_DN: no such pixel exists in the
# 3600 HAL 2025 images or in any undamaged BBG 2026 image. The DLS step clips these
# pixels to reflectance 0, which the range check accepts, so a dead row in Green,
# Red or RedEdge would otherwise enter the plot means. The grow covers the rows at
# the edge of a run that hold fewer dark pixels than the fraction.
_DEAD_DN: int = 2000
_DEAD_ROW_FRACTION: float = 0.05
_DEAD_ROW_GROW: int = 3


def _dead_row_mask(raw_image: np.ndarray) -> np.ndarray | None:
    """Return a bool mask of the rows hit by a stalled readout, or None if there are none."""
    rows = (raw_image < _DEAD_DN).mean(axis=1) >= _DEAD_ROW_FRACTION
    if not rows.any():
        return None
    grown = np.convolve(rows, np.ones(2 * _DEAD_ROW_GROW + 1), mode="same") > 0
    mask = np.zeros(raw_image.shape, dtype=bool)
    mask[grown] = True
    return mask


def calibrate_single_band(
    raw_image: np.ndarray,
    band_meta: dict[str, Any],
    calib_slope: float,
    calib_intercept: float = 0.0,
    capture_id: str = "",
) -> np.ndarray:
    """
    Full radiometric calibration: raw DN → absolute reflectance (float32).

    Pipeline: Dewarp → Vignette → DLS → Empirical Line → range check.

    Parameters
    ----------
    raw_image : np.ndarray, shape (H, W), dtype uint16
        Raw single-band image in DN units.
    band_meta : dict[str, Any]
        Per-band metadata dict (from ``_parse_single_band``).
        Required keys: DewarpData, CalibratedOpticalCenterX/Y,
        VignettingData, BitsPerSample, BlackLevel, SensorGain,
        ExposureTime, SensorGainAdjustment, Irradiance.
    calib_slope : float
        Empirical line slope from panel calibration (Step 2.4).
    calib_intercept : float
        Empirical line intercept (default 0.0 for single-panel).
    capture_id : str
        Capture identifier for traceability in log messages.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
        Absolute reflectance image.  Valid pixels are in [0, 1].
        Out-of-range pixels are set to NaN.
        Pixels that were NaN after dewarp (border fill) remain NaN.
    """
    band_name = band_meta.get("BandName", "Unknown")
    _id_tag = f"[Capture {capture_id}] " if capture_id else ""

    # --- Step 1: Dewarp (lens distortion correction) ---
    dewarped = apply_dewarp_from_meta(raw_image, band_meta)

    # --- Step 2: Vignette correction ---
    H, W = dewarped.shape
    vmap = build_vignette_map_from_meta(band_meta, height=H, width=W)
    vignette_corrected = apply_vignette_correction(dewarped, vmap)

    # --- Step 3: DLS correction → X_rel ---
    x_rel = apply_dls_correction_from_meta(vignette_corrected, band_meta)

    # --- Step 4: Empirical line → absolute reflectance ---
    reflectance = x_rel * float(calib_slope) + float(calib_intercept)

    # --- Step 5: Range check ---
    reflectance = _check_and_mask_out_of_range(reflectance, band_name, _id_tag)

    # --- Step 6: Rows lost to a stalled readout → NaN ---
    dead = _dead_row_mask(raw_image)
    if dead is not None:
        dead_dewarped = apply_dewarp_from_meta(dead.astype(np.float32), band_meta)
        reflectance[np.nan_to_num(dead_dewarped, nan=0.0) > 0.05] = np.nan
        logger.warning("%s%s: %d rows lost to a stalled readout set to NaN",
                       _id_tag, band_name, int(dead.any(axis=1).sum()))

    return reflectance


def _check_and_mask_out_of_range(
    reflectance: np.ndarray,
    band_name: str,
    id_tag: str = "",
) -> np.ndarray:
    """
    Set out-of-range reflectance pixels to NaN and warn if proportion > 5%.

    Parameters
    ----------
    reflectance : np.ndarray, shape (H, W), dtype float32
        Reflectance image (may already contain NaN from dewarp borders).
    band_name : str
        Band name for logging.
    id_tag : str
        Optional prefix (e.g. "[Capture 0042] ") for log traceability.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
        Reflectance with out-of-range pixels set to NaN.
    """
    valid_mask = ~np.isnan(reflectance)
    n_valid = int(valid_mask.sum())

    if n_valid == 0:
        logger.warning("%sBand %s: no valid pixels after calibration.", id_tag, band_name)
        return reflectance

    over_mask = valid_mask & (reflectance > 1.0)
    under_mask = valid_mask & (reflectance < 0.0)
    n_over = int(over_mask.sum())
    n_under = int(under_mask.sum())
    n_oor = n_over + n_under
    oor_fraction = n_oor / n_valid

    if n_oor > 0:
        logger.debug(
            "%sBand %s: %d pixels out of [0,1] (%.2f%% of valid): "
            "%d > 1.0, %d < 0.0",
            id_tag, band_name, n_oor, oor_fraction * 100, n_over, n_under,
        )

    if oor_fraction > _OOR_WARN_FRACTION:
        logger.warning(
            "%sBand %s: %.1f%% of valid pixels are out of [0,1] "
            "(threshold %.0f%%). Check calibration coefficients or "
            "sensor conditions.",
            id_tag, band_name, oor_fraction * 100, _OOR_WARN_FRACTION * 100,
        )

    # Set out-of-range pixels to NaN
    result = reflectance.copy()
    result[over_mask | under_mask] = np.nan
    return result
