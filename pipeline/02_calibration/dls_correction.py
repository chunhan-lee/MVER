"""
02_calibration/dls_correction.py
=================================
DLS (Downwelling Light Sensor) illumination compensation for DJI M3M images.

DJI official formula (Mavic 3M Image Processing Guide v1.0):

  Step 1 — Normalize raw DN to [0, 1]:
      I_normalized = raw_DN / 2^BitsPerSample
      I_BlackLevel = BlackLevel / 2^BitsPerSample

  Step 2 — Camera signal (exposure / gain corrected):
      X_camera = (I_normalized − I_BlackLevel) / (SensorGain × ExposureTime_s) × pCamX

      where:
        ExposureTime_s = ExposureTime_μs / 1e6
        pCamX          = SensorGainAdjustment (band-specific compensation coefficient)

  Step 3 — DLS irradiance:
      X_LS = Irradiance

      DJI's XMP `Irradiance` field stores the DLS-compensated irradiance value
      (already processed by DJI firmware).  No additional pLSX scaling is required
      when using the XMP Irradiance tag directly (pLSX = 1.0).

  Step 4 — Relative reflectance:
      X_ref_relative = X_camera / X_LS

Output interpretation
---------------------
  X_ref_relative is proportional to surface reflectance but is NOT yet absolute
  reflectance (0–1).  Absolute calibration is performed in Step 2.4 (empirical
  line calibration) using the reflectance panel.

  The key benefit of Step 2.3 is illumination normalisation: variations in
  `Irradiance` between captures (due to clouds, sun angle drift) are divided out,
  so X_ref_relative is comparable across the entire flight.

Per-image scalar interpretation
---------------------------------
Since (I_normalized − I_BlackLevel) is a linear function of raw DN, the entire
correction reduces to a per-image scalar multiplier applied after black level
subtraction:

    X_ref_relative(x, y) = (DN(x, y) − BlackLevel) × k

    k = SensorGainAdjustment / (2^bits × SensorGain × ExposureTime_s × Irradiance)

:func:`compute_dls_factor` computes this scalar `k` without touching the image.
:func:`apply_dls_correction` applies the full formula pixel-wise.

Each band of each capture has its own independent values of SensorGain,
ExposureTime, SensorGainAdjustment, and Irradiance — never share parameters
across bands or across captures.

Typical usage
-------------
    from pipeline.calibration.dls_correction import apply_dls_correction_from_meta

    # image: dewarped + vignette-corrected float32 array
    X_rel = apply_dls_correction_from_meta(image, band_meta)

Batch usage (pre-compute scalar per capture):
    from pipeline.calibration.dls_correction import compute_dls_factor

    k = compute_dls_factor(
        bits_per_sample = int(meta["BitsPerSample"]),
        sensor_gain     = meta["SensorGain"],
        exposure_time_us= meta["ExposureTime"],
        sensor_gain_adj = meta["SensorGainAdjustment"],
        irradiance      = meta["Irradiance"],
    )
    X_rel = (vignette_corrected_image - meta["BlackLevel"]) * k
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_dls_factor(
    bits_per_sample: int,
    sensor_gain: float,
    exposure_time_us: float,
    sensor_gain_adj: float,
    irradiance: float,
) -> float:
    """
    Compute the per-image DLS normalization scalar *k*.

    Converts raw DN values to relative reflectance via:
        X_ref_relative = (DN − BlackLevel) * k

    Parameters
    ----------
    bits_per_sample : int
        Bit depth of the sensor (typically 16 for M3M).
    sensor_gain : float
        SensorGain from XMP metadata (analogue gain, typically 1.0–2.0).
    exposure_time_us : float
        ExposureTime from XMP metadata [microseconds].
    sensor_gain_adj : float
        SensorGainAdjustment from XMP metadata (band-specific compensation
        coefficient relative to NIR, denoted pCamX in the DJI guide).
    irradiance : float
        Irradiance from XMP metadata (DLS-compensated irradiance, X_LS).

    Returns
    -------
    float
        Scalar k such that X_ref_relative = (DN − BlackLevel) * k.

    Raises
    ------
    ValueError
        If sensor_gain, exposure_time_us, or irradiance are non-positive.
    """
    if sensor_gain <= 0:
        raise ValueError(f"sensor_gain must be positive, got {sensor_gain}")
    if exposure_time_us <= 0:
        raise ValueError(f"exposure_time_us must be positive, got {exposure_time_us}")
    if irradiance <= 0:
        raise ValueError(f"irradiance must be positive, got {irradiance}")

    scale = float(2 ** bits_per_sample)  # DN full scale (e.g. 65536 for 16-bit)
    exposure_s = exposure_time_us / 1e6  # microseconds → seconds

    # k = pCamX / (2^bits × SensorGain × ExposureTime_s × Irradiance)
    k = sensor_gain_adj / (scale * sensor_gain * exposure_s * irradiance)
    return float(k)


def apply_dls_correction(
    image: np.ndarray,
    black_level: float,
    bits_per_sample: int,
    sensor_gain: float,
    exposure_time_us: float,
    sensor_gain_adj: float,
    irradiance: float,
) -> np.ndarray:
    """
    Apply DLS illumination compensation to a single-band image.

    Implements the DJI formula:
        I_norm  = DN / 2^bits
        I_black = BlackLevel / 2^bits
        X_camera = (I_norm − I_black) / (SensorGain × ExposureTime_s) × pCamX
        X_rel    = X_camera / Irradiance

    Pixels at or below the black level yield X_rel ≤ 0 (clipped to 0).

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Input single-band image (uint16 or float32, before or after vignette /
        dewarp correction — must still be in DN-equivalent units).
    black_level : float
        Per-band black level offset in DN (e.g. 3200 for M3M).
    bits_per_sample : int
        Bit depth (typically 16).
    sensor_gain : float
        SensorGain from XMP metadata.
    exposure_time_us : float
        ExposureTime from XMP metadata [microseconds].
    sensor_gain_adj : float
        SensorGainAdjustment from XMP metadata (pCamX).
    irradiance : float
        Irradiance from XMP metadata (DLS X_LS).

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
        Relative reflectance image (proportional to surface reflectance).
        Values are typically in the range 0–0.01 for most surface types;
        absolute calibration is applied in Step 2.4.

    Raises
    ------
    ValueError
        If sensor_gain, exposure_time_us, or irradiance are non-positive.
    """
    k = compute_dls_factor(
        bits_per_sample=bits_per_sample,
        sensor_gain=sensor_gain,
        exposure_time_us=exposure_time_us,
        sensor_gain_adj=sensor_gain_adj,
        irradiance=irradiance,
    )

    img_f32 = image.astype(np.float32)
    corrected = (img_f32 - black_level) * k

    n_neg = int((corrected < 0).sum())
    if n_neg > 0:
        logger.debug(
            "DLS correction: %d pixels below black level set to 0 "
            "(black_level=%.0f)", n_neg, black_level
        )
        corrected = np.clip(corrected, 0.0, None)

    return corrected


# ---------------------------------------------------------------------------
# Convenience: apply directly from per-band metadata dict
# ---------------------------------------------------------------------------


def apply_dls_correction_from_meta(
    image: np.ndarray,
    band_meta: dict[str, Any],
) -> np.ndarray:
    """
    Convenience wrapper: apply DLS correction using a parsed per-band metadata dict.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Input single-band image (DN-equivalent, e.g. after vignette correction).
    band_meta : dict
        As returned by ``pipeline.metadata.parser._parse_single_band``.
        Required keys: 'BitsPerSample', 'BlackLevel', 'SensorGain',
        'ExposureTime', 'SensorGainAdjustment', 'Irradiance'.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
        Relative reflectance image.

    Raises
    ------
    ValueError
        If any required metadata key is missing or has an invalid value.
    """
    required = [
        "BitsPerSample", "BlackLevel", "SensorGain",
        "ExposureTime", "SensorGainAdjustment", "Irradiance",
    ]
    missing = [k for k in required if band_meta.get(k) is None]
    if missing:
        raise ValueError(
            f"Missing required metadata keys for DLS correction: {missing}"
        )

    return apply_dls_correction(
        image=image,
        black_level=float(band_meta["BlackLevel"]),
        bits_per_sample=int(band_meta["BitsPerSample"]),
        sensor_gain=float(band_meta["SensorGain"]),
        exposure_time_us=float(band_meta["ExposureTime"]),
        sensor_gain_adj=float(band_meta["SensorGainAdjustment"]),
        irradiance=float(band_meta["Irradiance"]),
    )
