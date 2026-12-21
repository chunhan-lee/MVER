"""
02_calibration/panel_calibration.py
=====================================
Empirical Line Calibration using a Micasense-compatible reflectance panel.

Overview
--------
Converts DLS-corrected relative reflectance (X_rel, from Step 2.3) into
absolute reflectance (0–1) using a reflectance panel with known spectral
albedo.

Calibration model (single-panel, forced zero-intercept):
    reflectance = slope × X_rel + intercept
    slope     = panel_albedo / X_rel_panel_mean
    intercept = 0.0

The zero-intercept assumption holds because DLS correction already
subtracts the black level, so X_rel = 0 corresponds to zero signal
(reflectance = 0).

Processing pipeline for each panel image:
    1. Load raw uint16 panel image.
    2. Apply vignette correction (build_vignette_map_from_meta).
    3. Apply DLS correction (apply_dls_correction_from_meta) → X_rel image.
    4. Detect panel region via shape and uniformity criteria.
    5. Compute mean X_rel in the detected panel region.
    6. Compute slope = panel_albedo / X_rel_mean.

Which panel capture:
    A flight may carry several panel shots, before and after. Exactly one is
    used — see ``panel_selection`` for discovery, scoring and the default
    pick. Slopes from two captures are never averaged: they were shot under
    different illumination.

Panel albedo integration:
    The ``panel_albedo.csv`` gives spectral albedo at 1 nm resolution.
    Band-integrated albedo is computed as the mean albedo within the
    wavelength range of each M3M band (from config.yaml panel section).

Quality metric:
    Panel uniformity is reported as the coefficient of variation (CV) of
    X_rel within the detected panel region.  Low CV (< 5 %) indicates a
    clean, uniform panel region; high CV (> 15 %) triggers a warning.

Typical usage
-------------
    from pipeline.calibration.panel_calibration import (
        load_panel_albedo,
        build_empirical_line_coeffs,
        apply_empirical_line,
    )

    albedo = load_panel_albedo(
        csv_path=Path("data/raw_images/2025-05-06/panel_albedo.csv"),
        band_wavelength_ranges={
            "Green":   (548, 572),
            "Red":     (634, 666),
            "RedEdge": (714, 746),
            "NIR":     (834, 886),
        },
    )

    coeffs = build_empirical_line_coeffs(
        band_paths={
            "Green":   Path(".../refl_panel/DJI_..._MS_G.TIF"),
            ...
        },
        panel_albedo_csv=Path("data/raw_images/2025-05-06/panel_albedo.csv"),
        band_wavelength_ranges={"Green": (548, 572), ...},
    )

    # Apply to a field image's X_rel
    refl = apply_empirical_line(x_rel, coeffs["Green"].slope, coeffs["Green"].intercept)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .vignette import build_vignette_map_from_meta, apply_vignette_correction
from .dls_correction import apply_dls_correction_from_meta
from .panel_detection import detect_panel_region, erode_mask_to_fraction

logger = logging.getLogger(__name__)

# Default saturation DN for DJI M3M (16-bit, sensor clips at 65520)
_SAT_DN: float = 65520.0

# Warning threshold for panel CV
_CV_WARNING_PCT: float = 15.0


# ---------------------------------------------------------------------------
# Data class for calibration output
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PanelCalibResult:
    """Empirical line calibration result for one band of one panel capture."""

    band: str
    capture_key: str             # panel capture filename prefix (see panel_selection)
    slope: float                 # a  in reflectance = a × X_rel + b
    intercept: float             # b  (0.0 for single-panel calibration)
    panel_albedo: float          # Known albedo of the reference panel
    panel_x_rel_mean: float      # Mean DLS-corrected X_rel in panel region
    panel_pixel_count: int       # Number of valid (non-saturated) panel pixels
    panel_cv_pct: float          # Coefficient of variation of X_rel in panel [%]
    panel_saturation_pct: float = 0.0  # Percentage of panel pixels at sensor saturation


# ---------------------------------------------------------------------------
# Panel albedo loading
# ---------------------------------------------------------------------------

def load_panel_albedo(
    csv_path: str | Path,
    band_wavelength_ranges: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """
    Load panel spectral albedo CSV and compute band-integrated albedo.

    The CSV must have columns 'wavelength' (nm) and 'albedo' (0–1).
    Band-integrated albedo is the mean albedo within the given wavelength range.

    Parameters
    ----------
    csv_path : str or Path
        Path to the panel_albedo.csv file.
    band_wavelength_ranges : dict
        Mapping of band name → (lo_nm, hi_nm), e.g.
        {"Green": (548, 572), "NIR": (834, 886)}.

    Returns
    -------
    dict[str, float]
        Band name → integrated albedo value.

    Raises
    ------
    FileNotFoundError
        If csv_path does not exist.
    ValueError
        If the CSV is missing required columns or a band wavelength range
        has no data in the file.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Panel albedo CSV not found: {path}")

    df = pd.read_csv(path)
    required_cols = {"wavelength", "albedo"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"panel_albedo.csv must contain columns {required_cols}, "
            f"found: {df.columns.tolist()}"
        )

    albedo_dict: dict[str, float] = {}
    for band, (lo, hi) in band_wavelength_ranges.items():
        subset = df[(df["wavelength"] >= lo) & (df["wavelength"] <= hi)]
        if subset.empty:
            raise ValueError(
                f"No wavelengths in range [{lo}, {hi}] nm for band '{band}'. "
                f"CSV range: [{df['wavelength'].min()}, {df['wavelength'].max()}]"
            )
        albedo_dict[band] = float(subset["albedo"].mean())
        logger.debug(
            "Band %s (%d–%d nm): integrated albedo = %.4f",
            band, lo, hi, albedo_dict[band],
        )

    return albedo_dict


# ---------------------------------------------------------------------------
# Panel statistics
# ---------------------------------------------------------------------------

def compute_panel_stats(
    x_rel_image: np.ndarray,
    panel_mask: np.ndarray,
) -> dict[str, float]:
    """
    Compute summary statistics of X_rel values within the panel region.

    Parameters
    ----------
    x_rel_image : np.ndarray, shape (H, W), dtype float32
        DLS-corrected relative reflectance image.
    panel_mask : np.ndarray, shape (H, W), dtype bool
        Boolean mask of the panel region.

    Returns
    -------
    dict with keys: 'mean', 'std', 'cv_pct', 'count', 'min', 'max'

    Raises
    ------
    ValueError
        If no valid pixels exist in the panel mask.
    """
    vals = x_rel_image[panel_mask].astype(np.float64)
    if vals.size == 0:
        raise ValueError("Panel mask selects zero pixels in x_rel_image.")

    mean = float(vals.mean())
    std  = float(vals.std())
    cv   = (std / mean * 100.0) if mean > 0 else float("nan")

    return {
        "mean":   mean,
        "std":    std,
        "cv_pct": cv,
        "count":  int(vals.size),
        "min":    float(vals.min()),
        "max":    float(vals.max()),
    }


# ---------------------------------------------------------------------------
# Empirical line fitting and application
# ---------------------------------------------------------------------------

def fit_single_panel(
    x_rel_panel_mean: float,
    panel_albedo: float,
) -> tuple[float, float]:
    """
    Fit an empirical line through (0, 0) and (X_rel_panel, albedo).

    For a single reflectance panel, the calibration line is forced through
    the origin (intercept = 0), because DLS correction already removes the
    dark-current offset (black level subtraction).

        reflectance = slope × X_rel + intercept
        slope       = panel_albedo / X_rel_panel_mean
        intercept   = 0.0

    Parameters
    ----------
    x_rel_panel_mean : float
        Mean DLS-corrected relative reflectance of the panel region.
    panel_albedo : float
        Known spectral albedo of the panel in the band of interest.

    Returns
    -------
    slope : float
    intercept : float (always 0.0 for single-panel calibration)

    Raises
    ------
    ValueError
        If x_rel_panel_mean is not positive.
    """
    if x_rel_panel_mean <= 0:
        raise ValueError(
            f"x_rel_panel_mean must be positive, got {x_rel_panel_mean}"
        )
    slope = panel_albedo / x_rel_panel_mean
    return float(slope), 0.0


def apply_empirical_line(
    x_rel_image: np.ndarray,
    slope: float,
    intercept: float,
    clip: bool = True,
) -> np.ndarray:
    """
    Apply empirical line calibration to convert X_rel to absolute reflectance.

        reflectance = slope × X_rel + intercept

    Parameters
    ----------
    x_rel_image : np.ndarray, shape (H, W), dtype float32
        DLS-corrected relative reflectance image (from Step 2.3).
    slope : float
        Calibration slope from :func:`fit_single_panel`.
    intercept : float
        Calibration intercept (0.0 for single-panel calibration).
    clip : bool
        If True (default), clip output to [0, 1]. Pixels above 1.0 or
        below 0.0 indicate sensor/calibration issues.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float32
        Absolute reflectance image in [0, 1].
    """
    reflectance = x_rel_image.astype(np.float32) * float(slope) + float(intercept)

    if clip:
        n_over = int((reflectance > 1.0).sum())
        n_under = int((reflectance < 0.0).sum())
        if n_over > 0:
            logger.debug("apply_empirical_line: %d pixels clipped above 1.0", n_over)
        if n_under > 0:
            logger.debug("apply_empirical_line: %d pixels clipped below 0.0", n_under)
        reflectance = np.clip(reflectance, 0.0, 1.0)

    return reflectance


# ---------------------------------------------------------------------------
# High-level calibration function
# ---------------------------------------------------------------------------

def calibrate_panel_image(
    panel_path: str | Path,
    band_meta: dict[str, Any],
    panel_albedo: float,
    sat_dn: float = _SAT_DN,
    min_area_px: int = 2000,
) -> PanelCalibResult:
    """
    Full pipeline: raw panel image → vignette → DLS → detect panel → fit line.

    Parameters
    ----------
    panel_path : str or Path
        Path to a single-band panel TIF file.
    band_meta : dict
        Metadata dict as returned by ``_parse_single_band``.
        Required keys: 'VignettingData', 'CalibratedOpticalCenterX/Y',
        'BitsPerSample', 'BlackLevel', 'SensorGain', 'ExposureTime',
        'SensorGainAdjustment', 'Irradiance'.
    panel_albedo : float
        Known spectral albedo of the panel for this band.
    sat_dn : float
        Saturation threshold in raw DN (default 65520 for M3M).
    min_area_px : int
        Minimum panel area in pixels.

    Returns
    -------
    PanelCalibResult
        Calibration coefficients and quality statistics for this band.
    """
    import PIL.Image as PilImage

    raw = np.array(PilImage.open(Path(panel_path))).astype(np.uint16)
    H, W = raw.shape

    # Step 1: vignette correction
    vmap = build_vignette_map_from_meta(band_meta, height=H, width=W)
    vignette_corrected = apply_vignette_correction(raw, vmap)

    # Step 2: DLS correction → X_rel
    x_rel = apply_dls_correction_from_meta(vignette_corrected, band_meta)

    # Step 3: detect panel region in raw image using shape + uniformity
    panel_mask = detect_panel_region(
        image=raw,
        sat_dn=sat_dn,
        min_area_px=min_area_px,
    )

    # Step 3b: erode mask inward to 80% of original area (exclude edges)
    panel_mask = erode_mask_to_fraction(panel_mask, target_fraction=0.80)

    # Step 4: panel statistics in X_rel space
    stats = compute_panel_stats(x_rel, panel_mask)

    # Step 5: quality check
    band_name = band_meta.get("BandName", "Unknown")
    if stats["cv_pct"] > _CV_WARNING_PCT:
        logger.warning(
            "Panel region for band %s has high X_rel CV = %.1f%% "
            "(threshold %.0f%%). Panel may be non-uniform, shadowed, or "
            "partially saturated. Inspect results/panel_check/ images.",
            band_name, stats["cv_pct"], _CV_WARNING_PCT,
        )

    # Step 6: fit empirical line
    slope, intercept = fit_single_panel(stats["mean"], panel_albedo)

    logger.info(
        "Band %s: panel_albedo=%.4f  X_rel_mean=%.5f  "
        "slope=%.4f  CV=%.1f%%  N=%d px",
        band_name, panel_albedo, stats["mean"],
        slope, stats["cv_pct"], stats["count"],
    )

    return PanelCalibResult(
        band=str(band_name),
        capture_key="",
        slope=slope,
        intercept=intercept,
        panel_albedo=panel_albedo,
        panel_x_rel_mean=stats["mean"],
        panel_pixel_count=stats["count"],
        panel_cv_pct=stats["cv_pct"],
    )


def build_empirical_line_coeffs(
    band_paths: dict[str, str | Path],
    panel_albedo_csv: str | Path,
    band_wavelength_ranges: dict[str, tuple[float, float]],
    sat_dn: float = _SAT_DN,
    override_masks: dict[str, np.ndarray] | None = None,
    irradiance_override: dict[str, float] | None = None,
    capture_key: str = "",
) -> dict[str, PanelCalibResult]:
    """
    Build empirical line calibration coefficients from ONE panel capture.

    Detects the panel in the best-contrast band and applies that mask to all
    four bands (via ``calibrate_panel_capture``).

    One capture, never an average of two: before and after are shot under
    different illumination, so averaging their slopes biases every reflectance
    by however much the sky moved (2026-04-16's before/after average
    understated reflectance ~9 %). Which capture to use is decided upstream by
    ``panel_selection.pick_default`` or by the user.

    Parameters
    ----------
    band_paths : dict[str, Path]
        Band name → path to that band's TIF of the chosen panel capture.
    panel_albedo_csv : str or Path
        Path to the panel albedo CSV (wavelength, albedo columns).
    band_wavelength_ranges : dict[str, tuple[float, float]]
        Band name → (lo_nm, hi_nm) for albedo integration.
    sat_dn : float
        Saturation DN threshold.
    override_masks : dict[str, np.ndarray] or None
        UI-confirmed panel masks for this capture. Masks are tied to the photo
        they were drawn on — never carry them across captures.
    irradiance_override : dict[str, float] or None
        Band → DLS irradiance to use instead of the panel image's own XMP
        value, for flights where that reading is untrustworthy (sensor
        shadowed or covered on the ground). See ``--panel-dls-from-flight``.
    capture_key : str
        Identifier recorded on each result, for the run log and report.

    Returns
    -------
    dict[str, PanelCalibResult]
        Band name → calibration result. Empty if calibration failed.
    """
    from pipeline.metadata.parser import _parse_single_band
    from .capture_calibration import calibrate_panel_capture

    valid_paths = {b: p for b, p in band_paths.items() if p is not None}
    if not valid_paths:
        logger.warning("No valid panel TIF paths; skipping empirical line.")
        return {}

    albedo_dict = load_panel_albedo(panel_albedo_csv, band_wavelength_ranges)

    metas: dict[str, dict] = {}
    for band, path in valid_paths.items():
        metas[band] = _parse_single_band(Path(path))
        if irradiance_override and band in irradiance_override:
            logger.warning(
                "%s: overriding panel DLS irradiance %.1f -> %.1f",
                band, float(metas[band].get("Irradiance") or 0.0),
                irradiance_override[band],
            )
            metas[band]["Irradiance"] = float(irradiance_override[band])

    try:
        results = calibrate_panel_capture(
            band_paths=valid_paths,
            band_metas=metas,
            albedo_dict=albedo_dict,
            sat_dn=sat_dn,
            override_masks=override_masks,
        )
    except Exception as exc:
        logger.error("Failed to calibrate panel capture %s: %s", capture_key, exc)
        return {}

    labelled: dict[str, PanelCalibResult] = {}
    for band, r in results.items():
        labelled[band] = PanelCalibResult(
            band=r.band,
            capture_key=capture_key,
            slope=r.slope,
            intercept=r.intercept,
            panel_albedo=r.panel_albedo,
            panel_x_rel_mean=r.panel_x_rel_mean,
            panel_pixel_count=r.panel_pixel_count,
            panel_cv_pct=r.panel_cv_pct,
            panel_saturation_pct=r.panel_saturation_pct,
        )
        logger.info("%s %s: slope=%.4f", capture_key or "panel", band, r.slope)
    return labelled
