"""
07_qc/image_qc.py
===================
Step 7.1: Image-level (capture-level) quality control flags.

Each capture is evaluated against a set of configurable thresholds.
A flag is raised when a quality criterion is **not** met.

Flag definitions
----------------
- **FLAG_RTK**         : RtkFlag != 50  (not Fixed solution).
- **FLAG_SURVEY**      : Surveying mode != 1.
- **FLAG_VZA**         : View zenith angle exceeds threshold.
- **FLAG_ALIGN**       : Band-alignment NMI below threshold.
- **FLAG_REFLECTANCE** : Fraction of out-of-range reflectance pixels too high.
- **FLAG_DLS**         : Missing or invalid DLS irradiance metadata.

Typical usage
-------------
    from pipeline.qc.image_qc import evaluate_image_qc, ImageQCResult

    result = evaluate_image_qc(capture_row, thresholds)
    flagged = result.flags  # list[str]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "FLAG_RTK",
    "FLAG_SURVEY",
    "FLAG_VZA",
    "FLAG_ALIGN",
    "FLAG_REFLECTANCE",
    "FLAG_DLS",
    "ALL_IMAGE_FLAGS",
    "ImageQCThresholds",
    "ImageQCResult",
    "evaluate_image_qc",
    "evaluate_all_captures",
    "build_image_qc_summary",
]

# ---------------------------------------------------------------------------
# Flag constants
# ---------------------------------------------------------------------------

FLAG_RTK = "FLAG_RTK"
FLAG_SURVEY = "FLAG_SURVEY"
FLAG_VZA = "FLAG_VZA"
FLAG_ALIGN = "FLAG_ALIGN"
FLAG_REFLECTANCE = "FLAG_REFLECTANCE"
FLAG_DLS = "FLAG_DLS"

ALL_IMAGE_FLAGS = [
    FLAG_RTK,
    FLAG_SURVEY,
    FLAG_VZA,
    FLAG_ALIGN,
    FLAG_REFLECTANCE,
    FLAG_DLS,
]


# ---------------------------------------------------------------------------
# Threshold configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageQCThresholds:
    """Configurable thresholds for image-level QC.

    Attributes
    ----------
    rtk_flag_required : int
        Required RtkFlag value (50 = Fixed solution).
    surveying_mode_required : int
        Required surveying mode (1 = standard).
    vza_max_deg : float
        Maximum acceptable view zenith angle [deg].
    band_align_nmi_min : float
        Minimum NMI quality for band alignment.
    reflectance_outlier_fraction : float
        Maximum fraction of out-of-range (< 0 or > 1) reflectance pixels.
    dls_irradiance_min : float
        Minimum valid DLS irradiance value [W/m²/nm].
    """

    rtk_flag_required: int = 50
    surveying_mode_required: int = 1
    vza_max_deg: float = 10.0
    band_align_nmi_min: float = 0.85
    reflectance_outlier_fraction: float = 0.05
    dls_irradiance_min: float = 0.001


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ImageQCResult:
    """QC evaluation result for a single capture.

    Attributes
    ----------
    capture_uuid : str
        Capture identifier.
    capture_idx : int
        Capture index (1-based).
    flags : list[str]
        List of raised flag names.
    details : dict[str, str]
        Human-readable detail per raised flag.
    passed : bool
        True if no flags were raised.
    """

    capture_uuid: str
    capture_idx: int = 0
    flags: list[str] = field(default_factory=list)
    details: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """True when no QC flags are raised."""
        return len(self.flags) == 0

    @property
    def n_flags(self) -> int:
        """Number of raised flags."""
        return len(self.flags)


# ---------------------------------------------------------------------------
# Single-capture evaluation
# ---------------------------------------------------------------------------


def evaluate_image_qc(
    capture_row: dict[str, Any],
    thresholds: Optional[ImageQCThresholds] = None,
) -> ImageQCResult:
    """Evaluate QC flags for a single capture.

    Parameters
    ----------
    capture_row : dict[str, Any]
        Capture metadata.  Expected keys (missing keys → flag skipped):

        - ``capture_uuid`` or ``CaptureUUID``
        - ``capture_idx``
        - ``RtkFlag``
        - ``SurveyingMode``
        - ``VZA_deg``
        - ``band_align_nmi`` (average NMI across bands)
        - ``reflectance_outlier_frac`` (fraction of out-of-range pixels)
        - ``dls_irradiance`` (DLS irradiance value)

    thresholds : ImageQCThresholds or None
        If None, uses default thresholds.

    Returns
    -------
    ImageQCResult
        Evaluation result with flags and details.
    """
    if thresholds is None:
        thresholds = ImageQCThresholds()

    uuid = str(
        capture_row.get("capture_uuid",
                        capture_row.get("CaptureUUID", "unknown"))
    )
    idx = int(capture_row.get("capture_idx", 0))

    result = ImageQCResult(capture_uuid=uuid, capture_idx=idx)

    # --- FLAG_RTK ---
    rtk_flag = capture_row.get("RtkFlag")
    if rtk_flag is not None:
        try:
            rtk_val = int(rtk_flag)
        except (ValueError, TypeError):
            rtk_val = -1
        if rtk_val != thresholds.rtk_flag_required:
            result.flags.append(FLAG_RTK)
            result.details[FLAG_RTK] = (
                f"RtkFlag={rtk_val}, required={thresholds.rtk_flag_required}"
            )

    # --- FLAG_SURVEY ---
    survey_mode = capture_row.get("SurveyingMode")
    if survey_mode is not None:
        try:
            survey_val = int(survey_mode)
        except (ValueError, TypeError):
            survey_val = -1
        if survey_val != thresholds.surveying_mode_required:
            result.flags.append(FLAG_SURVEY)
            result.details[FLAG_SURVEY] = (
                f"SurveyingMode={survey_val}, "
                f"required={thresholds.surveying_mode_required}"
            )

    # --- FLAG_VZA ---
    vza = capture_row.get("VZA_deg")
    if vza is not None:
        try:
            vza_val = float(vza)
        except (ValueError, TypeError):
            vza_val = 999.0
        if vza_val > thresholds.vza_max_deg:
            result.flags.append(FLAG_VZA)
            result.details[FLAG_VZA] = (
                f"VZA={vza_val:.2f}°, max={thresholds.vza_max_deg:.1f}°"
            )

    # --- FLAG_ALIGN ---
    nmi = capture_row.get("band_align_nmi")
    if nmi is not None:
        try:
            nmi_val = float(nmi)
        except (ValueError, TypeError):
            nmi_val = 0.0
        if nmi_val < thresholds.band_align_nmi_min:
            result.flags.append(FLAG_ALIGN)
            result.details[FLAG_ALIGN] = (
                f"NMI={nmi_val:.4f}, min={thresholds.band_align_nmi_min:.2f}"
            )

    # --- FLAG_REFLECTANCE ---
    outlier_frac = capture_row.get("reflectance_outlier_frac")
    if outlier_frac is not None:
        try:
            frac_val = float(outlier_frac)
        except (ValueError, TypeError):
            frac_val = 1.0
        if frac_val > thresholds.reflectance_outlier_fraction:
            result.flags.append(FLAG_REFLECTANCE)
            result.details[FLAG_REFLECTANCE] = (
                f"outlier_frac={frac_val:.4f}, "
                f"max={thresholds.reflectance_outlier_fraction:.2f}"
            )

    # --- FLAG_DLS ---
    dls = capture_row.get("dls_irradiance")
    if dls is not None:
        try:
            dls_val = float(dls)
        except (ValueError, TypeError):
            dls_val = 0.0
        if dls_val < thresholds.dls_irradiance_min:
            result.flags.append(FLAG_DLS)
            result.details[FLAG_DLS] = (
                f"Irradiance={dls_val:.6f}, "
                f"min={thresholds.dls_irradiance_min:.4f}"
            )

    return result


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------


def evaluate_all_captures(
    capture_df: pd.DataFrame,
    thresholds: Optional[ImageQCThresholds] = None,
) -> list[ImageQCResult]:
    """Evaluate QC flags for all captures in a DataFrame.

    Parameters
    ----------
    capture_df : pd.DataFrame
        One row per capture with metadata columns.
    thresholds : ImageQCThresholds or None
        If None, uses default thresholds.

    Returns
    -------
    list[ImageQCResult]
        One result per capture, same order as DataFrame rows.
    """
    if thresholds is None:
        thresholds = ImageQCThresholds()

    results: list[ImageQCResult] = []
    for _, row in capture_df.iterrows():
        result = evaluate_image_qc(row.to_dict(), thresholds)
        results.append(result)

    n_flagged = sum(1 for r in results if not r.passed)
    logger.info(
        "Image QC: %d/%d captures flagged.",
        n_flagged, len(results),
    )
    return results


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------


def build_image_qc_summary(
    results: list[ImageQCResult],
) -> pd.DataFrame:
    """Build a summary DataFrame from image QC results.

    Parameters
    ----------
    results : list[ImageQCResult]
        Output of ``evaluate_all_captures()``.

    Returns
    -------
    pd.DataFrame
        One row per capture: capture_uuid, capture_idx, n_flags,
        passed, and one boolean column per flag.
    """
    rows: list[dict] = []

    for r in results:
        row: dict[str, Any] = {
            "capture_uuid": r.capture_uuid,
            "capture_idx": r.capture_idx,
            "n_flags": r.n_flags,
            "passed": r.passed,
        }
        # One boolean column per flag type
        for flag_name in ALL_IMAGE_FLAGS:
            row[flag_name] = flag_name in r.flags
        # Detail string
        row["flag_details"] = "; ".join(
            f"{k}: {v}" for k, v in r.details.items()
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("capture_idx").reset_index(drop=True)

    return df
