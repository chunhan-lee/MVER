"""
03_geolocation/capture_filter.py
================================
VZA-based capture filtering to exclude oblique (return-trip / departure) images.

Oblique captures (high View Zenith Angle) degrade spatial accuracy and are
typically acquired during return flights or transit manoeuvres.  This module
provides a configurable VZA threshold filter that returns a structured report
of retained and excluded captures.

Typical usage
-------------
    from pipeline.geolocation.capture_filter import filter_captures_by_vza

    report = filter_captures_by_vza(metadata_df, vza_max_deg=10.0)
    retained_df = metadata_df.iloc[report.retained_idx]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "FilterReport",
    "filter_captures_by_vza",
]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class FilterReport:
    """Summary of capture filtering results.

    Attributes
    ----------
    total : int
        Total number of captures before filtering.
    retained_idx : list[int]
        DataFrame integer indices of retained captures.
    excluded_idx : list[int]
        DataFrame integer indices of excluded captures.
    excluded_reasons : dict[int, str]
        Map from DataFrame index to human-readable exclusion reason.
    vza_threshold : float
        VZA threshold used [degrees].
    """

    total: int
    retained_idx: List[int] = field(default_factory=list)
    excluded_idx: List[int] = field(default_factory=list)
    excluded_reasons: Dict[int, str] = field(default_factory=dict)
    vza_threshold: float = 10.0

    @property
    def n_retained(self) -> int:
        """Number of retained captures."""
        return len(self.retained_idx)

    @property
    def n_excluded(self) -> int:
        """Number of excluded captures."""
        return len(self.excluded_idx)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def filter_captures_by_vza(
    metadata_df: pd.DataFrame,
    vza_max_deg: float = 10.0,
    vza_column: str = "VZA_deg",
) -> FilterReport:
    """Filter captures by View Zenith Angle threshold.

    Captures with VZA > *vza_max_deg* are excluded.  This naturally removes
    oblique return-trip or departure images (e.g. VZA ~45 deg).

    Parameters
    ----------
    metadata_df : pd.DataFrame
        One row per capture.  Must contain *vza_column*.
    vza_max_deg : float
        Maximum acceptable VZA [degrees].  Captures with VZA > this value
        are excluded.  Captures with VZA == threshold are **retained**.
    vza_column : str
        Column name containing pre-computed VZA values.

    Returns
    -------
    FilterReport
        Structured report with retained/excluded indices and reasons.

    Raises
    ------
    KeyError
        If *vza_column* is not present in *metadata_df*.
    """
    if vza_column not in metadata_df.columns:
        raise KeyError(f"Column '{vza_column}' not found in metadata_df")

    retained_idx: List[int] = []
    excluded_idx: List[int] = []
    excluded_reasons: Dict[int, str] = {}

    for i, (idx, row) in enumerate(metadata_df.iterrows()):
        vza = row[vza_column]
        capture_id = row.get("CaptureUUID", row.get("capture_idx", idx))

        if pd.isna(vza):
            excluded_idx.append(i)
            excluded_reasons[i] = f"VZA is NaN (capture {capture_id})"
            logger.warning("Capture %s excluded: VZA is NaN.", capture_id)
        elif vza > vza_max_deg:
            excluded_idx.append(i)
            excluded_reasons[i] = (
                f"VZA={vza:.2f} > {vza_max_deg:.1f} deg (capture {capture_id})"
            )
            logger.info(
                "Capture %s excluded: VZA=%.2f > %.1f deg.",
                capture_id, vza, vza_max_deg,
            )
        else:
            retained_idx.append(i)

    report = FilterReport(
        total=len(metadata_df),
        retained_idx=retained_idx,
        excluded_idx=excluded_idx,
        excluded_reasons=excluded_reasons,
        vza_threshold=vza_max_deg,
    )

    logger.info(
        "VZA filter (threshold=%.1f deg): %d retained, %d excluded (of %d total).",
        vza_max_deg, report.n_retained, report.n_excluded, report.total,
    )

    return report
