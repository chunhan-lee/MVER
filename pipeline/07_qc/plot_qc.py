"""
07_qc/plot_qc.py
=================
Step 7.2: Plot-level quality control flags.

Each plot is evaluated against configurable thresholds for vegetation
pixel count, vegetation coverage, observation angle, and VI outlier
detection.

Flag definitions
----------------
- **FLAG_LOW_COVERAGE**  : Vegetation coverage below minimum threshold.
- **FLAG_LOW_PIXEL**     : Number of vegetation pixels below minimum.
- **FLAG_HIGH_VZA**      : Representative observation angle too high.
- **FLAG_OUTLIER_VI**    : One or more VI values outside expected range.

Typical usage
-------------
    from pipeline.qc.plot_qc import evaluate_plot_qc, PlotQCResult

    result = evaluate_plot_qc(plot_row, thresholds)
    if not result.passed:
        print(result.flags, result.details)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "FLAG_LOW_COVERAGE",
    "FLAG_LOW_PIXEL",
    "FLAG_HIGH_VZA",
    "FLAG_OUTLIER_VI",
    "ALL_PLOT_FLAGS",
    "PlotQCThresholds",
    "PlotQCResult",
    "evaluate_plot_qc",
    "evaluate_all_plots",
    "build_plot_qc_summary",
]

# ---------------------------------------------------------------------------
# Flag constants
# ---------------------------------------------------------------------------

FLAG_LOW_COVERAGE = "FLAG_LOW_COVERAGE"
FLAG_LOW_PIXEL = "FLAG_LOW_PIXEL"
FLAG_HIGH_VZA = "FLAG_HIGH_VZA"
FLAG_OUTLIER_VI = "FLAG_OUTLIER_VI"

ALL_PLOT_FLAGS = [
    FLAG_LOW_COVERAGE,
    FLAG_LOW_PIXEL,
    FLAG_HIGH_VZA,
    FLAG_OUTLIER_VI,
]


# ---------------------------------------------------------------------------
# Threshold configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlotQCThresholds:
    """Configurable thresholds for plot-level QC.

    Attributes
    ----------
    min_vegetation_coverage : float
        Minimum fraction of plot pixels classified as vegetation (0..1).
    min_vegetation_pixels : int
        Minimum number of valid vegetation pixels per plot.
    max_view_zenith_deg : float
        Maximum acceptable observation angle [deg].
    vi_outlier_method : str
        Outlier detection method: 'iqr' or 'zscore'.
    vi_outlier_iqr_factor : float
        IQR multiplier for IQR-based outlier detection.
    vi_outlier_zscore_threshold : float
        Z-score threshold for zscore-based outlier detection.
    vi_names_to_check : list[str]
        VI names to check for outliers (default: NDVI only).
    """

    min_vegetation_coverage: float = 0.30
    min_vegetation_pixels: int = 100
    max_view_zenith_deg: float = 8.0
    vi_outlier_method: str = "iqr"
    vi_outlier_iqr_factor: float = 1.5
    vi_outlier_zscore_threshold: float = 3.0
    vi_names_to_check: tuple[str, ...] = ("NDVI",)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class PlotQCResult:
    """QC evaluation result for a single plot.

    Attributes
    ----------
    plot_id : str
        Plot identifier.
    flags : list[str]
        List of raised flag names.
    details : dict[str, str]
        Human-readable detail per raised flag.
    """

    plot_id: str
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
# Single-plot evaluation
# ---------------------------------------------------------------------------


def evaluate_plot_qc(
    plot_row: dict[str, Any],
    thresholds: Optional[PlotQCThresholds] = None,
    all_plot_vi_values: Optional[dict[str, list[float]]] = None,
) -> PlotQCResult:
    """Evaluate QC flags for a single plot.

    Parameters
    ----------
    plot_row : dict[str, Any]
        Plot-level data.  Expected keys (missing → flag skipped):

        - ``plot_id``
        - ``vegetation_coverage`` (0..1)
        - ``n_vegetation_pixels``
        - ``view_zenith_deg``
        - ``{VI_NAME}_mean`` for each VI in ``vi_names_to_check``

    thresholds : PlotQCThresholds or None
        If None, uses default thresholds.
    all_plot_vi_values : dict[str, list[float]] or None
        For outlier detection: maps VI name → list of mean values across
        all plots.  If None, outlier detection is skipped.

    Returns
    -------
    PlotQCResult
        Evaluation result with flags and details.
    """
    if thresholds is None:
        thresholds = PlotQCThresholds()

    plot_id = str(plot_row.get("plot_id", "unknown"))
    result = PlotQCResult(plot_id=plot_id)

    # --- FLAG_LOW_COVERAGE ---
    veg_cov = plot_row.get("vegetation_coverage")
    if veg_cov is not None:
        try:
            cov_val = float(veg_cov)
        except (ValueError, TypeError):
            cov_val = 0.0
        if cov_val < thresholds.min_vegetation_coverage:
            result.flags.append(FLAG_LOW_COVERAGE)
            result.details[FLAG_LOW_COVERAGE] = (
                f"coverage={cov_val:.3f}, "
                f"min={thresholds.min_vegetation_coverage:.2f}"
            )

    # --- FLAG_LOW_PIXEL ---
    n_pixels = plot_row.get("n_vegetation_pixels")
    if n_pixels is not None:
        try:
            px_val = int(n_pixels)
        except (ValueError, TypeError):
            px_val = 0
        if px_val < thresholds.min_vegetation_pixels:
            result.flags.append(FLAG_LOW_PIXEL)
            result.details[FLAG_LOW_PIXEL] = (
                f"n_pixels={px_val}, "
                f"min={thresholds.min_vegetation_pixels}"
            )

    # --- FLAG_HIGH_VZA ---
    obs_angle = plot_row.get("view_zenith_deg")
    if obs_angle is not None:
        try:
            angle_val = float(obs_angle)
        except (ValueError, TypeError):
            angle_val = 999.0
        if angle_val > thresholds.max_view_zenith_deg:
            result.flags.append(FLAG_HIGH_VZA)
            result.details[FLAG_HIGH_VZA] = (
                f"obs_angle={angle_val:.2f}°, "
                f"max={thresholds.max_view_zenith_deg:.1f}°"
            )

    # --- FLAG_OUTLIER_VI ---
    if all_plot_vi_values is not None:
        outlier_vis: list[str] = []
        for vi_name in thresholds.vi_names_to_check:
            col_key = f"{vi_name}_mean"
            vi_val = plot_row.get(col_key)
            population = all_plot_vi_values.get(vi_name)

            if vi_val is None or population is None:
                continue

            try:
                vi_float = float(vi_val)
            except (ValueError, TypeError):
                continue

            if not np.isfinite(vi_float):
                continue

            is_outlier = _check_outlier(
                vi_float,
                population,
                method=thresholds.vi_outlier_method,
                iqr_factor=thresholds.vi_outlier_iqr_factor,
                zscore_threshold=thresholds.vi_outlier_zscore_threshold,
            )
            if is_outlier:
                outlier_vis.append(vi_name)

        if outlier_vis:
            result.flags.append(FLAG_OUTLIER_VI)
            result.details[FLAG_OUTLIER_VI] = (
                f"Outlier VIs: {', '.join(outlier_vis)}"
            )

    return result


# ---------------------------------------------------------------------------
# Outlier detection helper
# ---------------------------------------------------------------------------


def _check_outlier(
    value: float,
    population: list[float],
    method: str = "iqr",
    iqr_factor: float = 1.5,
    zscore_threshold: float = 3.0,
) -> bool:
    """Check if a value is an outlier relative to a population.

    Parameters
    ----------
    value : float
        Value to check.
    population : list[float]
        Population values for comparison.
    method : str
        'iqr' or 'zscore'.
    iqr_factor : float
        IQR multiplier (for IQR method).
    zscore_threshold : float
        Z-score threshold (for zscore method).

    Returns
    -------
    bool
        True if value is an outlier.
    """
    arr = np.array([v for v in population if np.isfinite(v)])
    if len(arr) < 3:
        return False

    if method == "iqr":
        q1 = np.percentile(arr, 25)
        q3 = np.percentile(arr, 75)
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr
        return bool(value < lower or value > upper)

    elif method == "zscore":
        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std < 1e-12:
            return False
        z = abs(value - mean) / std
        return bool(z > zscore_threshold)

    else:
        logger.warning("Unknown outlier method '%s' — skipping.", method)
        return False


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------


def evaluate_all_plots(
    plot_df: pd.DataFrame,
    thresholds: Optional[PlotQCThresholds] = None,
) -> list[PlotQCResult]:
    """Evaluate QC flags for all plots in a DataFrame.

    Parameters
    ----------
    plot_df : pd.DataFrame
        One row per plot (e.g. Output B or Output D from VI aggregator).
        Must have ``plot_id`` column.
    thresholds : PlotQCThresholds or None
        If None, uses default thresholds.

    Returns
    -------
    list[PlotQCResult]
        One result per plot.
    """
    if thresholds is None:
        thresholds = PlotQCThresholds()

    # Build population VI values for outlier detection
    all_vi_values: dict[str, list[float]] = {}
    for vi_name in thresholds.vi_names_to_check:
        col_key = f"{vi_name}_mean"
        if col_key in plot_df.columns:
            vals = plot_df[col_key].dropna().tolist()
            all_vi_values[vi_name] = vals

    results: list[PlotQCResult] = []
    for _, row in plot_df.iterrows():
        result = evaluate_plot_qc(
            row.to_dict(),
            thresholds=thresholds,
            all_plot_vi_values=all_vi_values,
        )
        results.append(result)

    n_flagged = sum(1 for r in results if not r.passed)
    logger.info(
        "Plot QC: %d/%d plots flagged.",
        n_flagged, len(results),
    )
    return results


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------


def build_plot_qc_summary(
    results: list[PlotQCResult],
) -> pd.DataFrame:
    """Build a summary DataFrame from plot QC results.

    Parameters
    ----------
    results : list[PlotQCResult]
        Output of ``evaluate_all_plots()``.

    Returns
    -------
    pd.DataFrame
        One row per plot: plot_id, n_flags, passed,
        and one boolean column per flag.
    """
    rows: list[dict] = []

    for r in results:
        row: dict[str, Any] = {
            "plot_id": r.plot_id,
            "n_flags": r.n_flags,
            "passed": r.passed,
        }
        for flag_name in ALL_PLOT_FLAGS:
            row[flag_name] = flag_name in r.flags
        row["flag_details"] = "; ".join(
            f"{k}: {v}" for k, v in r.details.items()
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("plot_id").reset_index(drop=True)

    return df
