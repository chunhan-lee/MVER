"""
04_plot_selection/selector.py
=============================
Step 4b: Select the representative (best) capture for each plot and
compile per-plot assignment statistics.

Selection strategy
------------------
For each plot, from the qualified matches (coverage >= threshold):

1. **RtkFlag = 50** (Fixed solution) is already enforced in ``spatial_match``.
2. **pixel_vza_deg** (primary) — smallest pixel-space observation angle wins.
   This is the true angular offset of the detected canopy centre from the
   camera principal point, computed by ``run_canopy_detection`` (Step 4a).
   Falls back to **nadir_distance_m** when ``pixel_vza_deg`` is absent.
3. **Tie-breaker** — if the top two pixel_vza_deg values differ by < 0.5°
   (or nadir distances differ by < 1 m in fallback mode), prefer higher
   *coverage_ratio*.

Public API
----------
select_representative_captures
    One-call function: matches DataFrame -> per-plot assignment DataFrame.
build_coverage_report
    Summary statistics about the spatial matching quality.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "select_representative_captures",
    "build_coverage_report",
    "CoverageReport",
]


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CoverageReport:
    """Summary statistics of the plot-capture spatial matching.

    Attributes
    ----------
    n_plots_total : int
        Total number of plots in the field layout.
    n_plots_matched : int
        Number of plots with at least one qualified capture.
    n_plots_unmatched : int
        Number of plots with **no** qualified capture.
    unmatched_plot_ids : list[str]
        IDs of unmatched plots.
    qualified_counts : pd.Series
        Number of qualified captures per matched plot (indexed by plot_id).
    min_nadir_distances : pd.Series
        Minimum nadir distance (m) per matched plot.
    mean_observation_angles : pd.Series
        Mean observation angle (deg) per matched plot.
    """

    n_plots_total: int
    n_plots_matched: int
    n_plots_unmatched: int
    unmatched_plot_ids: list[str] = field(default_factory=list)
    qualified_counts: pd.Series = field(
        default_factory=lambda: pd.Series(dtype="int64"),
    )
    min_nadir_distances: pd.Series = field(
        default_factory=lambda: pd.Series(dtype="float64"),
    )
    mean_observation_angles: pd.Series = field(
        default_factory=lambda: pd.Series(dtype="float64"),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def select_representative_captures(
    matches_df: pd.DataFrame,
    nadir_tie_tolerance_m: float = 1.0,
    pixel_vza_tie_tolerance_deg: float = 0.5,
) -> pd.DataFrame:
    """Select the best (representative) capture for each plot.

    Parameters
    ----------
    matches_df : pd.DataFrame
        Output of ``compute_spatial_matches`` (optionally augmented with
        ``pixel_vza_deg`` by ``run_canopy_detection``).  Required columns:
        ``plot_id``, ``CaptureUUID``, ``nadir_distance_m``,
        ``view_zenith_deg``, ``coverage_ratio``.
        Optional column: ``pixel_vza_deg`` — when present, used as the
        primary sort key instead of ``nadir_distance_m``.
    nadir_tie_tolerance_m : float
        Tie tolerance [m] for the ``nadir_distance_m`` fallback.
    pixel_vza_tie_tolerance_deg : float
        Tie tolerance [°] for ``pixel_vza_deg`` — if the two smallest
        values differ by less than this, break by *coverage_ratio*.

    Returns
    -------
    pd.DataFrame
        One row per plot, columns:

        - ``plot_id`` (str)
        - ``representative_capture_uuid`` (str)
        - ``nadir_distance_m`` (float)
        - ``view_zenith_deg`` (float)
        - ``pixel_vza_deg`` (float) — NaN when pixel_vza unavailable
        - ``coverage_ratio`` (float)
        - ``n_qualified_captures`` (int)

        Sorted by ``plot_id``.
        Empty DataFrame (with correct columns) if *matches_df* is empty.

    Raises
    ------
    ValueError
        If required columns are missing from *matches_df*.
    """
    _validate_matches_df(matches_df)

    if len(matches_df) == 0:
        return _empty_assignment_df()

    use_pixel_vza = "pixel_vza_deg" in matches_df.columns and matches_df[
        "pixel_vza_deg"
    ].notna().any()

    assignments: list[dict] = []

    for plot_id, group in matches_df.groupby("plot_id", sort=True):
        best = _pick_best_capture(
            group,
            nadir_tie_tolerance_m=nadir_tie_tolerance_m,
            pixel_vza_tie_tolerance_deg=pixel_vza_tie_tolerance_deg,
            use_pixel_vza=use_pixel_vza,
        )
        pv = float(best["pixel_vza_deg"]) if use_pixel_vza else float("nan")
        assignments.append({
            "plot_id": plot_id,
            "representative_capture_uuid": best["CaptureUUID"],
            "nadir_distance_m": best["nadir_distance_m"],
            "view_zenith_deg": best["view_zenith_deg"],
            "pixel_vza_deg": pv,
            "coverage_ratio": best["coverage_ratio"],
            "n_qualified_captures": len(group),
        })

    df = pd.DataFrame(assignments)
    df = df.sort_values("plot_id").reset_index(drop=True)

    sort_key = "pixel_vza_deg" if use_pixel_vza else "nadir_distance_m"
    logger.info(
        "Representative selection: %d plots assigned "
        "(sort key: %s, mean qualified per plot = %.1f).",
        len(df), sort_key, df["n_qualified_captures"].mean(),
    )
    return df


def build_coverage_report(
    matches_df: pd.DataFrame,
    all_plot_ids: list[str] | pd.Series,
) -> CoverageReport:
    """Build a summary report of spatial matching quality.

    Parameters
    ----------
    matches_df : pd.DataFrame
        Output of ``compute_spatial_matches``.
    all_plot_ids : list or pd.Series
        Complete list of plot IDs in the field layout (from the shapefile).

    Returns
    -------
    CoverageReport
        Frozen dataclass with summary statistics.
    """
    all_ids = set(pd.Series(all_plot_ids).astype(str))
    matched_ids = set(matches_df["plot_id"].unique()) if len(matches_df) > 0 else set()
    unmatched = sorted(all_ids - matched_ids)

    if len(matches_df) > 0:
        per_plot = matches_df.groupby("plot_id")
        qualified_counts = per_plot.size().astype("int64")
        min_nadir = per_plot["nadir_distance_m"].min()
        mean_obs = per_plot["view_zenith_deg"].mean()
    else:
        qualified_counts = pd.Series(dtype="int64")
        min_nadir = pd.Series(dtype="float64")
        mean_obs = pd.Series(dtype="float64")

    report = CoverageReport(
        n_plots_total=len(all_ids),
        n_plots_matched=len(matched_ids),
        n_plots_unmatched=len(unmatched),
        unmatched_plot_ids=unmatched,
        qualified_counts=qualified_counts,
        min_nadir_distances=min_nadir,
        mean_observation_angles=mean_obs,
    )

    logger.info(
        "CoverageReport: %d/%d plots matched, %d unmatched. "
        "Qualified captures per plot: min=%d, max=%d, median=%.0f.",
        report.n_plots_matched, report.n_plots_total, report.n_plots_unmatched,
        int(qualified_counts.min()) if len(qualified_counts) > 0 else 0,
        int(qualified_counts.max()) if len(qualified_counts) > 0 else 0,
        float(qualified_counts.median()) if len(qualified_counts) > 0 else 0,
    )

    if report.n_plots_unmatched > 0:
        logger.warning(
            "%d plots have NO qualified captures: %s",
            report.n_plots_unmatched, unmatched[:20],
        )

    return report


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _pick_best_capture(
    group: pd.DataFrame,
    nadir_tie_tolerance_m: float,
    pixel_vza_tie_tolerance_deg: float = 0.5,
    use_pixel_vza: bool = False,
) -> pd.Series:
    """Choose the best capture from a per-plot group.

    When ``use_pixel_vza`` is True: sort by ``pixel_vza_deg`` ascending;
    if top-2 differ by < *pixel_vza_tie_tolerance_deg*, pick by larger
    ``coverage_ratio``.

    Otherwise (fallback): sort by ``nadir_distance_m`` ascending;
    if top-2 differ by < *nadir_tie_tolerance_m*, pick by larger
    ``coverage_ratio``.
    """
    if use_pixel_vza:
        sorted_group = group.sort_values(
            "pixel_vza_deg", ascending=True,
        ).reset_index(drop=True)
    else:
        sorted_group = group.sort_values(
            "nadir_distance_m", ascending=True,
        ).reset_index(drop=True)

    if len(sorted_group) == 1:
        return sorted_group.iloc[0]

    first = sorted_group.iloc[0]
    second = sorted_group.iloc[1]

    if use_pixel_vza:
        diff = abs(float(first["pixel_vza_deg"]) - float(second["pixel_vza_deg"]))
        tolerance = pixel_vza_tie_tolerance_deg
    else:
        diff = abs(first["nadir_distance_m"] - second["nadir_distance_m"])
        tolerance = nadir_tie_tolerance_m

    if diff < tolerance:
        # Tie-break: prefer higher coverage
        if second["coverage_ratio"] > first["coverage_ratio"]:
            return second

    return first


def _validate_matches_df(df: pd.DataFrame) -> None:
    """Ensure required columns exist in the matches DataFrame."""
    required = {
        "plot_id", "CaptureUUID", "nadir_distance_m",
        "view_zenith_deg", "coverage_ratio",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"matches_df missing required columns: {missing}")





def _empty_assignment_df() -> pd.DataFrame:
    """Return an empty DataFrame with the standard assignment schema."""
    return pd.DataFrame(columns=[
        "plot_id", "representative_capture_uuid",
        "nadir_distance_m", "view_zenith_deg",
        "pixel_vza_deg", "coverage_ratio", "n_qualified_captures",
    ])
