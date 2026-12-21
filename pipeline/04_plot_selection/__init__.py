"""
pipeline/04_plot_selection
==============================
Step 4: Plot-to-image assignment — spatial matching, best-capture selection,
and coverage statistics.

Provides
--------
load_plot_boundaries          : read field-plot shapefile into a GeoDataFrame.
compute_spatial_matches       : find all (capture, plot) pairs with sufficient
                                footprint overlap and compute viewing geometry.
select_representative_captures: pick the best capture per plot.
build_coverage_report         : summary statistics of matching quality.
CoverageReport                : frozen dataclass for the report.
"""

from pipeline.plot_selection.spatial_match import (
    load_plot_boundaries,
    compute_spatial_matches,
)
from pipeline.plot_selection.selector import (
    CoverageReport,
    build_coverage_report,
    select_representative_captures,
)

__all__ = [
    # Step 4.1 — spatial matching
    "load_plot_boundaries",
    "compute_spatial_matches",
    # Step 4.2 — representative selection & report
    "select_representative_captures",
    "build_coverage_report",
    "CoverageReport",
]
