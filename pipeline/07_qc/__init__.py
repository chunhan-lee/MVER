"""
pipeline/07_qc
===================
Step 7: Quality control — image-level and plot-level flag evaluation
with visualisation report generation.

Provides
--------
Image-level QC (``image_qc``)
    ImageQCThresholds          : frozen dataclass of configurable thresholds.
    ImageQCResult              : per-capture QC result container.
    evaluate_image_qc          : evaluate flags for a single capture.
    evaluate_all_captures      : batch evaluation for all captures.
    build_image_qc_summary     : summary DataFrame builder.

Plot-level QC (``plot_qc``)
    PlotQCThresholds           : frozen dataclass of configurable thresholds.
    PlotQCResult               : per-plot QC result container.
    evaluate_plot_qc           : evaluate flags for a single plot.
    evaluate_all_plots         : batch evaluation for all plots.
    build_plot_qc_summary      : summary DataFrame builder.

Visualisation (``visualizer``)
    plot_ndvi_heatmap          : field NDVI map coloured by plot.
    plot_qc_problem_map        : flag annotation map.
    plot_reflectance_quality   : per-band reflectance distribution.
    plot_qc_summary_dashboard  : flag frequency + pass/fail dashboard.
"""

from pipeline.qc.image_qc import (
    FLAG_RTK,
    FLAG_SURVEY,
    FLAG_VZA,
    FLAG_ALIGN,
    FLAG_REFLECTANCE,
    FLAG_DLS,
    ALL_IMAGE_FLAGS,
    ImageQCThresholds,
    ImageQCResult,
    evaluate_image_qc,
    evaluate_all_captures,
    build_image_qc_summary,
)
from pipeline.qc.plot_qc import (
    FLAG_LOW_COVERAGE,
    FLAG_LOW_PIXEL,
    FLAG_HIGH_VZA,
    FLAG_OUTLIER_VI,
    ALL_PLOT_FLAGS,
    PlotQCThresholds,
    PlotQCResult,
    evaluate_plot_qc,
    evaluate_all_plots,
    build_plot_qc_summary,
)
from pipeline.qc.visualizer import (
    plot_ndvi_heatmap,
    plot_qc_problem_map,
    plot_reflectance_quality,
    plot_qc_summary_dashboard,
)

__all__ = [
    # Image-level QC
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
    # Plot-level QC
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
    # Visualisation
    "plot_ndvi_heatmap",
    "plot_qc_problem_map",
    "plot_reflectance_quality",
    "plot_qc_summary_dashboard",
]
