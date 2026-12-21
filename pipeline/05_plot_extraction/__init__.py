"""
pipeline/05_plot_extraction
================================
Step 5: Plot-level pixel extraction, vegetation masking, and output assembly.

Uses centroid-based polygon scaling (80 % around centroid) with CV-based
alignment refinement for GPS correction.

Provides
--------
CameraParams                   : frozen dataclass for camera parameters.
resolve_intrinsics             : resolve actual (cx, cy, fx, fy) from CameraParams.
ground_to_pixel                : UTM ground point -> image pixel (col, row).
ground_to_pixel_batch          : vectorised batch version.
project_polygon_to_pixels      : project Shapely polygon to pixel coords.
rasterize_polygon_mask         : create boolean mask from pixel polygon.
scale_polygon_by_centroid      : scale polygon around its centroid.
PlotExtractionResult           : per-(capture, plot) extraction result.
extract_plot_reflectance       : extract vegetation pixels for one plot.
extract_plots_for_capture      : batch extraction for all plots in one capture.
extract_plot_crop              : crop reflectance arrays for Output A.
refine_projected_polygon       : CV-based polygon alignment correction.
# Note: SAM2CanopyConfig / lock_polygon_to_canopy_sam2 archived — use 05_ml_canopy instead.
build_output_b_representative  : Output B — representative reflectance stats.
build_output_c_all_captures    : Output C — all-captures reflectance.
build_output_d_weighted_average: Output D — cos-weighted average reflectance.
save_plot_crop_png             : save false-colour crop PNG with polygon overlay.
"""

from pipeline.plot_extraction.alignment_refine import (
    refine_projected_polygon,
    correct_plot_boundary_from_ndvi,
    lock_polygon_to_canopy_from_ndvi,
    inset_polygon_by_distance,
)
from pipeline.plot_extraction.dead_canopy_interp import (
    DeadCanopyRecord,
    is_dead_canopy,
    collect_live_centroid,
    interpolate_dead_canopy,
    apply_dead_canopy_extraction,
)
from pipeline.plot_extraction.image_geo import (
    grid_yaw_deg,
    CameraParams,
    resolve_intrinsics,
    ground_to_pixel,
    ground_to_pixel_batch,
    project_polygon_to_pixels,
    rasterize_polygon_mask,
)
from pipeline.plot_extraction.extractor import (
    PlotExtractionResult,
    scale_polygon_by_centroid,
    extract_plot_reflectance,
    extract_plots_for_capture,
    extract_plot_crop,
)
from pipeline.plot_extraction.output import (
    build_output_b_representative,
    build_output_c_all_captures,
    build_output_d_weighted_average,
    save_plot_crop_png,
)

__all__ = [
    "grid_yaw_deg",
    # Step 5.1 — coordinate transform
    "CameraParams",
    "resolve_intrinsics",
    "ground_to_pixel",
    "ground_to_pixel_batch",
    "project_polygon_to_pixels",
    "rasterize_polygon_mask",
    # Step 5.2 — extraction + masking (centroid scaling + CV refinement)
    "scale_polygon_by_centroid",
    "PlotExtractionResult",
    "extract_plot_reflectance",
    "extract_plots_for_capture",
    "extract_plot_crop",
    "refine_projected_polygon",
    "correct_plot_boundary_from_ndvi",
    "lock_polygon_to_canopy_from_ndvi",
    "inset_polygon_by_distance",
    "DeadCanopyRecord",
    "is_dead_canopy",
    "collect_live_centroid",
    "interpolate_dead_canopy",
    "apply_dead_canopy_extraction",
    # Step 5.3 — output assembly
    "build_output_b_representative",
    "build_output_c_all_captures",
    "build_output_d_weighted_average",
    "save_plot_crop_png",
]
