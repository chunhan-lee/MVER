"""
pipeline/02_calibration
============================
Radiometric calibration sub-package.

Public API
----------
    from pipeline.calibration import (
        # Vignette
        build_vignette_map, build_vignette_map_from_meta,
        apply_vignette_correction,
        # Dewarp
        build_camera_matrix, build_distortion_coeffs, build_dewarp_maps,
        apply_dewarp, apply_dewarp_from_maps, apply_dewarp_from_meta,
        # DLS correction
        compute_dls_factor, apply_dls_correction,
        apply_dls_correction_from_meta,
        # Panel detection
        detect_panel_region,
        # Panel capture discovery + selection
        PanelCapture, discover_candidates, score_candidates, pick_default,
        # Panel calibration
        PanelCalibResult, load_panel_albedo, compute_panel_stats,
        fit_single_panel, apply_empirical_line,
        calibrate_panel_image, build_empirical_line_coeffs,
        # Per-capture calibration (Step 2.4 revision)
        calibrate_panel_capture,
        # Full calibration pipeline (Step 2.5)
        calibrate_single_band,
    )
"""

from .vignette import (
    apply_vignette_correction,
    build_vignette_map,
    build_vignette_map_from_meta,
)
from .dewarp import (
    apply_dewarp,
    apply_dewarp_from_maps,
    apply_dewarp_from_meta,
    build_camera_matrix,
    build_distortion_coeffs,
    build_dewarp_maps,
)
from .dls_correction import (
    compute_dls_factor,
    apply_dls_correction,
    apply_dls_correction_from_meta,
)
from .panel_detection import (
    detect_panel_region,
    erode_mask_to_fraction,
)
from .panel_selection import (
    PanelCapture,
    discover_candidates,
    pick_default,
    score_candidates,
)
from .panel_calibration import (
    PanelCalibResult,
    load_panel_albedo,
    compute_panel_stats,
    fit_single_panel,
    apply_empirical_line,
    calibrate_panel_image,
    build_empirical_line_coeffs,
)
from .capture_calibration import (
    calibrate_panel_capture,
)
from .pipeline import (
    calibrate_single_band,
)

__all__ = [
    # Vignette
    "build_vignette_map",
    "build_vignette_map_from_meta",
    "apply_vignette_correction",
    # Dewarp
    "build_camera_matrix",
    "build_distortion_coeffs",
    "build_dewarp_maps",
    "apply_dewarp",
    "apply_dewarp_from_maps",
    "apply_dewarp_from_meta",
    # DLS correction
    "compute_dls_factor",
    "apply_dls_correction",
    "apply_dls_correction_from_meta",
    # Panel detection
    "detect_panel_region",
    "PanelCapture",
    "discover_candidates",
    "score_candidates",
    "pick_default",
    "erode_mask_to_fraction",
    # Panel empirical line calibration
    "PanelCalibResult",
    "load_panel_albedo",
    "compute_panel_stats",
    "fit_single_panel",
    "apply_empirical_line",
    "calibrate_panel_image",
    "build_empirical_line_coeffs",
    # Per-capture calibration
    "calibrate_panel_capture",
    # Full calibration pipeline (Step 2.5)
    "calibrate_single_band",
]
