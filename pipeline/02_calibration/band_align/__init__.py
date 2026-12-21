"""
pipeline/02_calibration/band_align
========================================
Band-to-band image alignment sub-package.

Alignment is CalibratedHMatrix-only (DJI guide Step 3). ORB feature-matching
refinement was evaluated and dropped — see _archived/band_align_orb/ — after
visual + numeric comparison on two datasets showed no alignment benefit over
plain H-matrix, plus a since-fixed bug where ORB silently replaced calibrated
reflectance with raw DN for refined bands.

Public API
----------
    from pipeline.band_align.registration import (
        apply_band_alignment,
        apply_band_alignment_from_meta,
        align_capture_bands,
    )
    from pipeline.band_align.quality_check import (
        compute_nmi,
        check_alignment_quality,
        plot_alignment_report,
    )
"""

from .registration import (
    apply_band_alignment,
    apply_band_alignment_from_meta,
    align_capture_bands,
)
from .quality_check import (
    compute_nmi,
    check_alignment_quality,
    plot_alignment_report,
)

__all__ = [
    # registration
    "apply_band_alignment",
    "apply_band_alignment_from_meta",
    "align_capture_bands",
    # quality_check
    "compute_nmi",
    "check_alignment_quality",
    "plot_alignment_report",
]
