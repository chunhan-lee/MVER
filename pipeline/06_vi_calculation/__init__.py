"""
pipeline/06_vi_calculation
================================
Step 6: Vegetation index calculation and plot-level aggregation.

Provides
--------
VI_REGISTRY                  : dict mapping VI name → compute function.
register_vi                  : decorator to register new VI functions.
compute_vi                   : compute a single VI by name.
compute_all_vi               : compute multiple VIs at once.
list_available_indices       : list all registered VI names.
get_vi_function              : retrieve a registered VI function.
PlotVIResult                 : per-(capture, plot) VI result container.
compute_vi_for_plot_pixels   : compute VIs from band pixel arrays.
aggregate_vi_stats           : aggregate pixel-level VI into plot stats.
build_vi_output_b            : Output B — representative VI per plot.
build_vi_output_c            : Output C — all-captures VI.
build_vi_output_d            : Output D — cos-weighted average VI per plot.
"""

from pipeline.vi_calculation.indices import (
    VI_REGISTRY,
    BUILTIN_VI_NAMES,
    register_vi,
    compute_vi,
    compute_all_vi,
    list_available_indices,
    get_vi_function,
    load_custom_vis_from_csv,
)
from pipeline.vi_calculation.aggregator import (
    PlotVIResult,
    compute_vi_for_plot_pixels,
    aggregate_vi_stats,
    build_vi_output_b,
    build_vi_output_c,
    build_vi_output_d,
)

__all__ = [
    # indices.py
    "VI_REGISTRY",
    "BUILTIN_VI_NAMES",
    "register_vi",
    "compute_vi",
    "compute_all_vi",
    "list_available_indices",
    "get_vi_function",
    "load_custom_vis_from_csv",
    # aggregator.py
    "PlotVIResult",
    "compute_vi_for_plot_pixels",
    "aggregate_vi_stats",
    "build_vi_output_b",
    "build_vi_output_c",
    "build_vi_output_d",
]
