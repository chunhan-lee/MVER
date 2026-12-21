"""
pipeline/03_geolocation
============================
Step 3: Ground footprint computation, capture filtering, and GeoDataFrame assembly.

Provides
--------
compute_footprint          : project one capture's image corners onto the ground.
batch_compute_footprints   : process a full metadata DataFrame.
FootprintResult            : result dataclass.
filter_captures_by_vza     : exclude oblique (return-trip / departure) captures.
FilterReport               : filtering result container.
build_capture_geodataframe : assemble per-capture GeoDataFrame.
save_geodataframe          : persist GeoDataFrame to disk (GeoPackage).
"""

from pipeline.geolocation.footprint import (
    FootprintResult,
    compute_footprint,
    batch_compute_footprints,
)
from pipeline.geolocation.capture_filter import (
    FilterReport,
    filter_captures_by_vza,
)
from pipeline.geolocation.geodataframe_builder import (
    build_capture_geodataframe,
    save_geodataframe,
)

__all__ = [
    # Step 3.1 — footprint computation
    "FootprintResult",
    "compute_footprint",
    "batch_compute_footprints",
    # Step 3.2 — filtering & GeoDataFrame
    "FilterReport",
    "filter_captures_by_vza",
    "build_capture_geodataframe",
    "save_geodataframe",
]
