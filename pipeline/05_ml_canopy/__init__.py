"""pipeline/ml_canopy — ML canopy segmentation and plot assignment.

Replaces the geometry-only Steps 5–6 with:
  - YOLO-rotation v5: two-stage ICP alignment (Stage 0 / consensus / Stage 1 + Safety A/B)
  - SAM2 box-prompt segmentation: pixel-precise canopy masks
  - Reflectance extraction from SAM2 masks + NDVI vegetation filter
  - Label-slip repair across the flight (_label_unwrap)
  - VI computation (the 25 default indices in VI_REGISTRY) via pipeline.vi_calculation

Main entry point:
    from pipeline.ml_canopy.ml_step56 import run_ml_canopy_step_5_and_6
"""
from __future__ import annotations

from pipeline.ml_canopy.ml_step56 import run_ml_canopy_step_5_and_6, MLCanopyArtifacts
from pipeline.ml_canopy.flight_classify import classify_captures

__all__ = [
    "run_ml_canopy_step_5_and_6",
    "MLCanopyArtifacts",
    "classify_captures",
]
