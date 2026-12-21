"""
tests/test_ml_step56_timing.py
==============================
Guards the timing contract between canopy_seg_check._segment_capture (which
fills the dict) and ml_step56 (which reads fixed keys out of it to build
timing.csv). A renamed or missing key would only surface as a KeyError in the
middle of a 6-minute Step 5 run.

Also asserts the breakdown accounts for the whole measured span — the point of
the breakdown is that Step 5 had ~94 s per run that no timer covered.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from pipeline.ml_canopy._yolo_v5_core import _CaptureCache, _S1Result
from pipeline.ml_canopy.canopy_seg_check import _segment_capture

# Keys ml_step56.py reads out of the timing dict when building timing.csv.
REQUIRED_KEYS = {
    "png_load_s", "sam2_encode_s", "sam2_decode_s",
    "sam2_inference_s", "segment_capture_s",
}


class _StubPredictor:
    """Stands in for the SAM2 predictor: set_image is all an empty capture needs."""

    def __init__(self) -> None:
        self.n_set_image = 0

    def set_image(self, image: np.ndarray) -> None:
        self.n_set_image += 1


def _make_cache(png: Path) -> _CaptureCache:
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(png)
    return _CaptureCache(
        capture_idx="0001", stem="stub_0001_nir_r_g", mat_png=png,
        meta_row=pd.Series(dtype=object), nodes=[], all_anns=[], interior_anns=[],
        width=16, height=16,
    )


def _make_s1(cache: _CaptureCache) -> _S1Result:
    return _S1Result(
        cache=cache, R=np.eye(2), t=np.zeros(2), rot_s1=0.0, trans_px=0.0,
        n_icp_iters_s1=0, fallback_a=False, assignments=[], predicted=[],
        mean_residual=0.0, s0_rot_deg=0.0,
    )


class TestSegmentCaptureTiming:
    def test_fills_every_key_ml_step56_reads(self, tmp_path: Path):
        cache = _make_cache(tmp_path / "stub.png")
        timing: dict[str, float] = {}
        _segment_capture(cache, _make_s1(cache), _StubPredictor(), timing)
        assert REQUIRED_KEYS <= set(timing)

    def test_breakdown_accounts_for_the_whole_span(self, tmp_path: Path):
        cache = _make_cache(tmp_path / "stub.png")
        timing: dict[str, float] = {}
        _segment_capture(cache, _make_s1(cache), _StubPredictor(), timing)
        parts = timing["png_load_s"] + timing["sam2_encode_s"] + timing["sam2_decode_s"]
        assert parts == pytest.approx(timing["segment_capture_s"], abs=1e-3)
        assert timing["sam2_inference_s"] == pytest.approx(
            timing["sam2_encode_s"] + timing["sam2_decode_s"], abs=1e-3)

    def test_timing_optional(self, tmp_path: Path):
        cache = _make_cache(tmp_path / "stub.png")
        _segment_capture(cache, _make_s1(cache), _StubPredictor(), None)  # must not raise


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
