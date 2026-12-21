"""
tests/test_pipeline.py
======================
Unit tests for pipeline/02_calibration/pipeline.py.

Covers:
    - calibrate_single_band: full pipeline (Dewarp → Vignette → DLS → Empirical Line)
    - _check_and_mask_out_of_range: out-of-range detection and NaN masking
    - Integration with real M3M capture (skipped if data absent)

Run with:
    pytest pipeline/tests/test_pipeline.py -v
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pipeline  # noqa: F401
from pipeline.calibration.pipeline import (
    calibrate_single_band,
    _check_and_mask_out_of_range,
    _OOR_WARN_FRACTION,
)


# ---------------------------------------------------------------------------
# Synthetic metadata fixture
# ---------------------------------------------------------------------------

def _make_band_meta(
    *,
    band_name: str = "Green",
    bits: int = 16,
    black_level: float = 3200.0,
    sensor_gain: float = 1.0,
    exposure_us: float = 5000.0,
    sensor_gain_adj: float = 1.0,
    irradiance: float = 1.0,
) -> dict:
    """Build a minimal band_meta dict for testing."""
    return {
        "BandName": band_name,
        "BitsPerSample": bits,
        "BlackLevel": black_level,
        "SensorGain": sensor_gain,
        "ExposureTime": exposure_us,
        "SensorGainAdjustment": sensor_gain_adj,
        "Irradiance": irradiance,
        # Dewarp: identity (zero distortion)
        "DewarpData": {
            "fx": 2200.0, "fy": 2200.0,
            "cx": 0.0, "cy": 0.0,
            "k1": 0.0, "k2": 0.0,
            "p1": 0.0, "p2": 0.0,
            "k3": 0.0,
        },
        "CalibratedOpticalCenterX": 50.0,
        "CalibratedOpticalCenterY": 37.5,
        # Vignette: flat (no correction needed)
        "VignettingData": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }


# ---------------------------------------------------------------------------
# Tests for _check_and_mask_out_of_range
# ---------------------------------------------------------------------------

class TestCheckAndMaskOutOfRange:
    """Tests for the out-of-range check helper."""

    def test_all_in_range_no_nan(self):
        """All pixels in [0, 1] → no NaN introduced."""
        img = np.array([[0.0, 0.5], [0.8, 1.0]], dtype=np.float32)
        result = _check_and_mask_out_of_range(img, "Green")
        assert not np.any(np.isnan(result))
        np.testing.assert_array_equal(result, img)

    def test_over_pixels_become_nan(self):
        """Pixels > 1.0 are set to NaN."""
        img = np.array([[0.5, 1.5], [0.3, 2.0]], dtype=np.float32)
        result = _check_and_mask_out_of_range(img, "Green")
        assert np.isnan(result[0, 1])
        assert np.isnan(result[1, 1])
        assert not np.isnan(result[0, 0])
        assert not np.isnan(result[1, 0])

    def test_under_pixels_become_nan(self):
        """Pixels < 0.0 are set to NaN."""
        img = np.array([[0.5, -0.1], [0.3, -1.0]], dtype=np.float32)
        result = _check_and_mask_out_of_range(img, "Green")
        assert np.isnan(result[0, 1])
        assert np.isnan(result[1, 1])
        assert not np.isnan(result[0, 0])

    def test_existing_nan_preserved(self):
        """Pre-existing NaN (e.g. dewarp borders) are preserved and not counted."""
        img = np.array([[np.nan, 0.5], [0.3, 0.8]], dtype=np.float32)
        result = _check_and_mask_out_of_range(img, "Green")
        assert np.isnan(result[0, 0])
        assert result[0, 1] == pytest.approx(0.5)

    def test_boundary_values_not_masked(self):
        """Exactly 0.0 and 1.0 are valid (not out-of-range)."""
        img = np.array([[0.0, 1.0]], dtype=np.float32)
        result = _check_and_mask_out_of_range(img, "Green")
        assert not np.any(np.isnan(result))

    def test_all_nan_no_crash(self):
        """All-NaN image does not crash."""
        img = np.full((3, 3), np.nan, dtype=np.float32)
        result = _check_and_mask_out_of_range(img, "Green")
        assert np.all(np.isnan(result))

    def test_warning_above_threshold(self, caplog):
        """WARNING logged when OOR fraction > 5%."""
        # 6 out of 10 pixels are out of range (60%)
        img = np.array(
            [[0.5, 1.5, 2.0, -0.1, -0.5, 1.2, 0.3, 0.8, 1.1, -0.3]],
            dtype=np.float32,
        )
        with caplog.at_level(logging.WARNING):
            _check_and_mask_out_of_range(img, "TestBand")
        assert any("out of [0,1]" in msg for msg in caplog.messages)

    def test_no_warning_below_threshold(self, caplog):
        """No WARNING when OOR fraction <= 5%."""
        # 1 out of 100 pixels is out of range (1%)
        img = np.full((10, 10), 0.5, dtype=np.float32)
        img[0, 0] = 1.5
        with caplog.at_level(logging.WARNING):
            _check_and_mask_out_of_range(img, "TestBand")
        assert not any("out of [0,1]" in msg for msg in caplog.messages)

    def test_does_not_modify_input(self):
        """Original array is not mutated."""
        img = np.array([[0.5, 1.5]], dtype=np.float32)
        original = img.copy()
        _check_and_mask_out_of_range(img, "Green")
        np.testing.assert_array_equal(img, original)


# ---------------------------------------------------------------------------
# Tests for calibrate_single_band (synthetic data)
# ---------------------------------------------------------------------------

class TestCalibrateSingleBand:
    """Tests with synthetic data (no real TIF files needed)."""

    def test_output_shape_and_dtype(self):
        """Output matches input shape, dtype float32."""
        H, W = 75, 100
        raw = np.full((H, W), 10000, dtype=np.uint16)
        meta = _make_band_meta()
        result = calibrate_single_band(raw, meta, calib_slope=1.0)
        assert result.shape == (H, W)
        assert result.dtype == np.float32

    def test_uniform_image_produces_uniform_reflectance(self):
        """Uniform raw DN → uniform reflectance (within tolerance)."""
        H, W = 75, 100
        dn = 10000
        raw = np.full((H, W), dn, dtype=np.uint16)
        meta = _make_band_meta(
            black_level=3200.0,
            sensor_gain=1.0,
            exposure_us=5000.0,
            sensor_gain_adj=1.0,
            irradiance=1.0,
        )
        # Expected X_rel = (DN - BL) * k
        # k = SGA / (2^16 * SG * ET_s * Irr) = 1/(65536 * 1 * 0.005 * 1) = 1/327.68
        k = 1.0 / (65536.0 * 1.0 * 0.005 * 1.0)
        expected_x_rel = (dn - 3200.0) * k
        slope = 0.5 / expected_x_rel  # target 0.5 reflectance
        result = calibrate_single_band(raw, meta, calib_slope=slope)

        # Check center region (avoid border effects from dewarp)
        center = result[20:55, 20:80]
        valid = center[~np.isnan(center)]
        assert len(valid) > 0
        assert np.allclose(valid, 0.5, atol=0.02)

    def test_zero_dn_rows_become_nan(self):
        """Rows at DN 0 and the rows next to them → NaN; the rest of the image is untouched."""
        H, W = 75, 100
        raw = np.full((H, W), 10000, dtype=np.uint16)
        raw[30:35] = 0
        meta = _make_band_meta(black_level=3200.0)
        result = calibrate_single_band(raw, meta, calib_slope=0.001)
        assert np.isnan(result[30:35]).all()
        assert np.isnan(result[27:30]).all() and np.isnan(result[35:38]).all()
        assert np.isfinite(result[10:26, 20:80]).all()
        assert np.isfinite(result[39:60, 20:80]).all()

    def test_scrambled_row_becomes_nan(self):
        """A row with dark pixels among bright ones is lost as a whole, not pixel by pixel."""
        raw = np.full((75, 100), 10000, dtype=np.uint16)
        raw[30, ::10] = 0  # 10 % of the row
        result = calibrate_single_band(raw, _make_band_meta(), calib_slope=0.001)
        assert np.isnan(result[30]).all()

    def test_few_dark_pixels_do_not_lose_the_row(self):
        """Below the row fraction nothing is masked: this guard is for stalled rows only."""
        raw = np.full((75, 100), 10000, dtype=np.uint16)
        raw[30, 50] = 0  # 1 % of the row
        result = calibrate_single_band(raw, _make_band_meta(), calib_slope=0.001)
        assert np.isfinite(result[30, 20:45]).all()

    def test_high_slope_causes_over_range(self):
        """Very high slope → reflectance > 1 → NaN."""
        H, W = 75, 100
        raw = np.full((H, W), 30000, dtype=np.uint16)
        meta = _make_band_meta()
        # Use extremely high slope to force reflectance >> 1
        result = calibrate_single_band(raw, meta, calib_slope=1e6)
        center = result[20:55, 20:80]
        # All center pixels should be NaN (reflectance >> 1)
        assert np.all(np.isnan(center))

    def test_intercept_applied(self):
        """Non-zero intercept is added to reflectance."""
        H, W = 75, 100
        raw = np.full((H, W), 10000, dtype=np.uint16)
        meta = _make_band_meta()

        result_no_int = calibrate_single_band(raw, meta, calib_slope=0.001)
        result_with_int = calibrate_single_band(
            raw, meta, calib_slope=0.001, calib_intercept=0.1
        )

        # Center pixels: with intercept should be ~0.1 higher
        c1 = result_no_int[30:50, 30:70]
        c2 = result_with_int[30:50, 30:70]
        valid1 = c1[~np.isnan(c1)]
        valid2 = c2[~np.isnan(c2)]
        if len(valid1) > 0 and len(valid2) > 0:
            diff = np.mean(valid2) - np.mean(valid1)
            assert abs(diff - 0.1) < 0.02

    def test_missing_dewarp_key_raises(self):
        """Missing DewarpData raises ValueError."""
        raw = np.full((75, 100), 10000, dtype=np.uint16)
        meta = _make_band_meta()
        del meta["DewarpData"]
        with pytest.raises(ValueError, match="DewarpData"):
            calibrate_single_band(raw, meta, calib_slope=1.0)

    def test_missing_vignette_key_raises(self):
        """Missing VignettingData raises ValueError."""
        raw = np.full((75, 100), 10000, dtype=np.uint16)
        meta = _make_band_meta()
        del meta["VignettingData"]
        with pytest.raises(ValueError, match="VignettingData"):
            calibrate_single_band(raw, meta, calib_slope=1.0)

    def test_missing_dls_key_raises(self):
        """Missing Irradiance raises ValueError."""
        raw = np.full((75, 100), 10000, dtype=np.uint16)
        meta = _make_band_meta()
        del meta["Irradiance"]
        with pytest.raises(ValueError, match="Missing required metadata"):
            calibrate_single_band(raw, meta, calib_slope=1.0)


# ---------------------------------------------------------------------------
# Integration test with real M3M data
# ---------------------------------------------------------------------------

# Path to a real M3M capture (Green band)
_DATA_ROOT = Path(__file__).parent.parent.parent / "data" / "raw_images" / "2025-05-06"
_FIELD_GREEN_TIF = _DATA_ROOT / "DJI_20250506131336_0050_MS_G.TIF"
_HAS_REAL_DATA = _FIELD_GREEN_TIF.exists()


@pytest.mark.skipif(not _HAS_REAL_DATA, reason="Real TIF data not available")
class TestIntegrationRealData:
    """Integration tests using real M3M images."""

    def test_full_pipeline_with_real_image(self):
        """Run full pipeline on a real M3M Green band field image."""
        import PIL.Image as PilImage
        from pipeline.metadata.parser import _parse_single_band

        raw = np.array(PilImage.open(_FIELD_GREEN_TIF)).astype(np.uint16)
        meta = _parse_single_band(_FIELD_GREEN_TIF)

        # Use a reasonable slope for Green band (~20–60 typical)
        result = calibrate_single_band(
            raw, meta,
            calib_slope=30.0,
            calib_intercept=0.0,
        )

        assert result.shape == raw.shape
        assert result.dtype == np.float32

        # At least some valid pixels
        valid = result[~np.isnan(result)]
        assert len(valid) > 0

        # Valid pixels should be in [0, 1]
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 1.0)
