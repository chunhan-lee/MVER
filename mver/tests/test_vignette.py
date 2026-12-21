"""
tests/test_vignette.py
======================
Unit and integration tests for mver/02_calibration/vignette.py.

Covers:
    - build_vignette_map: formula correctness, gain at centre, gain at corners,
      Horner's method consistency, invalid input handling
    - apply_vignette_correction: output dtype, shape, identity gain, value scaling
    - build_vignette_map_from_meta: metadata dict extraction
    - Integration: apply to a real M3M capture (skipped if data absent)

Run with:
    pytest tests/test_vignette.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mver  # noqa: F401 — triggers submodule registration
from mver.calibration.vignette import (
    apply_vignette_correction,
    build_vignette_map,
    build_vignette_map_from_meta,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Coefficients taken from a real DJI M3M NIR band (capture 0001, 2025-05-06)
_REAL_COEFFS_NIR: list[float] = [
    -0.000101228,
    1.676563e-06,
    -4.420394e-09,
    6.78413e-12,
    -4.755468e-15,
    1.271836e-18,
]

_H, _W = 1944, 2592          # M3M multispectral image dimensions
_CX, _CY = 1296.0, 972.0    # M3M designed optical centre


def _naive_gain(r: float, k: list[float]) -> float:
    """Reference implementation without Horner's method."""
    return (1.0
            + k[0] * r
            + k[1] * r ** 2
            + k[2] * r ** 3
            + k[3] * r ** 4
            + k[4] * r ** 5
            + k[5] * r ** 6)


# ---------------------------------------------------------------------------
# build_vignette_map
# ---------------------------------------------------------------------------

class TestBuildVignetteMap:

    def test_output_shape_and_dtype(self):
        vmap = build_vignette_map(_REAL_COEFFS_NIR, _CX, _CY, _H, _W)
        assert vmap.shape == (_H, _W)
        assert vmap.dtype == np.float32

    def test_gain_at_centre_is_one(self):
        """At the optical centre r=0, gain must equal 1.0."""
        vmap = build_vignette_map(_REAL_COEFFS_NIR, _CX, _CY, _H, _W)
        # Nearest pixel to optical centre
        row_c, col_c = round(_CY), round(_CX)
        assert vmap[row_c, col_c] == pytest.approx(1.0, abs=1e-5)

    def test_gain_symmetric_around_centre(self):
        """Gain at symmetric pixels equidistant from centre must be equal."""
        vmap = build_vignette_map(_REAL_COEFFS_NIR, _CX, _CY, _H, _W)
        row_c, col_c = int(_CY), int(_CX)
        delta = 200  # pixels
        # Left / Right
        np.testing.assert_allclose(
            vmap[row_c, col_c - delta],
            vmap[row_c, col_c + delta],
            rtol=1e-5,
        )
        # Up / Down
        np.testing.assert_allclose(
            vmap[row_c - delta, col_c],
            vmap[row_c + delta, col_c],
            rtol=1e-5,
        )

    def test_gain_matches_naive_formula_at_corners(self):
        """Gain at all four corners should match the reference naive formula."""
        vmap = build_vignette_map(_REAL_COEFFS_NIR, _CX, _CY, _H, _W)
        corners = [(0, 0), (0, _W - 1), (_H - 1, 0), (_H - 1, _W - 1)]
        for row, col in corners:
            r = np.sqrt((col - _CX) ** 2 + (row - _CY) ** 2)
            expected = _naive_gain(r, _REAL_COEFFS_NIR)
            np.testing.assert_allclose(
                float(vmap[row, col]),
                expected,
                rtol=1e-5,
                err_msg=f"Mismatch at corner ({row}, {col})",
            )

    def test_gain_matches_naive_formula_random_pixels(self, rng=None):
        """Spot-check 100 random pixels against the reference formula."""
        if rng is None:
            rng = np.random.default_rng(42)
        vmap = build_vignette_map(_REAL_COEFFS_NIR, _CX, _CY, _H, _W)
        rows = rng.integers(0, _H, size=100)
        cols = rng.integers(0, _W, size=100)
        for row, col in zip(rows, cols):
            r = np.sqrt((col - _CX) ** 2 + (row - _CY) ** 2)
            expected = _naive_gain(r, _REAL_COEFFS_NIR)
            np.testing.assert_allclose(
                float(vmap[row, col]),
                expected,
                rtol=1e-5,
                err_msg=f"Mismatch at pixel ({row}, {col})",
            )

    def test_zero_coefficients_gives_all_ones(self):
        """If all polynomial coefficients are zero, gain should be 1 everywhere."""
        vmap = build_vignette_map([0.0] * 6, _CX, _CY, _H, _W)
        np.testing.assert_allclose(vmap, np.ones((_H, _W), dtype=np.float32), rtol=1e-6)

    def test_invalid_coefficient_count_raises(self):
        with pytest.raises(ValueError, match="6 coefficients"):
            build_vignette_map([0.1, 0.2], _CX, _CY, _H, _W)

    def test_all_pixels_positive(self):
        """All gain values should be strictly positive for real M3M coefficients."""
        vmap = build_vignette_map(_REAL_COEFFS_NIR, _CX, _CY, _H, _W)
        assert (vmap > 0).all(), "Some gain values are non-positive"

    @pytest.mark.parametrize("band_coeffs", [
        # Green (example coefficients — structure is the same per band)
        [-0.000070832, 1.829488e-06, -5.307911e-09, 8.820567e-12, -6.663875e-15, 1.885447e-18],
        # NIR real
        _REAL_COEFFS_NIR,
    ])
    def test_corner_gain_greater_than_centre(self, band_coeffs):
        """Vignetting darkens corners; correcting should give gain > 1 at corners."""
        vmap = build_vignette_map(band_coeffs, _CX, _CY, _H, _W)
        corner_gain = float(vmap[0, 0])
        centre_gain = float(vmap[int(_CY), int(_CX)])
        assert corner_gain > centre_gain, (
            f"Corner gain {corner_gain:.4f} not greater than centre gain {centre_gain:.4f}"
        )


# ---------------------------------------------------------------------------
# apply_vignette_correction
# ---------------------------------------------------------------------------

class TestApplyVignetteCorrection:

    def test_output_dtype_is_float32(self):
        dummy_img = np.full((10, 10), 5000, dtype=np.uint16)
        vmap = np.ones((10, 10), dtype=np.float32)
        result = apply_vignette_correction(dummy_img, vmap)
        assert result.dtype == np.float32

    def test_identity_gain_preserves_values(self):
        """Gain of 1 everywhere should return image unchanged."""
        img = np.arange(100, dtype=np.uint16).reshape(10, 10)
        vmap = np.ones((10, 10), dtype=np.float32)
        result = apply_vignette_correction(img, vmap)
        np.testing.assert_allclose(result, img.astype(np.float32))

    def test_uniform_gain_scales_uniformly(self):
        img = np.full((5, 5), 1000, dtype=np.uint16)
        vmap = np.full((5, 5), 1.5, dtype=np.float32)
        result = apply_vignette_correction(img, vmap)
        np.testing.assert_allclose(result, 1500.0, rtol=1e-5)

    def test_shape_mismatch_raises(self):
        img  = np.zeros((10, 10), dtype=np.uint16)
        vmap = np.ones((8, 8),    dtype=np.float32)
        with pytest.raises(ValueError, match="does not match"):
            apply_vignette_correction(img, vmap)

    def test_float_input_image(self):
        """Float32 input should work the same as uint16."""
        img_u16 = np.full((10, 10), 4000, dtype=np.uint16)
        img_f32 = img_u16.astype(np.float32)
        vmap = build_vignette_map(_REAL_COEFFS_NIR, 5.0, 5.0, 10, 10)
        r_u16 = apply_vignette_correction(img_u16, vmap)
        r_f32 = apply_vignette_correction(img_f32, vmap)
        np.testing.assert_allclose(r_u16, r_f32, rtol=1e-5)


# ---------------------------------------------------------------------------
# build_vignette_map_from_meta
# ---------------------------------------------------------------------------

class TestBuildVignetteMapFromMeta:

    def test_valid_meta_dict(self):
        meta = {
            "VignettingData":          _REAL_COEFFS_NIR,
            "CalibratedOpticalCenterX": _CX,
            "CalibratedOpticalCenterY": _CY,
        }
        vmap = build_vignette_map_from_meta(meta, _H, _W)
        assert vmap.shape == (_H, _W)

    def test_missing_vignetting_data_raises(self):
        meta = {
            "CalibratedOpticalCenterX": _CX,
            "CalibratedOpticalCenterY": _CY,
        }
        with pytest.raises(ValueError, match="VignettingData"):
            build_vignette_map_from_meta(meta, _H, _W)

    def test_missing_optical_center_raises(self):
        meta = {"VignettingData": _REAL_COEFFS_NIR}
        with pytest.raises(ValueError, match="CalibratedOpticalCenterX"):
            build_vignette_map_from_meta(meta, _H, _W)

    def test_result_equals_direct_call(self):
        """Convenience wrapper must produce identical output to direct call."""
        meta = {
            "VignettingData":          _REAL_COEFFS_NIR,
            "CalibratedOpticalCenterX": _CX,
            "CalibratedOpticalCenterY": _CY,
        }
        v_meta   = build_vignette_map_from_meta(meta, _H, _W)
        v_direct = build_vignette_map(_REAL_COEFFS_NIR, _CX, _CY, _H, _W)
        np.testing.assert_array_equal(v_meta, v_direct)


# ---------------------------------------------------------------------------
# Integration test against real images (skipped if data not available)
# ---------------------------------------------------------------------------

_DATA_DIR = (
    Path(__file__).parent.parent.parent
    / "data" / "raw_images" / "2025-05-06"
)

_SAMPLE_IDX = "0001"


def _get_sample_path(band_suffix: str) -> Path | None:
    """Return path to a sample M3M image or None if not available."""
    candidates = list(_DATA_DIR.glob(f"DJI_*_{_SAMPLE_IDX}_{band_suffix}.TIF"))
    return candidates[0] if candidates else None


@pytest.mark.skipif(
    not _DATA_DIR.exists(),
    reason="Raw image data not available in test environment",
)
class TestVignetteIntegration:

    @pytest.fixture(scope="class")
    def nir_meta(self):
        """Parse NIR metadata from the first real capture."""
        from mver.metadata.parser import _parse_single_band
        path = _get_sample_path("MS_NIR")
        if path is None:
            pytest.skip("NIR sample image not found")
        return _parse_single_band(path)

    @pytest.fixture(scope="class")
    def nir_image(self):
        """Load raw NIR image as uint16 numpy array."""
        pytest.importorskip("PIL", reason="Pillow not installed — skipping image-load tests")
        from PIL import Image as PilImage
        path = _get_sample_path("MS_NIR")
        if path is None:
            pytest.skip("NIR sample image not found")
        img = np.array(PilImage.open(path))
        return img

    def test_vmap_shape_from_real_meta(self, nir_meta):
        vmap = build_vignette_map_from_meta(nir_meta, _H, _W)
        assert vmap.shape == (_H, _W)

    def test_corrected_image_dtype(self, nir_meta, nir_image):
        vmap = build_vignette_map_from_meta(nir_meta, _H, _W)
        corrected = apply_vignette_correction(nir_image, vmap)
        assert corrected.dtype == np.float32

    def test_corrected_brighter_than_raw_at_corners(self, nir_meta, nir_image):
        """Corrected image should be brighter than raw at corners (gain > 1)."""
        vmap = build_vignette_map_from_meta(nir_meta, _H, _W)
        corrected = apply_vignette_correction(nir_image, vmap)
        # Sample corner region (top-left 50×50)
        raw_corner_mean      = float(nir_image[:50, :50].mean())
        corrected_corner_mean = float(corrected[:50, :50].mean())
        assert corrected_corner_mean >= raw_corner_mean, (
            f"Corner correction did not increase DN: "
            f"raw={raw_corner_mean:.1f}, corrected={corrected_corner_mean:.1f}"
        )

    def test_corrected_unchanged_at_centre(self, nir_meta, nir_image):
        """At the optical centre, the correction factor is ~1.0 so values barely change."""
        vmap = build_vignette_map_from_meta(nir_meta, _H, _W)
        corrected = apply_vignette_correction(nir_image, vmap)
        row_c, col_c = int(_CY), int(_CX)
        centre_vmap_val = float(vmap[row_c, col_c])
        # Gain at centre should be very close to 1.0
        assert centre_vmap_val == pytest.approx(1.0, abs=1e-3)
        # Corrected value at centre ~= raw value
        np.testing.assert_allclose(
            float(corrected[row_c, col_c]),
            float(nir_image[row_c, col_c]),
            rtol=1e-3,
        )

    @pytest.mark.parametrize("band_suffix,band_key", [
        ("MS_G",   "Green"),
        ("MS_R",   "Red"),
        ("MS_RE",  "RedEdge"),
        ("MS_NIR", "NIR"),
    ])
    def test_all_bands_correctable(self, band_suffix, band_key):
        """All four bands should produce a valid vignette map from their metadata."""
        from mver.metadata.parser import _parse_single_band
        path = _get_sample_path(band_suffix)
        if path is None:
            pytest.skip(f"{band_key} sample image not found")
        meta = _parse_single_band(path)
        vmap = build_vignette_map_from_meta(meta, _H, _W)
        assert vmap.shape == (_H, _W)
        assert (vmap > 0).all(), f"Non-positive gain in {band_key} vignette map"


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for vignette correction."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_vignette.py")
