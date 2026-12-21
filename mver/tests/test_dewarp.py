"""
tests/test_dewarp.py
====================
Unit and integration tests for mver/02_calibration/dewarp.py.

Covers:
    - build_camera_matrix: matrix construction from DewarpData + optical centre
    - build_distortion_coeffs: coefficient extraction order and shape
    - build_dewarp_maps: shape of output remap arrays
    - apply_dewarp: output dtype/shape, identity (zero distortion)
    - apply_dewarp_from_maps: output dtype/shape, consistency with apply_dewarp
    - apply_dewarp_from_meta: metadata dict extraction, missing key errors
    - Integration: undistort a real M3M capture (skipped if data absent)

Run with:
    pytest mver/tests/test_dewarp.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mver  # noqa: F401
from mver.calibration.dewarp import (
    apply_dewarp,
    apply_dewarp_from_maps,
    apply_dewarp_from_meta,
    build_camera_matrix,
    build_dewarp_maps,
    build_distortion_coeffs,
)


# ---------------------------------------------------------------------------
# Test fixtures / constants
# ---------------------------------------------------------------------------

# Real DewarpData from a DJI M3M NIR band (capture 0001, 2025-05-06)
_NIR_DEWARP: dict = {
    "fx": 2198.570068359375,
    "fy": 2203.77001953125,
    "cx": 19.569946289062,
    "cy": -7.807006835938,
    "k1": 0.009165960364,
    "k2": -0.048407301307,
    "p1": -0.001098269946,
    "p2": -0.000449891988,
    "k3": 0.0,
}

# Real DewarpData from the Green band
_GREEN_DEWARP: dict = {
    "fx": 2182.6201171875,
    "fy": 2187.7900390625,
    "cx": -0.910034179688,
    "cy": 4.963012695312,
    "k1": 0.007368329912,
    "k2": -0.046764899045,
    "p1": -0.000829770986,
    "p2": -0.000313594996,
    "k3": 0.0,
}

_CX, _CY = 1296.0, 972.0   # M3M CalibratedOpticalCenterX/Y
_H, _W   = 1944, 2592       # M3M image dimensions


# ---------------------------------------------------------------------------
# build_camera_matrix
# ---------------------------------------------------------------------------

class TestBuildCameraMatrix:

    def test_output_shape_and_dtype(self):
        K = build_camera_matrix(_NIR_DEWARP, _CX, _CY)
        assert K.shape == (3, 3)
        assert K.dtype == np.float64

    def test_focal_lengths_placed_correctly(self):
        K = build_camera_matrix(_NIR_DEWARP, _CX, _CY)
        assert K[0, 0] == pytest.approx(_NIR_DEWARP["fx"])
        assert K[1, 1] == pytest.approx(_NIR_DEWARP["fy"])
        assert K[2, 2] == pytest.approx(1.0)

    def test_principal_point_is_center_plus_offset(self):
        K = build_camera_matrix(_NIR_DEWARP, _CX, _CY)
        expected_cx = _CX + _NIR_DEWARP["cx"]
        expected_cy = _CY + _NIR_DEWARP["cy"]
        assert K[0, 2] == pytest.approx(expected_cx)
        assert K[1, 2] == pytest.approx(expected_cy)

    def test_off_diagonal_elements_are_zero(self):
        K = build_camera_matrix(_NIR_DEWARP, _CX, _CY)
        assert K[0, 1] == pytest.approx(0.0)
        assert K[1, 0] == pytest.approx(0.0)
        assert K[2, 0] == pytest.approx(0.0)
        assert K[2, 1] == pytest.approx(0.0)

    def test_zero_offsets_gives_center_as_principal_point(self):
        """When cx=cy=0, principal point equals CalibratedOpticalCenter."""
        params = {**_NIR_DEWARP, "cx": 0.0, "cy": 0.0}
        K = build_camera_matrix(params, _CX, _CY)
        assert K[0, 2] == pytest.approx(_CX)
        assert K[1, 2] == pytest.approx(_CY)

    def test_different_bands_give_different_matrices(self):
        K_nir   = build_camera_matrix(_NIR_DEWARP,   _CX, _CY)
        K_green = build_camera_matrix(_GREEN_DEWARP, _CX, _CY)
        assert not np.allclose(K_nir, K_green), (
            "Each band must have its own camera matrix"
        )


# ---------------------------------------------------------------------------
# build_distortion_coeffs
# ---------------------------------------------------------------------------

class TestBuildDistortionCoeffs:

    def test_output_shape(self):
        D = build_distortion_coeffs(_NIR_DEWARP)
        assert D.shape == (1, 5)

    def test_output_dtype(self):
        D = build_distortion_coeffs(_NIR_DEWARP)
        assert D.dtype == np.float64

    def test_coefficient_order_opencv(self):
        """OpenCV order: k1, k2, p1, p2, k3."""
        D = build_distortion_coeffs(_NIR_DEWARP)
        assert D[0, 0] == pytest.approx(_NIR_DEWARP["k1"])
        assert D[0, 1] == pytest.approx(_NIR_DEWARP["k2"])
        assert D[0, 2] == pytest.approx(_NIR_DEWARP["p1"])
        assert D[0, 3] == pytest.approx(_NIR_DEWARP["p2"])
        assert D[0, 4] == pytest.approx(_NIR_DEWARP["k3"])

    def test_missing_k3_defaults_to_zero(self):
        """k3 is optional; should default to 0 when absent."""
        params = {k: v for k, v in _NIR_DEWARP.items() if k != "k3"}
        D = build_distortion_coeffs(params)
        assert D[0, 4] == pytest.approx(0.0)

    def test_all_zero_distortion(self):
        params = {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "k3": 0.0}
        D = build_distortion_coeffs(params)
        np.testing.assert_array_equal(D, np.zeros((1, 5)))


# ---------------------------------------------------------------------------
# build_dewarp_maps
# ---------------------------------------------------------------------------

class TestBuildDewarpMaps:

    def test_output_shapes(self):
        map1, map2 = build_dewarp_maps(_NIR_DEWARP, _CX, _CY, _H, _W)
        assert map1.shape == (_H, _W)
        assert map2.shape == (_H, _W)

    def test_output_dtype_float32(self):
        map1, map2 = build_dewarp_maps(_NIR_DEWARP, _CX, _CY, _H, _W)
        assert map1.dtype == np.float32
        assert map2.dtype == np.float32

    def test_small_image(self):
        """Maps should work for arbitrary image sizes."""
        map1, map2 = build_dewarp_maps(_NIR_DEWARP, 50.0, 50.0, 100, 100)
        assert map1.shape == (100, 100)


# ---------------------------------------------------------------------------
# apply_dewarp
# ---------------------------------------------------------------------------

class TestApplyDewarp:

    def _K_D_zero(self, h, w):
        """Camera matrix with zero distortion coefficients."""
        K = np.array([[500.0, 0, w/2], [0, 500.0, h/2], [0, 0, 1.0]])
        D = np.zeros((1, 5))
        return K, D

    def test_output_dtype_is_float32(self):
        img = np.full((50, 50), 5000, dtype=np.uint16)
        K, D = self._K_D_zero(50, 50)
        result = apply_dewarp(img, K, D)
        assert result.dtype == np.float32

    def test_output_shape_preserved(self):
        img = np.zeros((_H, _W), dtype=np.uint16)
        K   = build_camera_matrix(_NIR_DEWARP, _CX, _CY)
        D   = build_distortion_coeffs(_NIR_DEWARP)
        result = apply_dewarp(img, K, D)
        assert result.shape == (_H, _W)

    def test_zero_distortion_preserves_values(self):
        """With all-zero distortion, output should equal input (float32 cast)."""
        img = np.arange(100, dtype=np.uint16).reshape(10, 10)
        K, D = self._K_D_zero(10, 10)
        result = apply_dewarp(img, K, D)
        np.testing.assert_allclose(result, img.astype(np.float32), atol=1.0)

    def test_float_input_accepted(self):
        img = np.full((50, 50), 1234.5, dtype=np.float32)
        K, D = self._K_D_zero(50, 50)
        result = apply_dewarp(img, K, D)
        assert result.dtype == np.float32

    def test_uint16_input_accepted(self):
        img = np.full((50, 50), 3000, dtype=np.uint16)
        K, D = self._K_D_zero(50, 50)
        result = apply_dewarp(img, K, D)
        assert result.shape == (50, 50)


# ---------------------------------------------------------------------------
# apply_dewarp_from_maps
# ---------------------------------------------------------------------------

class TestApplyDewarpFromMaps:

    def test_output_dtype_is_float32(self):
        map1, map2 = build_dewarp_maps(_NIR_DEWARP, _CX, _CY, _H, _W)
        img = np.zeros((_H, _W), dtype=np.uint16)
        result = apply_dewarp_from_maps(img, map1, map2)
        assert result.dtype == np.float32

    def test_output_shape_preserved(self):
        map1, map2 = build_dewarp_maps(_NIR_DEWARP, _CX, _CY, _H, _W)
        img = np.zeros((_H, _W), dtype=np.uint16)
        result = apply_dewarp_from_maps(img, map1, map2)
        assert result.shape == (_H, _W)

    def test_consistent_with_apply_dewarp(self):
        """
        Both undistortion paths must produce nearly identical results
        for interior pixels (boundary pixels differ by up to ~1 DN due to
        interpolation order differences between undistort and remap).
        """
        h, w = 200, 200
        rng = np.random.default_rng(0)
        img = rng.integers(3200, 50000, size=(h, w), dtype=np.uint16)

        params = {**_NIR_DEWARP, "cx": 0.0, "cy": 0.0}
        cx_s, cy_s = w / 2, h / 2

        K    = build_camera_matrix(params, cx_s, cy_s)
        D    = build_distortion_coeffs(params)
        map1, map2 = build_dewarp_maps(params, cx_s, cy_s, h, w)

        r_direct = apply_dewarp(img, K, D)
        r_maps   = apply_dewarp_from_maps(img, map1, map2)

        # Exclude a 5-pixel border where boundary handling can differ
        interior = np.s_[5:-5, 5:-5]
        np.testing.assert_allclose(
            r_direct[interior], r_maps[interior], atol=1.0,
            err_msg="apply_dewarp and apply_dewarp_from_maps produce inconsistent results",
        )


# ---------------------------------------------------------------------------
# apply_dewarp_from_meta
# ---------------------------------------------------------------------------

class TestApplyDewarpFromMeta:

    def _make_meta(self, dewarp=None, cx=_CX, cy=_CY):
        return {
            "DewarpData":               dewarp if dewarp is not None else _NIR_DEWARP,
            "CalibratedOpticalCenterX": cx,
            "CalibratedOpticalCenterY": cy,
        }

    def test_output_dtype_is_float32(self):
        img  = np.zeros((_H, _W), dtype=np.uint16)
        meta = self._make_meta()
        result = apply_dewarp_from_meta(img, meta)
        assert result.dtype == np.float32

    def test_output_shape_preserved(self):
        img  = np.zeros((_H, _W), dtype=np.uint16)
        meta = self._make_meta()
        result = apply_dewarp_from_meta(img, meta)
        assert result.shape == (_H, _W)

    def test_missing_dewarp_data_raises(self):
        img  = np.zeros((10, 10), dtype=np.uint16)
        meta = {"CalibratedOpticalCenterX": _CX, "CalibratedOpticalCenterY": _CY}
        with pytest.raises(ValueError, match="DewarpData"):
            apply_dewarp_from_meta(img, meta)

    def test_missing_optical_center_raises(self):
        img  = np.zeros((10, 10), dtype=np.uint16)
        meta = {"DewarpData": _NIR_DEWARP}
        with pytest.raises(ValueError, match="CalibratedOpticalCenterX/Y"):
            apply_dewarp_from_meta(img, meta)

    def test_result_equals_direct_call(self):
        """Convenience wrapper must match explicit function calls."""
        h, w = 100, 100
        img  = np.full((h, w), 10000, dtype=np.uint16)
        meta = self._make_meta(cx=w / 2.0, cy=h / 2.0)

        K    = build_camera_matrix(meta["DewarpData"],
                                   meta["CalibratedOpticalCenterX"],
                                   meta["CalibratedOpticalCenterY"])
        D    = build_distortion_coeffs(meta["DewarpData"])
        r_direct = apply_dewarp(img, K, D)
        r_meta   = apply_dewarp_from_meta(img, meta)
        np.testing.assert_array_equal(r_direct, r_meta)


# ---------------------------------------------------------------------------
# Integration test against real images (skipped if data not available)
# ---------------------------------------------------------------------------

_DATA_DIR = (
    Path(__file__).parent.parent.parent
    / "data" / "raw_images" / "2025-05-06"
)
_SAMPLE_IDX = "0001"


def _get_sample_path(band_suffix: str) -> Path | None:
    candidates = list(_DATA_DIR.glob(f"DJI_*_{_SAMPLE_IDX}_{band_suffix}.TIF"))
    return candidates[0] if candidates else None


@pytest.mark.skipif(
    not _DATA_DIR.exists(),
    reason="Raw image data not available in test environment",
)
class TestDewarpIntegration:

    @pytest.fixture(scope="class")
    def nir_meta(self):
        from mver.metadata.parser import _parse_single_band
        path = _get_sample_path("MS_NIR")
        if path is None:
            pytest.skip("NIR sample image not found")
        return _parse_single_band(path)

    @pytest.fixture(scope="class")
    def nir_image(self):
        pytest.importorskip("PIL", reason="Pillow not installed — skipping image-load tests")
        from PIL import Image as PilImage
        path = _get_sample_path("MS_NIR")
        if path is None:
            pytest.skip("NIR sample image not found")
        return np.array(PilImage.open(path))

    def test_camera_matrix_from_real_meta(self, nir_meta):
        K = build_camera_matrix(
            nir_meta["DewarpData"],
            nir_meta["CalibratedOpticalCenterX"],
            nir_meta["CalibratedOpticalCenterY"],
        )
        assert K.shape == (3, 3)
        # Principal point must be close to image centre
        pp_x = K[0, 2]
        pp_y = K[1, 2]
        assert abs(pp_x - _CX) < 100, f"Principal point X={pp_x:.1f} too far from centre"
        assert abs(pp_y - _CY) < 100, f"Principal point Y={pp_y:.1f} too far from centre"

    def test_dewarp_maps_shape_from_real_meta(self, nir_meta):
        map1, map2 = build_dewarp_maps(
            nir_meta["DewarpData"],
            nir_meta["CalibratedOpticalCenterX"],
            nir_meta["CalibratedOpticalCenterY"],
            _H, _W,
        )
        assert map1.shape == (_H, _W)
        assert map2.shape == (_H, _W)

    def test_undistorted_image_dtype(self, nir_meta, nir_image):
        result = apply_dewarp_from_meta(nir_image, nir_meta)
        assert result.dtype == np.float32

    def test_undistorted_image_shape(self, nir_meta, nir_image):
        result = apply_dewarp_from_meta(nir_image, nir_meta)
        assert result.shape == (_H, _W)

    def test_centre_region_nearly_unchanged(self, nir_meta, nir_image):
        """
        At the image centre, distortion correction is near-zero.
        The mean DN of a 100x100 central patch should change by < 1%.
        """
        result = apply_dewarp_from_meta(nir_image, nir_meta)
        r_c, c_c = _H // 2, _W // 2
        raw_mean = float(nir_image[r_c - 50:r_c + 50, c_c - 50:c_c + 50].mean())
        cor_mean = float(result[r_c - 50:r_c + 50, c_c - 50:c_c + 50].mean())
        rel_diff = abs(cor_mean - raw_mean) / (raw_mean + 1e-6)
        assert rel_diff < 0.01, (
            f"Centre region mean changed by {rel_diff*100:.2f}% after dewarp "
            f"(raw={raw_mean:.1f}, corrected={cor_mean:.1f})"
        )

    @pytest.mark.parametrize("band_suffix", ["MS_G", "MS_R", "MS_RE", "MS_NIR"])
    def test_all_bands_undistortable(self, band_suffix):
        """All 4 bands should produce valid undistortion results."""
        pytest.importorskip("PIL")
        from mver.metadata.parser import _parse_single_band
        from PIL import Image as PilImage

        path = _get_sample_path(band_suffix)
        if path is None:
            pytest.skip(f"{band_suffix} sample image not found")

        meta = _parse_single_band(path)
        img  = np.array(PilImage.open(path))
        result = apply_dewarp_from_meta(img, meta)
        assert result.shape == (_H, _W)
        assert result.dtype == np.float32


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for dewarp correction."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_dewarp.py")
