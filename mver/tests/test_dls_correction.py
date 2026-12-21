"""
tests/test_dls_correction.py
============================
Unit and integration tests for mver/02_calibration/dls_correction.py.

Covers:
    - compute_dls_factor: output type, positivity, monotonic relationships,
      formula verification against manual calculation
    - apply_dls_correction: output shape/dtype, black level pixels → 0,
      linearity with DN, scaling with irradiance / exposure / gain
    - apply_dls_correction_from_meta: consistency with direct call, missing
      key errors
    - Integration: apply to a real M3M capture (skipped if data absent)

Run with:
    pytest mver/tests/test_dls_correction.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mver  # noqa: F401
from mver.calibration.dls_correction import (
    apply_dls_correction,
    apply_dls_correction_from_meta,
    compute_dls_factor,
)


# ---------------------------------------------------------------------------
# Test constants (real M3M values from capture 0001, 2025-05-06)
# ---------------------------------------------------------------------------

# Green band
_GREEN_META: dict = {
    "BitsPerSample": 16,
    "BlackLevel": 3200.0,
    "SensorGain": 1.0,
    "ExposureTime": 1715.0,       # microseconds
    "SensorGainAdjustment": 0.484773,
    "Irradiance": 20856.725,
}

# NIR band (different parameters)
_NIR_META: dict = {
    "BitsPerSample": 16,
    "BlackLevel": 3200.0,
    "SensorGain": 1.0,
    "ExposureTime": 1088.0,
    "SensorGainAdjustment": 0.912585,
    "Irradiance": 13655.435,
}

_H, _W = 64, 64   # Small synthetic image size for speed

_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw_images" / "2025-05-06"
_BAND_SUFFIX = {
    "Green":   "MS_G",
    "Red":     "MS_R",
    "RedEdge": "MS_RE",
    "NIR":     "MS_NIR",
}


# ---------------------------------------------------------------------------
# compute_dls_factor
# ---------------------------------------------------------------------------

class TestComputeDlsFactor:

    def test_returns_float(self):
        k = compute_dls_factor(16, 1.0, 1715.0, 0.485, 20856.725)
        assert isinstance(k, float)

    def test_positive(self):
        k = compute_dls_factor(16, 1.0, 1715.0, 0.485, 20856.725)
        assert k > 0

    def test_formula_manual(self):
        """Verify k = SensorGainAdj / (2^bits × SensorGain × ExpTime_s × Irradiance)."""
        bits = 16
        sg   = 1.0
        exp  = 1715.0    # μs
        sga  = 0.484773
        irr  = 20856.725

        expected = sga / (float(2**bits) * sg * (exp / 1e6) * irr)
        k = compute_dls_factor(bits, sg, exp, sga, irr)
        assert k == pytest.approx(expected, rel=1e-9)

    def test_higher_irradiance_gives_smaller_factor(self):
        """More light → smaller correction factor (already bright)."""
        k_low  = compute_dls_factor(16, 1.0, 1715.0, 0.485, 10000.0)
        k_high = compute_dls_factor(16, 1.0, 1715.0, 0.485, 30000.0)
        assert k_low > k_high

    def test_longer_exposure_gives_smaller_factor(self):
        """Longer exposure → smaller factor (image is already brighter)."""
        k_short = compute_dls_factor(16, 1.0,  500.0, 0.485, 20000.0)
        k_long  = compute_dls_factor(16, 1.0, 5000.0, 0.485, 20000.0)
        assert k_short > k_long

    def test_higher_gain_adj_gives_larger_factor(self):
        k_low  = compute_dls_factor(16, 1.0, 1715.0, 0.3, 20000.0)
        k_high = compute_dls_factor(16, 1.0, 1715.0, 0.9, 20000.0)
        assert k_high > k_low

    def test_higher_bit_depth_gives_smaller_factor(self):
        """Higher bit depth → larger scale → smaller k per DN."""
        k_12 = compute_dls_factor(12, 1.0, 1715.0, 0.485, 20000.0)
        k_16 = compute_dls_factor(16, 1.0, 1715.0, 0.485, 20000.0)
        assert k_12 > k_16

    def test_invalid_sensor_gain_raises(self):
        with pytest.raises(ValueError, match="sensor_gain"):
            compute_dls_factor(16, 0.0, 1715.0, 0.485, 20000.0)

    def test_invalid_exposure_raises(self):
        with pytest.raises(ValueError, match="exposure_time_us"):
            compute_dls_factor(16, 1.0, 0.0, 0.485, 20000.0)

    def test_invalid_irradiance_raises(self):
        with pytest.raises(ValueError, match="irradiance"):
            compute_dls_factor(16, 1.0, 1715.0, 0.485, 0.0)

    def test_nir_vs_green_different_factors(self):
        """NIR and Green have different DLS factors."""
        k_green = compute_dls_factor(
            _GREEN_META["BitsPerSample"],
            _GREEN_META["SensorGain"],
            _GREEN_META["ExposureTime"],
            _GREEN_META["SensorGainAdjustment"],
            _GREEN_META["Irradiance"],
        )
        k_nir = compute_dls_factor(
            _NIR_META["BitsPerSample"],
            _NIR_META["SensorGain"],
            _NIR_META["ExposureTime"],
            _NIR_META["SensorGainAdjustment"],
            _NIR_META["Irradiance"],
        )
        assert k_green != pytest.approx(k_nir, rel=0.01)


# ---------------------------------------------------------------------------
# apply_dls_correction
# ---------------------------------------------------------------------------

class TestApplyDlsCorrection:

    def _call(self, image: np.ndarray, meta: dict) -> np.ndarray:
        return apply_dls_correction(
            image=image,
            black_level=meta["BlackLevel"],
            bits_per_sample=meta["BitsPerSample"],
            sensor_gain=meta["SensorGain"],
            exposure_time_us=meta["ExposureTime"],
            sensor_gain_adj=meta["SensorGainAdjustment"],
            irradiance=meta["Irradiance"],
        )

    def test_output_shape(self):
        img = np.full((_H, _W), 20000, dtype=np.uint16)
        out = self._call(img, _GREEN_META)
        assert out.shape == (_H, _W)

    def test_output_dtype_float32(self):
        img = np.full((_H, _W), 20000, dtype=np.uint16)
        out = self._call(img, _GREEN_META)
        assert out.dtype == np.float32

    def test_black_level_pixels_give_zero(self):
        """Pixels at exactly BlackLevel → X_ref_relative = 0."""
        bl = int(_GREEN_META["BlackLevel"])
        img = np.full((_H, _W), bl, dtype=np.uint16)
        out = self._call(img, _GREEN_META)
        assert np.allclose(out, 0.0, atol=1e-9)

    def test_below_black_level_clipped_to_zero(self):
        """Pixels below BlackLevel are clipped to 0, never negative."""
        img = np.full((_H, _W), 100, dtype=np.uint16)  # well below BL=3200
        out = self._call(img, _GREEN_META)
        assert (out >= 0).all()

    def test_linearity_with_dn(self):
        """
        X_ref_relative should scale linearly with (DN - BlackLevel).
        Doubling (DN - BL) should double the output.
        """
        bl = int(_GREEN_META["BlackLevel"])
        dn_a = bl + 5000
        dn_b = bl + 10000   # double the signal above BL

        img_a = np.full((_H, _W), dn_a, dtype=np.uint16)
        img_b = np.full((_H, _W), dn_b, dtype=np.uint16)

        out_a = self._call(img_a, _GREEN_META)
        out_b = self._call(img_b, _GREEN_META)

        assert np.allclose(out_b, 2 * out_a, rtol=1e-5)

    def test_scaling_with_irradiance(self):
        """Doubling irradiance halves the relative reflectance."""
        meta_1x = dict(_GREEN_META, Irradiance=20000.0)
        meta_2x = dict(_GREEN_META, Irradiance=40000.0)

        img = np.full((_H, _W), 20000, dtype=np.uint16)
        out_1x = apply_dls_correction(
            img, meta_1x["BlackLevel"], meta_1x["BitsPerSample"],
            meta_1x["SensorGain"], meta_1x["ExposureTime"],
            meta_1x["SensorGainAdjustment"], meta_1x["Irradiance"],
        )
        out_2x = apply_dls_correction(
            img, meta_2x["BlackLevel"], meta_2x["BitsPerSample"],
            meta_2x["SensorGain"], meta_2x["ExposureTime"],
            meta_2x["SensorGainAdjustment"], meta_2x["Irradiance"],
        )
        assert np.allclose(out_1x, 2 * out_2x, rtol=1e-5)

    def test_scaling_with_exposure_time(self):
        """Doubling exposure time halves the relative reflectance."""
        meta_1x = dict(_GREEN_META, ExposureTime=1000.0)
        meta_2x = dict(_GREEN_META, ExposureTime=2000.0)

        img = np.full((_H, _W), 20000, dtype=np.uint16)
        out_1x = apply_dls_correction(
            img, meta_1x["BlackLevel"], meta_1x["BitsPerSample"],
            meta_1x["SensorGain"], meta_1x["ExposureTime"],
            meta_1x["SensorGainAdjustment"], meta_1x["Irradiance"],
        )
        out_2x = apply_dls_correction(
            img, meta_2x["BlackLevel"], meta_2x["BitsPerSample"],
            meta_2x["SensorGain"], meta_2x["ExposureTime"],
            meta_2x["SensorGainAdjustment"], meta_2x["Irradiance"],
        )
        assert np.allclose(out_1x, 2 * out_2x, rtol=1e-5)

    def test_consistent_with_compute_dls_factor(self):
        """apply_dls_correction result must equal (DN - BL) * k."""
        m = _GREEN_META
        dn = 20000
        img = np.full((_H, _W), dn, dtype=np.uint16)
        out = self._call(img, m)

        k = compute_dls_factor(
            m["BitsPerSample"], m["SensorGain"], m["ExposureTime"],
            m["SensorGainAdjustment"], m["Irradiance"],
        )
        expected = (float(dn) - m["BlackLevel"]) * k
        assert np.allclose(out, expected, rtol=1e-5)

    def test_float32_input_same_result(self):
        """Accepts float32 input (e.g., vignette-corrected image)."""
        img_u16 = np.full((_H, _W), 20000, dtype=np.uint16)
        img_f32 = img_u16.astype(np.float32)

        out_u16 = self._call(img_u16, _GREEN_META)
        out_f32 = self._call(img_f32, _GREEN_META)
        assert np.allclose(out_u16, out_f32, rtol=1e-5)

    def test_different_bands_give_different_results(self):
        """Green and NIR bands differ in exposure/gain/irradiance → different X_rel."""
        img = np.full((_H, _W), 20000, dtype=np.uint16)
        out_g = self._call(img, _GREEN_META)
        out_n = self._call(img, _NIR_META)
        assert not np.allclose(out_g, out_n, rtol=0.01)


# ---------------------------------------------------------------------------
# apply_dls_correction_from_meta
# ---------------------------------------------------------------------------

class TestApplyDlsCorrectionFromMeta:

    def test_consistent_with_direct_call(self):
        """from_meta wrapper must produce identical output to direct call."""
        img = np.random.randint(3200, 40000, (_H, _W), dtype=np.uint16)
        m = _GREEN_META

        out_direct = apply_dls_correction(
            img, m["BlackLevel"], m["BitsPerSample"], m["SensorGain"],
            m["ExposureTime"], m["SensorGainAdjustment"], m["Irradiance"],
        )
        out_meta = apply_dls_correction_from_meta(img, m)
        assert np.allclose(out_direct, out_meta, rtol=1e-6)

    def test_output_shape_and_dtype(self):
        img = np.full((_H, _W), 20000, dtype=np.uint16)
        out = apply_dls_correction_from_meta(img, _GREEN_META)
        assert out.shape == (_H, _W)
        assert out.dtype == np.float32

    def test_missing_key_raises_value_error(self):
        for key in ["BitsPerSample", "BlackLevel", "SensorGain",
                    "ExposureTime", "SensorGainAdjustment", "Irradiance"]:
            bad_meta = dict(_GREEN_META)
            bad_meta[key] = None
            img = np.full((_H, _W), 20000, dtype=np.uint16)
            with pytest.raises(ValueError, match="Missing required metadata"):
                apply_dls_correction_from_meta(img, bad_meta)

    def test_nir_metadata(self):
        img = np.full((_H, _W), 25000, dtype=np.uint16)
        out = apply_dls_correction_from_meta(img, _NIR_META)
        assert out.shape == (_H, _W)
        assert out.dtype == np.float32
        assert (out >= 0).all()

    def test_output_is_positive_for_above_black_level(self):
        img = np.full((_H, _W), 20000, dtype=np.uint16)
        out = apply_dls_correction_from_meta(img, _GREEN_META)
        assert (out > 0).all()


# ---------------------------------------------------------------------------
# Integration tests (real M3M data)
# ---------------------------------------------------------------------------

class TestDlsIntegration:
    """
    End-to-end tests using real DJI M3M TIF files.
    Skipped automatically if data directory is absent.
    """

    def _load_and_apply(self, band: str, capture: str = "0001"):
        suffix = _BAND_SUFFIX[band]
        files = list(_DATA_DIR.glob(f"DJI_*_{capture}_{suffix}.TIF"))
        if not files:
            pytest.skip(f"TIF not found: {band} capture {capture}")

        pil = pytest.importorskip("PIL.Image")

        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from mver.metadata.parser import _parse_single_band

        img  = np.array(pil.open(files[0]))
        meta = _parse_single_band(files[0])
        out  = apply_dls_correction_from_meta(img, meta)
        return img, meta, out

    def test_green_output_shape(self):
        img, meta, out = self._load_and_apply("Green")
        assert out.shape == img.shape

    def test_nir_output_shape(self):
        img, meta, out = self._load_and_apply("NIR")
        assert out.shape == img.shape

    def test_output_non_negative(self):
        _, _, out = self._load_and_apply("Green")
        assert (out >= 0).all()

    def test_output_dtype(self):
        _, _, out = self._load_and_apply("Red")
        assert out.dtype == np.float32

    def test_all_four_bands(self):
        """All 4 bands from one capture should produce valid outputs."""
        for band in ("Green", "Red", "RedEdge", "NIR"):
            img, meta, out = self._load_and_apply(band)
            assert out.shape == img.shape
            assert (out >= 0).all()

    def test_bands_have_different_factors(self):
        """DLS factors differ across bands due to independent parameters."""
        factors = {}
        for band in ("Green", "NIR"):
            suffix = _BAND_SUFFIX[band]
            files = list(_DATA_DIR.glob(f"DJI_*_0001_{suffix}.TIF"))
            if not files:
                pytest.skip(f"TIF not found: {band}")
            from mver.metadata.parser import _parse_single_band
            meta = _parse_single_band(files[0])
            factors[band] = compute_dls_factor(
                int(meta["BitsPerSample"]),
                float(meta["SensorGain"]),
                float(meta["ExposureTime"]),
                float(meta["SensorGainAdjustment"]),
                float(meta["Irradiance"]),
            )
        assert factors["Green"] != pytest.approx(factors["NIR"], rel=0.01)

    def test_irradiance_varies_across_captures(self):
        """Irradiance differs between captures (DLS senses illumination changes)."""
        band, suffix = "Green", "MS_G"
        files_1 = list(_DATA_DIR.glob(f"DJI_*_0001_{suffix}.TIF"))
        files_2 = list(_DATA_DIR.glob(f"DJI_*_0050_{suffix}.TIF"))
        if not files_1 or not files_2:
            pytest.skip("TIFs not found for captures 0001 and 0050")

        from mver.metadata.parser import _parse_single_band
        irr_1 = _parse_single_band(files_1[0])["Irradiance"]
        irr_2 = _parse_single_band(files_2[0])["Irradiance"]
        # Irradiance should differ between captures (at least by >0.01%)
        assert abs(irr_1 - irr_2) / max(irr_1, irr_2) > 1e-4

    def test_dls_factor_proportional_to_irradiance_change(self):
        """
        DLS correction factor between two captures should reflect their
        irradiance ratio: captures with higher irradiance yield smaller k.

        This verifies that the DLS normalisation correctly encodes illumination
        variation — without requiring both captures to image identical terrain.
        """
        band, suffix = "Green", "MS_G"
        files_1 = list(_DATA_DIR.glob(f"DJI_*_0001_{suffix}.TIF"))
        files_2 = list(_DATA_DIR.glob(f"DJI_*_0050_{suffix}.TIF"))
        if not files_1 or not files_2:
            pytest.skip("TIFs not found for captures 0001 and 0050")

        from mver.metadata.parser import _parse_single_band

        meta_1 = _parse_single_band(files_1[0])
        meta_2 = _parse_single_band(files_2[0])

        k_1 = compute_dls_factor(
            int(meta_1["BitsPerSample"]),
            float(meta_1["SensorGain"]),
            float(meta_1["ExposureTime"]),
            float(meta_1["SensorGainAdjustment"]),
            float(meta_1["Irradiance"]),
        )
        k_2 = compute_dls_factor(
            int(meta_2["BitsPerSample"]),
            float(meta_2["SensorGain"]),
            float(meta_2["ExposureTime"]),
            float(meta_2["SensorGainAdjustment"]),
            float(meta_2["Irradiance"]),
        )

        # k = SGA / (scale × SG × Exp × Irr)
        # k_1/k_2 = (SGA_1 × SG_2 × Exp_2 × Irr_2) / (SGA_2 × SG_1 × Exp_1 × Irr_1)
        expected_ratio = (
            meta_1["SensorGainAdjustment"]
            * meta_2["SensorGain"]
            * meta_2["ExposureTime"]
            * meta_2["Irradiance"]
        ) / (
            meta_2["SensorGainAdjustment"]
            * meta_1["SensorGain"]
            * meta_1["ExposureTime"]
            * meta_1["Irradiance"]
        )
        actual_ratio = k_1 / k_2
        assert actual_ratio == pytest.approx(expected_ratio, rel=1e-6)


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for DLS correction."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_dls.py")
