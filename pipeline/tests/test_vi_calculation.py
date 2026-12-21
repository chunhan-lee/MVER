"""
tests/test_vi_calculation.py
==============================
Unit tests for Step 6: Vegetation Index calculation and aggregation.

Covers:
- VI registry (registration, lookup, listing)
- All 35 individual VI formulas (numerical correctness + edge cases)
- Safe-division (zero denominators → NaN)
- compute_vi / compute_all_vi API
- Aggregator: compute_vi_for_plot_pixels, aggregate_vi_stats
- Output builders: build_vi_output_b, build_vi_output_c, build_vi_output_d
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pipeline.vi_calculation.indices import (
    VI_REGISTRY,
    _safe_divide,
    compute_all_vi,
    compute_vi,
    get_vi_function,
    list_available_indices,
    register_vi,
)
from pipeline.vi_calculation.aggregator import (
    PlotVIResult,
    aggregate_vi_stats,
    build_vi_output_b,
    build_vi_output_c,
    build_vi_output_d,
    compute_vi_for_plot_pixels,
)


# ===================================================================
# Fixtures: synthetic reflectance data
# ===================================================================


@pytest.fixture()
def synthetic_bands():
    """Synthetic 10x10 reflectance bands (healthy vegetation like)."""
    rng = np.random.RandomState(42)
    shape = (10, 10)
    green = rng.uniform(0.05, 0.10, shape).astype(np.float32)
    red = rng.uniform(0.03, 0.08, shape).astype(np.float32)
    red_edge = rng.uniform(0.15, 0.30, shape).astype(np.float32)
    nir = rng.uniform(0.30, 0.50, shape).astype(np.float32)
    return green, red, red_edge, nir


@pytest.fixture()
def band_dict(synthetic_bands):
    """Same as synthetic_bands but as dict keyed by band name."""
    green, red, red_edge, nir = synthetic_bands
    return {"Green": green, "Red": red, "RedEdge": red_edge, "NIR": nir}


@pytest.fixture()
def vegetation_mask():
    """Boolean mask: alternating True/False columns."""
    mask = np.zeros((10, 10), dtype=bool)
    mask[:, ::2] = True  # 50 True pixels
    return mask


# ===================================================================
# Section 1: Registry tests
# ===================================================================


class TestVIRegistry:
    """Tests for VI_REGISTRY, register_vi, get_vi_function."""

    def test_registry_not_empty(self):
        assert len(VI_REGISTRY) >= 25, (
            f"Expected >= 25 VIs, got {len(VI_REGISTRY)}"
        )

    def test_list_available_sorted(self):
        names = list_available_indices()
        assert names == sorted(names)
        assert len(names) == len(VI_REGISTRY)

    def test_get_vi_function_valid(self):
        func = get_vi_function("NDVI")
        assert func is not None
        assert callable(func)

    def test_get_vi_function_invalid(self):
        assert get_vi_function("NOT_A_REAL_VI") is None

    def test_get_vi_case_insensitive(self):
        assert get_vi_function("ndvi") is not None
        assert get_vi_function("Ndvi") is not None
        assert get_vi_function("NDVI") is not None

    def test_register_custom_vi(self):
        """Register a custom VI and verify it's in the registry."""
        original_count = len(VI_REGISTRY)

        @register_vi("__TEST_CUSTOM_VI__")
        def _test_vi(green, red, red_edge, nir):
            return green + red

        assert "__TEST_CUSTOM_VI__" in VI_REGISTRY
        # Clean up
        del VI_REGISTRY["__TEST_CUSTOM_VI__"]

    def test_all_config_indices_registered(self):
        """The builtin set is exactly the manuscript's Table 2 (registry v3)."""
        from pipeline.vi_calculation.indices import BUILTIN_VI_NAMES
        expected = {
            "ARI1", "ARI2", "CIGREEN", "CIREDEDGE", "DVI", "EVI2", "GNDVI",
            "GRVI", "MCARI", "MSAVI", "MTCI", "MTVI", "MTVI2", "NDRE", "NDVI",
            "NIRV", "OSAVI", "PSRI", "RDVI", "RVI", "SAVI", "TNDVI", "TVI",
            "WDRVI", "WDVI",
        }
        assert set(BUILTIN_VI_NAMES) == expected

    def test_csv_and_config_match_registry(self):
        """indice_list.csv and config.yaml list the same 25 VIs as the registry."""
        import csv
        from pathlib import Path

        import yaml
        from pipeline.vi_calculation.indices import BUILTIN_VI_NAMES
        root = Path(__file__).resolve().parents[2]
        with (root / "pipeline/06_vi_calculation/indice_list.csv").open(encoding="utf-8") as f:
            csv_names = {r["Index"].upper() for r in csv.DictReader(f)}
        cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        cfg_names = {n.upper() for n in cfg["output"]["vegetation_indices"]}
        assert csv_names == set(BUILTIN_VI_NAMES)
        assert cfg_names == set(BUILTIN_VI_NAMES)


# ===================================================================
# Section 2: Safe division
# ===================================================================


class TestSafeDivide:
    """Tests for _safe_divide helper."""

    def test_normal_division(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([2.0, 4.0, 6.0])
        result = _safe_divide(a, b)
        np.testing.assert_allclose(result, [0.5, 0.5, 0.5])

    def test_zero_denominator(self):
        a = np.array([1.0, 2.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        result = _safe_divide(a, b)
        assert np.all(np.isnan(result))

    def test_mixed_valid_and_zero(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([2.0, 0.0, 6.0])
        result = _safe_divide(a, b)
        assert result[0] == pytest.approx(0.5)
        assert np.isnan(result[1])
        assert result[2] == pytest.approx(0.5)

    def test_output_is_float32(self):
        a = np.array([1.0, 2.0])
        b = np.array([3.0, 4.0])
        result = _safe_divide(a, b)
        assert result.dtype == np.float32


# ===================================================================
# Section 3: Individual VI formula correctness
# ===================================================================


class TestNDVI:
    def test_equal_bands(self):
        arr = np.array([0.3])
        result = compute_vi("NDVI", green=arr, red=arr, red_edge=arr, nir=arr)
        assert result[0] == pytest.approx(0.0, abs=1e-6)

    def test_high_vegetation(self):
        red = np.array([0.05])
        nir = np.array([0.45])
        g = re = np.array([0.1])
        result = compute_vi("NDVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(0.8, abs=1e-6)

    def test_zero_reflectance(self):
        z = np.array([0.0])
        result = compute_vi("NDVI", green=z, red=z, red_edge=z, nir=z)
        assert np.isnan(result[0])

    def test_ndvi_range(self, synthetic_bands):
        g, r, re, n = synthetic_bands
        result = compute_vi("NDVI", green=g, red=r, red_edge=re, nir=n)
        valid = result[np.isfinite(result)]
        assert np.all(valid >= -1.0) and np.all(valid <= 1.0)


class TestGNDVI:
    def test_formula(self):
        nir = np.array([0.4])
        green = np.array([0.1])
        expected = (0.4 - 0.1) / (0.4 + 0.1)
        result = compute_vi(
            "GNDVI", green=green, red=green, red_edge=green, nir=nir,
        )
        assert result[0] == pytest.approx(expected, abs=1e-6)


class TestNDRE:
    def test_formula(self):
        nir = np.array([0.4])
        re = np.array([0.2])
        expected = (0.4 - 0.2) / (0.4 + 0.2)
        result = compute_vi(
            "NDRE", green=re, red=re, red_edge=re, nir=nir,
        )
        assert result[0] == pytest.approx(expected, abs=1e-6)


class TestSAVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        L = 0.5
        expected = ((0.4 - 0.05) / (0.4 + 0.05 + L)) * (1 + L)
        g = re = np.array([0.1])
        result = compute_vi("SAVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestEVI2:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        expected = 2.5 * (0.4 - 0.05) / (0.4 + 2.4 * 0.05 + 1.0)
        g = re = np.array([0.1])
        result = compute_vi("EVI2", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestRVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        g = re = np.array([0.1])
        result = compute_vi("RVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(8.0, abs=1e-5)

    def test_zero_red(self):
        nir = np.array([0.4])
        red = np.array([0.0])
        g = re = np.array([0.1])
        result = compute_vi("RVI", green=g, red=red, red_edge=re, nir=nir)
        assert np.isnan(result[0])


class TestMSAVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        inner = (2 * 0.4 + 1) ** 2 - 8 * (0.4 - 0.05)
        expected = 0.5 * (2 * 0.4 + 1 - math.sqrt(inner))
        g = re = np.array([0.1])
        result = compute_vi("MSAVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestOSAVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        expected = 1.16 * (0.4 - 0.05) / (0.4 + 0.05 + 0.16)
        g = re = np.array([0.1])
        result = compute_vi("OSAVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestDVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        g = re = np.array([0.1])
        result = compute_vi("DVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(0.35, abs=1e-5)


class TestRDVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        expected = (0.4 - 0.05) / math.sqrt(0.4 + 0.05)
        g = re = np.array([0.1])
        result = compute_vi("RDVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestWDVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.1])
        expected = 0.4 - 0.5 * 0.1
        g = re = np.array([0.1])
        result = compute_vi("WDVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestGRVI:
    def test_formula(self):
        green = np.array([0.08])
        red = np.array([0.05])
        expected = (0.08 - 0.05) / (0.08 + 0.05)
        result = compute_vi(
            "GRVI", green=green, red=red,
            red_edge=np.array([0.2]), nir=np.array([0.4]),
        )
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestCIGreen:
    def test_formula(self):
        nir = np.array([0.4])
        green = np.array([0.1])
        expected = 0.4 / 0.1 - 1
        result = compute_vi(
            "CIGreen", green=green, red=green,
            red_edge=green, nir=nir,
        )
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestCIRedEdge:
    def test_formula(self):
        nir = np.array([0.4])
        re = np.array([0.2])
        expected = 0.4 / 0.2 - 1
        result = compute_vi(
            "CIRedEdge", green=re, red=re, red_edge=re, nir=nir,
        )
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestTNDVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        ndvi = (0.4 - 0.05) / (0.4 + 0.05)
        expected = math.sqrt(ndvi + 0.5)
        g = re = np.array([0.1])
        result = compute_vi("TNDVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestARI2:
    def test_formula(self):
        nir = np.array([0.4])
        green = np.array([0.08])
        re = np.array([0.2])
        expected = 0.4 * (1 / 0.08 - 1 / 0.2)
        result = compute_vi("ARI2", green=green, red=green, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-4)


class TestARI1:
    def test_formula(self):
        green = np.array([0.08])
        re = np.array([0.2])
        expected = 1 / 0.08 - 1 / 0.2
        result = compute_vi(
            "ARI1", green=green, red=np.array([0.05]),
            red_edge=re, nir=np.array([0.4]),
        )
        assert result[0] == pytest.approx(expected, abs=1e-4)


class TestNIRv:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        expected = 0.4 * (0.4 - 0.05) / (0.4 + 0.05)
        g = re = np.array([0.1])
        result = compute_vi("NIRv", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestMCARI:
    def test_formula(self):
        re = np.array([0.2])
        red = np.array([0.05])
        green = np.array([0.08])
        nir = np.array([0.4])
        expected = ((0.2 - 0.05) - 0.2 * (0.2 - 0.08)) * (0.2 / 0.05)
        result = compute_vi("MCARI", green=green, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-4)


class TestPSRI:
    def test_formula(self):
        red = np.array([0.05])
        green = np.array([0.08])
        re = np.array([0.2])
        expected = (0.05 - 0.08) / 0.2
        result = compute_vi(
            "PSRI", green=green, red=red,
            red_edge=re, nir=np.array([0.4]),
        )
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestWDRVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        expected = (0.1 * 0.4 - 0.05) / (0.1 * 0.4 + 0.05)
        g = re = np.array([0.1])
        result = compute_vi("WDRVI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestMTCI:
    def test_formula(self):
        re = np.array([0.2])
        red = np.array([0.05])
        nir = np.array([0.4])
        expected = (0.4 - 0.2) / (0.2 - 0.05)  # (NIR - RE) / (RE - R)
        g = np.array([0.08])
        result = compute_vi("MTCI", green=g, red=red, red_edge=re, nir=nir)
        assert result[0] == pytest.approx(expected, abs=1e-5)


class TestTVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        green = np.array([0.08])
        expected = 0.5 * (120 * (0.4 - 0.08) - 200 * (0.05 - 0.08))
        result = compute_vi(
            "TVI", green=green, red=red,
            red_edge=np.array([0.2]), nir=nir,
        )
        assert result[0] == pytest.approx(expected, abs=1e-3)


class TestMTVI:
    def test_formula(self):
        nir = np.array([0.4])
        red = np.array([0.05])
        green = np.array([0.08])
        expected = 1.2 * (1.2 * (0.4 - 0.08) - 2.5 * (0.05 - 0.08))
        result = compute_vi(
            "MTVI", green=green, red=red,
            red_edge=np.array([0.2]), nir=nir,
        )
        assert result[0] == pytest.approx(expected, abs=1e-4)


class TestMTVI2:
    def test_formula(self):
        nir_val = 0.4
        red_val = 0.05
        green_val = 0.08
        num = 1.5 * (1.2 * (nir_val - green_val) - 2.5 * (red_val - green_val))
        inner = (
            (2 * nir_val + 1) ** 2
            - (6 * nir_val - 5 * math.sqrt(red_val))
            - 0.5
        )
        expected = num / math.sqrt(max(inner, 0))
        result = compute_vi(
            "MTVI2",
            green=np.array([green_val]),
            red=np.array([red_val]),
            red_edge=np.array([0.2]),
            nir=np.array([nir_val]),
        )
        assert result[0] == pytest.approx(expected, abs=1e-4)


# ===================================================================
# Section 4: compute_vi / compute_all_vi API
# ===================================================================


class TestComputeVI:
    """Tests for compute_vi and compute_all_vi."""

    def test_unknown_vi_raises(self):
        z = np.array([0.1])
        with pytest.raises(KeyError, match="Unknown VI"):
            compute_vi("NONEXISTENT_VI", green=z, red=z, red_edge=z, nir=z)

    def test_compute_all_vi_basic(self, synthetic_bands):
        g, r, re, n = synthetic_bands
        results = compute_all_vi(
            ["NDVI", "GNDVI", "EVI2"],
            green=g, red=r, red_edge=re, nir=n,
        )
        assert set(results.keys()) == {"NDVI", "GNDVI", "EVI2"}
        for v in results.values():
            assert v.shape == g.shape

    def test_compute_all_vi_skips_unknown(self, synthetic_bands):
        g, r, re, n = synthetic_bands
        results = compute_all_vi(
            ["NDVI", "BAD_NAME"],
            green=g, red=r, red_edge=re, nir=n,
        )
        assert "NDVI" in results
        assert "BAD_NAME" not in results

    def test_compute_all_vi_empty_list(self, synthetic_bands):
        g, r, re, n = synthetic_bands
        results = compute_all_vi([], green=g, red=r, red_edge=re, nir=n)
        assert len(results) == 0


# ===================================================================
# Section 5: NaN / edge case handling
# ===================================================================


class TestEdgeCases:
    """Edge case tests: NaN input, zero arrays, large arrays."""

    def test_nan_input_propagates(self):
        arr = np.array([np.nan, 0.3, 0.5])
        z = np.array([0.1, 0.2, 0.3])
        result = compute_vi("NDVI", green=z, red=z, red_edge=z, nir=arr)
        assert np.isnan(result[0])
        assert np.isfinite(result[1])

    def test_all_zeros(self):
        z = np.zeros(5, dtype=np.float32)
        result = compute_vi("NDVI", green=z, red=z, red_edge=z, nir=z)
        assert np.all(np.isnan(result))

    def test_negative_reflectance(self):
        """Negative reflectance (noise) should not crash."""
        g = np.array([-0.01, 0.05])
        r = np.array([0.03, -0.02])
        re = np.array([0.15, 0.20])
        n = np.array([0.40, 0.35])
        result = compute_vi("NDVI", green=g, red=r, red_edge=re, nir=n)
        assert result.shape == (2,)

    def test_large_array_performance(self):
        """Verify computation on a large array doesn't crash."""
        shape = (1000, 1000)
        rng = np.random.RandomState(0)
        g = rng.uniform(0.05, 0.10, shape).astype(np.float32)
        r = rng.uniform(0.03, 0.08, shape).astype(np.float32)
        re = rng.uniform(0.15, 0.30, shape).astype(np.float32)
        n = rng.uniform(0.30, 0.50, shape).astype(np.float32)
        result = compute_vi("NDVI", green=g, red=r, red_edge=re, nir=n)
        assert result.shape == shape
        assert np.all(np.isfinite(result))


# ===================================================================
# Section 6: Aggregator — compute_vi_for_plot_pixels
# ===================================================================


class TestComputeVIForPlotPixels:
    """Tests for compute_vi_for_plot_pixels."""

    def test_basic(self, band_dict):
        vi_results = compute_vi_for_plot_pixels(
            band_pixels=band_dict,
            vi_names=["NDVI", "GNDVI"],
        )
        assert "NDVI" in vi_results
        assert "GNDVI" in vi_results
        assert vi_results["NDVI"].shape == (10, 10)

    def test_with_vegetation_mask(self, band_dict, vegetation_mask):
        vi_results = compute_vi_for_plot_pixels(
            band_pixels=band_dict,
            vi_names=["NDVI"],
            vegetation_mask=vegetation_mask,
        )
        # Non-vegetation pixels should be NaN
        non_veg = ~vegetation_mask
        assert np.all(np.isnan(vi_results["NDVI"][non_veg]))

    def test_missing_band_warning(self):
        """Missing bands → VI values should be NaN (graceful degradation)."""
        incomplete = {"Green": np.ones((5, 5)), "Red": np.ones((5, 5))}
        vi_results = compute_vi_for_plot_pixels(
            band_pixels=incomplete,
            vi_names=["NDVI"],
        )
        # With missing NIR/RedEdge, NDVI should be NaN or empty
        if "NDVI" in vi_results:
            assert np.all(np.isnan(vi_results["NDVI"]))


# ===================================================================
# Section 7: Aggregator — aggregate_vi_stats
# ===================================================================


class TestAggregateVIStats:
    """Tests for aggregate_vi_stats."""

    def test_basic(self, band_dict, vegetation_mask):
        vi_arrays = compute_vi_for_plot_pixels(
            band_pixels=band_dict,
            vi_names=["NDVI", "GNDVI"],
            vegetation_mask=vegetation_mask,
        )
        result = aggregate_vi_stats(
            vi_arrays=vi_arrays,
            band_pixels=band_dict,
            vegetation_mask=vegetation_mask,
            plot_id="P001",
            capture_uuid="CAP001",
            view_zenith_deg=2.5,
        )
        assert isinstance(result, PlotVIResult)
        assert result.plot_id == "P001"
        assert result.capture_uuid == "CAP001"
        assert result.view_zenith_deg == 2.5
        assert "NDVI" in result.vi_means
        assert "GNDVI" in result.vi_means
        assert "Green" in result.band_means
        assert result.n_vegetation_pixels == 50  # 50% of 10x10

    def test_all_nan_vi(self):
        """All NaN VI should produce NaN stats."""
        vi_arrays = {"NDVI": np.full((5, 5), np.nan)}
        bands = {
            "Green": np.ones((5, 5)),
            "Red": np.ones((5, 5)),
            "RedEdge": np.ones((5, 5)),
            "NIR": np.ones((5, 5)),
        }
        result = aggregate_vi_stats(
            vi_arrays=vi_arrays,
            band_pixels=bands,
            plot_id="P_NAN",
            capture_uuid="C_NAN",
        )
        assert np.isnan(result.vi_means["NDVI"])
        assert np.isnan(result.vi_medians["NDVI"])
        assert np.isnan(result.vi_stds["NDVI"])

    def test_vegetation_coverage(self, band_dict, vegetation_mask):
        vi_arrays = compute_vi_for_plot_pixels(
            band_pixels=band_dict,
            vi_names=["NDVI"],
            vegetation_mask=vegetation_mask,
        )
        result = aggregate_vi_stats(
            vi_arrays=vi_arrays,
            band_pixels=band_dict,
            vegetation_mask=vegetation_mask,
        )
        assert result.vegetation_coverage == pytest.approx(0.5, abs=0.01)


# ===================================================================
# Section 8: Output B / C / D builders
# ===================================================================


def _make_vi_results(n_plots: int = 3, n_captures: int = 5) -> list[PlotVIResult]:
    """Create synthetic PlotVIResult list for output builder tests."""
    results = []
    for p in range(n_plots):
        for c in range(n_captures):
            angle = 1.0 + c * 1.5  # 1.0, 2.5, 4.0, 5.5, 7.0
            results.append(
                PlotVIResult(
                    plot_id=f"P{p + 1:03d}",
                    capture_uuid=f"CAP{c + 1:03d}",
                    view_zenith_deg=angle,
                    vi_means={"NDVI": 0.6 + p * 0.05, "GNDVI": 0.5 + p * 0.03},
                    vi_medians={"NDVI": 0.61, "GNDVI": 0.51},
                    vi_stds={"NDVI": 0.05, "GNDVI": 0.04},
                    band_means={"Green": 0.08, "Red": 0.05, "RedEdge": 0.2, "NIR": 0.4},
                    band_medians={"Green": 0.08, "Red": 0.05, "RedEdge": 0.2, "NIR": 0.4},
                    band_stds={"Green": 0.01, "Red": 0.01, "RedEdge": 0.02, "NIR": 0.03},
                    n_vegetation_pixels=200,
                    vegetation_coverage=0.65,
                ),
            )
    return results


class TestBuildVIOutputB:
    """Tests for build_vi_output_b (representative capture)."""

    def test_basic(self):
        results = _make_vi_results(3, 5)
        assignment = pd.DataFrame({
            "plot_id": ["P001", "P002", "P003"],
            "representative_capture_uuid": ["CAP001", "CAP002", "CAP003"],
        })
        df = build_vi_output_b(results, assignment)
        assert len(df) == 3
        assert "NDVI_mean" in df.columns
        assert "GNDVI_mean" in df.columns
        assert "Green_mean" in df.columns

    def test_empty_results(self):
        df = build_vi_output_b([], pd.DataFrame({
            "plot_id": [], "representative_capture_uuid": [],
        }))
        assert len(df) == 0


class TestBuildVIOutputC:
    """Tests for build_vi_output_c (all captures)."""

    def test_basic(self):
        results = _make_vi_results(3, 5)
        df = build_vi_output_c(results)
        assert len(df) == 15  # 3 plots × 5 captures
        assert "NDVI_mean" in df.columns
        assert "view_zenith_deg" in df.columns

    def test_sorted_by_plot_and_angle(self):
        results = _make_vi_results(2, 3)
        df = build_vi_output_c(results)
        # Should be sorted by plot_id, then obs_angle
        assert list(df["plot_id"].iloc[:3]) == ["P001"] * 3

    def test_empty(self):
        df = build_vi_output_c([])
        assert len(df) == 0


class TestBuildVIOutputD:
    """Tests for build_vi_output_d (cos-weighted average)."""

    def test_basic(self):
        results = _make_vi_results(3, 5)
        df = build_vi_output_d(results)
        assert len(df) == 3
        assert "NDVI_weighted_mean" in df.columns
        assert "GNDVI_weighted_mean" in df.columns
        assert "Green_weighted_mean" in df.columns
        assert "n_captures" in df.columns

    def test_n_captures(self):
        results = _make_vi_results(2, 4)
        df = build_vi_output_d(results)
        assert df["n_captures"].iloc[0] == 4

    def test_single_capture_per_plot(self):
        results = _make_vi_results(2, 1)
        df = build_vi_output_d(results)
        assert len(df) == 2
        # Single capture → weighted mean equals the mean
        assert df["NDVI_weighted_mean"].iloc[0] == pytest.approx(0.6, abs=1e-5)

    def test_empty(self):
        df = build_vi_output_d([])
        assert len(df) == 0

    def test_weighted_mean_closer_to_nadir(self):
        """cos-weighted average should give more weight to lower angles."""
        r1 = PlotVIResult(
            plot_id="P001", capture_uuid="C1",
            view_zenith_deg=1.0,
            vi_means={"NDVI": 0.8}, vi_medians={}, vi_stds={},
            band_means={"NIR": 0.4}, band_medians={}, band_stds={},
            n_vegetation_pixels=100, vegetation_coverage=0.5,
        )
        r2 = PlotVIResult(
            plot_id="P001", capture_uuid="C2",
            view_zenith_deg=7.0,
            vi_means={"NDVI": 0.6}, vi_medians={}, vi_stds={},
            band_means={"NIR": 0.3}, band_medians={}, band_stds={},
            n_vegetation_pixels=100, vegetation_coverage=0.5,
        )
        df = build_vi_output_d([r1, r2], vi_names=["NDVI"])
        wm = df["NDVI_weighted_mean"].iloc[0]
        # Weighted mean should be closer to 0.8 (lower angle)
        assert wm > 0.7
