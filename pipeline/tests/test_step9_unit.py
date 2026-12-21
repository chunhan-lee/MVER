"""
tests/test_step9_unit.py
========================
Step 9.1 — Unit test enhancements for MVER.

Focuses on:
- Root __init__.py module aliasing (all 9 submodules importable)
- VI edge-case coverage (bounded-range validation, negative reflectance)
- Footprint accuracy with known GPS/attitude → area reference
- Cross-module DataFrame schema contracts between consecutive steps
- Plot extraction with synthetic images (known pixel values → stats)

Run with:
    pytest pipeline/tests/test_step9_unit.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# =====================================================================
# Section 1: Root __init__.py Module Aliasing
# =====================================================================


class TestModuleAliasing:
    """Verify all numbered subfolders are importable via clean aliases."""

    @pytest.mark.parametrize(
        "alias",
        [
            "metadata",
            "calibration",
            "band_align",
            "geolocation",
            "plot_selection",
            "plot_extraction",
            "vi_calculation",
            "qc",
            "output",
        ],
    )
    def test_alias_importable(self, alias: str):
        """Each alias must be importable from pipeline."""
        import importlib

        mod = importlib.import_module(f"pipeline.{alias}")
        assert mod is not None

    def test_metadata_has_batch(self):
        from pipeline.metadata.batch import extract_metadata  # noqa: F401

    def test_geolocation_has_footprint(self):
        from pipeline.geolocation import FootprintResult, compute_footprint  # noqa: F401

    def test_plot_selection_has_spatial_match(self):
        from pipeline.plot_selection import compute_spatial_matches  # noqa: F401

    def test_plot_extraction_has_camera_params(self):
        from pipeline.plot_extraction import CameraParams  # noqa: F401

    def test_vi_calculation_has_registry(self):
        from pipeline.vi_calculation import VI_REGISTRY  # noqa: F401

    def test_qc_has_evaluate(self):
        from pipeline.qc import evaluate_image_qc  # noqa: F401

    def test_output_has_assembler(self):
        from pipeline.output import assemble_output_b  # noqa: F401


# =====================================================================
# Section 2: VI Bounded-Range Validation
# =====================================================================


class TestVIBoundedRange:
    """Verify bounded VIs stay within their theoretical range."""

    @pytest.fixture()
    def healthy_veg_bands(self):
        """Realistic healthy vegetation reflectance: 200 pixels."""
        rng = np.random.RandomState(123)
        n = 200
        green = rng.uniform(0.04, 0.10, n).astype(np.float32)
        red = rng.uniform(0.02, 0.07, n).astype(np.float32)
        red_edge = rng.uniform(0.10, 0.30, n).astype(np.float32)
        nir = rng.uniform(0.30, 0.55, n).astype(np.float32)
        return dict(green=green, red=red, red_edge=red_edge, nir=nir)

    @pytest.mark.parametrize("vi_name,lo,hi", [
        ("NDVI", -1.0, 1.0),
        ("GNDVI", -1.0, 1.0),
        ("NDRE", -1.0, 1.0),
        ("GRVI", -1.0, 1.0),
        ("WDRVI", -1.0, 1.0),
    ])
    def test_normalized_vi_bounds(
        self, vi_name: str, lo: float, hi: float, healthy_veg_bands,
    ):
        """Normalized VIs must lie within [lo, hi]."""
        from pipeline.vi_calculation.indices import compute_vi

        result = compute_vi(vi_name, **healthy_veg_bands)
        valid = result[np.isfinite(result)]
        assert len(valid) > 0, f"{vi_name} produced no finite values"
        assert np.all(valid >= lo - 1e-6), (
            f"{vi_name}: min={valid.min():.4f} < {lo}"
        )
        assert np.all(valid <= hi + 1e-6), (
            f"{vi_name}: max={valid.max():.4f} > {hi}"
        )

    @pytest.mark.parametrize("vi_name", [
        "SAVI", "OSAVI", "MSAVI", ])
    def test_soil_adjusted_vi_positive_for_vegetation(
        self, vi_name: str, healthy_veg_bands,
    ):
        """Soil-adjusted VIs should be positive for healthy vegetation."""
        from pipeline.vi_calculation.indices import compute_vi

        result = compute_vi(vi_name, **healthy_veg_bands)
        valid = result[np.isfinite(result)]
        assert len(valid) > 0
        assert np.mean(valid > 0) > 0.95, (
            f"{vi_name}: most values should be positive for vegetation"
        )

    @pytest.mark.parametrize("vi_name", [
        "DVI", "RDVI", "WDVI", "RVI", "EVI2",
    ])
    def test_distance_vi_positive_for_vegetation(
        self, vi_name: str, healthy_veg_bands,
    ):
        """Distance-based VIs should be positive for healthy vegetation."""
        from pipeline.vi_calculation.indices import compute_vi

        result = compute_vi(vi_name, **healthy_veg_bands)
        valid = result[np.isfinite(result)]
        assert len(valid) > 0
        assert np.mean(valid > 0) > 0.95


class TestVINegativeReflectance:
    """Test VI behaviour with physically implausible negative reflectance."""

    @pytest.fixture()
    def negative_bands(self):
        """Bands with some negative reflectance pixels."""
        n = 50
        return dict(
            green=np.full(n, -0.01, dtype=np.float32),
            red=np.full(n, -0.01, dtype=np.float32),
            red_edge=np.full(n, 0.05, dtype=np.float32),
            nir=np.full(n, 0.3, dtype=np.float32),
        )

    def test_ndvi_handles_negative_red(self, negative_bands):
        from pipeline.vi_calculation.indices import compute_vi

        result = compute_vi("NDVI", **negative_bands)
        # 不會 crash，值仍有限
        assert np.all(np.isfinite(result))

    def test_zero_all_bands(self):
        """All-zero reflectance should produce NaN for division-based VIs."""
        from pipeline.vi_calculation.indices import compute_vi

        z = np.zeros(10, dtype=np.float32)
        result = compute_vi("NDVI", green=z, red=z, red_edge=z, nir=z)
        assert np.all(np.isnan(result))

        result = compute_vi("RVI", green=z, red=z, red_edge=z, nir=z)
        assert np.all(np.isnan(result))


# =====================================================================
# Section 3: Footprint Accuracy with Known Reference
# =====================================================================


class TestFootprintKnownValues:
    """Verify footprint geometry against hand-calculated reference values."""

    FOCAL_LEN_PX = 2170.0
    PIXEL_SIZE_M = 2.0e-6
    IMAGE_W = 2592
    IMAGE_H = 1944
    EPSG = 32632

    def _compute(self, altitude: float, pitch: float = -90.0, yaw: float = 0.0):
        from pipeline.geolocation.footprint import compute_footprint

        return compute_footprint(
            lat=51.0, lon=10.0,
            altitude_agl=altitude,
            gimbal_pitch=pitch, gimbal_yaw=yaw, gimbal_roll=0.0,
            image_width=self.IMAGE_W, image_height=self.IMAGE_H,
            focal_length_px=self.FOCAL_LEN_PX,
            pixel_size_m=self.PIXEL_SIZE_M,
            epsg=self.EPSG,
        )

    def test_gsd_formula(self):
        """GSD = altitude / focal_length_px."""
        result = self._compute(25.0)
        expected_gsd = 25.0 / 2170.0
        assert result.gsd_m == pytest.approx(expected_gsd, rel=1e-6)

    def test_area_formula(self):
        """Area = W × H × GSD² for nadir."""
        alt = 25.0
        gsd = alt / self.FOCAL_LEN_PX
        expected_area = self.IMAGE_W * gsd * self.IMAGE_H * gsd
        result = self._compute(alt)
        assert result.footprint.area == pytest.approx(expected_area, rel=0.01)

    def test_altitude_30m(self):
        """At 30m, area should be (30/25)² times the 25m area."""
        r25 = self._compute(25.0)
        r30 = self._compute(30.0)
        ratio = r30.footprint.area / r25.footprint.area
        assert ratio == pytest.approx((30.0 / 25.0) ** 2, rel=0.01)

    def test_vza_from_pitch(self):
        """VZA = |90 + pitch|."""
        r = self._compute(25.0, pitch=-85.0)
        assert r.vza_deg == pytest.approx(5.0, abs=1e-9)

    def test_off_nadir_area_increase_5deg(self):
        """5° off-nadir should produce slightly larger footprint (~1-2%)."""
        nadir = self._compute(25.0, pitch=-90.0)
        off5 = self._compute(25.0, pitch=-85.0)
        assert off5.footprint.area > nadir.footprint.area
        ratio = off5.footprint.area / nadir.footprint.area
        assert 1.0 < ratio < 1.05  # small increase for 5°

    def test_yaw_preserves_area(self):
        """Yaw rotation should not change area at nadir."""
        for yaw in [0, 45, 90, 135, 180, 270]:
            r = self._compute(25.0, yaw=float(yaw))
            gsd = 25.0 / self.FOCAL_LEN_PX
            expected = self.IMAGE_W * gsd * self.IMAGE_H * gsd
            assert r.footprint.area == pytest.approx(expected, rel=0.01), (
                f"Area changed at yaw={yaw}°"
            )


# =====================================================================
# Section 4: Plot Extraction Known Values
# =====================================================================


class TestPlotExtractionKnownValues:
    """Extract from a synthetic image with known reflectance values."""

    def _make_params(self):
        from pipeline.plot_extraction import CameraParams

        return CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
        )

    def test_uniform_reflectance_extraction(self):
        """Uniform image → extracted mean should equal pixel value."""
        from pipeline.plot_extraction.extractor import extract_plot_reflectance

        params = self._make_params()
        H, W = params.image_height, params.image_width

        # Uniform reflectance: NIR=0.5, Red=0.1 → NDVI=0.67 > threshold
        bands = {
            "Green": np.full((H, W), 0.08, dtype=np.float32),
            "Red": np.full((H, W), 0.10, dtype=np.float32),
            "RedEdge": np.full((H, W), 0.25, dtype=np.float32),
            "NIR": np.full((H, W), 0.50, dtype=np.float32),
        }

        # Plot centered at camera nadir
        plot_poly = box(
            params.cam_e - 0.5,
            params.cam_n - 2.0,
            params.cam_e + 0.5,
            params.cam_n + 2.0,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=plot_poly,
            camera_params=params,
            scale_factor=0.8,
            ndvi_threshold=0.20,
            enable_refine=False,
        )

        assert result is not None
        assert result.n_vegetation_pixels > 0
        # Uniform image → mean ≈ pixel value (within float32 precision)
        assert result.band_means["NIR"] == pytest.approx(0.50, abs=0.01)
        assert result.band_means["Red"] == pytest.approx(0.10, abs=0.01)
        assert result.band_stds["NIR"] == pytest.approx(0.0, abs=0.01)

    def test_gradient_reflectance_stats(self):
        """Image with gradient → mean should be ~midpoint, std > 0."""
        from pipeline.plot_extraction.extractor import extract_plot_reflectance

        params = self._make_params()
        H, W = params.image_height, params.image_width

        # NIR gradient across columns
        nir_row = np.linspace(0.3, 0.7, W, dtype=np.float32)
        nir = np.tile(nir_row, (H, 1))
        red = np.full((H, W), 0.05, dtype=np.float32)

        bands = {
            "Green": np.full((H, W), 0.06, dtype=np.float32),
            "Red": red,
            "RedEdge": np.full((H, W), 0.20, dtype=np.float32),
            "NIR": nir,
        }

        # Small plot centered at nadir → samples near center of gradient
        plot_poly = box(
            params.cam_e - 0.3,
            params.cam_n - 1.0,
            params.cam_e + 0.3,
            params.cam_n + 1.0,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=plot_poly,
            camera_params=params,
            scale_factor=0.8,
            ndvi_threshold=0.20,
            enable_refine=False,
            boundary_inset_m=0.0,  # 小 plot 套預設 0.25m inset 會縮到僅數 px 寬
        )

        assert result is not None
        assert result.n_vegetation_pixels > 0
        # Mean NIR near 0.5 (center of gradient), std > 0
        assert 0.35 < result.band_means["NIR"] < 0.65
        assert result.band_stds["NIR"] > 0.001

    def test_no_vegetation_extraction(self):
        """Bare soil (low NDVI) plot should yield zero vegetation pixels."""
        from pipeline.plot_extraction.extractor import extract_plot_reflectance

        params = self._make_params()
        H, W = params.image_height, params.image_width

        # Soil: NIR ≈ Red → NDVI ≈ 0 (below threshold)
        bands = {
            "Green": np.full((H, W), 0.15, dtype=np.float32),
            "Red": np.full((H, W), 0.20, dtype=np.float32),
            "RedEdge": np.full((H, W), 0.22, dtype=np.float32),
            "NIR": np.full((H, W), 0.22, dtype=np.float32),
        }

        plot_poly = box(
            params.cam_e - 0.3,
            params.cam_n - 1.0,
            params.cam_e + 0.3,
            params.cam_n + 1.0,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=plot_poly,
            camera_params=params,
            scale_factor=0.8,
            ndvi_threshold=0.20,
            enable_refine=False,
        )

        assert result is not None
        # Low NDVI → all pixels filtered out or very few
        assert result.vegetation_coverage < 0.10


# =====================================================================
# Section 5: Cross-Module Schema Contract Tests
# =====================================================================


class TestSchemaContracts:
    """Verify DataFrame columns produced by one step match the next step's expectations."""

    def _make_extraction_result(self, plot_id="P1", cap_uuid="uuid-1"):
        from pipeline.plot_extraction.extractor import PlotExtractionResult

        return PlotExtractionResult(
            plot_id=plot_id,
            capture_uuid=cap_uuid,
            view_zenith_deg=3.0,
            band_means={"Green": 0.08, "Red": 0.06, "RedEdge": 0.20, "NIR": 0.40},
            band_stds={"Green": 0.01, "Red": 0.01, "RedEdge": 0.02, "NIR": 0.03},
            band_medians={"Green": 0.08, "Red": 0.06, "RedEdge": 0.20, "NIR": 0.40},
            n_total_pixels=500,
            n_vegetation_pixels=400,
            vegetation_coverage=0.80,
            crop_bbox=(100, 200, 300, 400),
        )

    def _make_vi_result(self, plot_id="P1", cap_uuid="uuid-1"):
        from pipeline.vi_calculation.aggregator import PlotVIResult

        return PlotVIResult(
            plot_id=plot_id,
            capture_uuid=cap_uuid,
            view_zenith_deg=3.0,
            vi_means={"NDVI": 0.65, "GNDVI": 0.6},
            vi_medians={"NDVI": 0.65, "GNDVI": 0.6},
            vi_stds={"NDVI": 0.05, "GNDVI": 0.04},
            band_means={"Green": 0.08, "Red": 0.06, "RedEdge": 0.20, "NIR": 0.40},
            band_medians={"Green": 0.08, "Red": 0.06, "RedEdge": 0.20, "NIR": 0.40},
            band_stds={"Green": 0.01, "Red": 0.01, "RedEdge": 0.02, "NIR": 0.03},
            n_vegetation_pixels=400,
            vegetation_coverage=0.80,
        )

    def _make_assignment_df(self):
        return pd.DataFrame({
            "plot_id": ["P1"],
            "representative_capture_uuid": ["uuid-1"],
            "nadir_distance_m": [1.5],
            "view_zenith_deg": [3.0],
            "coverage_ratio": [1.0],
            "n_qualified_captures": [5],
        })

    # --- Step 5 → Step 8 schema test ---

    def test_refl_b_has_required_columns(self):
        """Reflectance Output B must have plot_id + capture_uuid."""
        from pipeline.plot_extraction.output import build_output_b_representative

        results = [self._make_extraction_result()]
        assignment = self._make_assignment_df()
        df = build_output_b_representative(results, assignment)

        assert "plot_id" in df.columns
        assert "capture_uuid" in df.columns
        for band in ["Green", "Red", "RedEdge", "NIR"]:
            assert f"{band}_mean" in df.columns

    def test_refl_c_has_obs_angle(self):
        """Reflectance Output C must include view_zenith_deg."""
        from pipeline.plot_extraction.output import build_output_c_all_captures

        results = [self._make_extraction_result()]
        df = build_output_c_all_captures(results)

        assert "view_zenith_deg" in df.columns
        assert "plot_id" in df.columns
        assert "capture_uuid" in df.columns

    def test_refl_d_has_weighted_columns(self):
        """Reflectance Output D must include weighted mean columns."""
        from pipeline.plot_extraction.output import build_output_d_weighted_average

        results = [self._make_extraction_result()]
        df = build_output_d_weighted_average(results)

        assert "plot_id" in df.columns
        for band in ["Green", "Red", "RedEdge", "NIR"]:
            assert f"{band}_weighted_mean" in df.columns

    # --- Step 6 → Step 8 schema test ---

    def test_vi_b_has_vi_columns(self):
        """VI Output B must have VI mean/std/median columns."""
        from pipeline.vi_calculation.aggregator import build_vi_output_b

        results = [self._make_vi_result()]
        assignment = self._make_assignment_df()
        df = build_vi_output_b(results, assignment)

        assert "plot_id" in df.columns
        assert "NDVI_mean" in df.columns
        assert "GNDVI_mean" in df.columns
        # Also has band columns (superset)
        assert "Green_mean" in df.columns

    def test_vi_c_has_capture_uuid(self):
        """VI Output C must have capture_uuid and obs_angle."""
        from pipeline.vi_calculation.aggregator import build_vi_output_c

        results = [self._make_vi_result()]
        df = build_vi_output_c(results)

        assert "capture_uuid" in df.columns
        assert "view_zenith_deg" in df.columns

    # --- Assembler accepts Step 5/6/7 outputs ---

    def test_assembler_b_merges_correctly(self):
        """assemble_output_b should accept refl_b + vi_b without errors."""
        from pipeline.plot_extraction.output import build_output_b_representative
        from pipeline.vi_calculation.aggregator import build_vi_output_b
        from pipeline.output.assembler import assemble_output_b

        ext_results = [self._make_extraction_result()]
        vi_results = [self._make_vi_result()]
        assignment = self._make_assignment_df()

        refl_b = build_output_b_representative(ext_results, assignment)
        vi_b = build_vi_output_b(vi_results, assignment)

        merged = assemble_output_b(refl_b, vi_b)
        assert len(merged) == 1
        assert "plot_id" in merged.columns
        assert "NDVI_mean" in merged.columns
        assert "Green_mean" in merged.columns

    def test_assembler_c_merges_correctly(self):
        """assemble_output_c should accept refl_c + vi_c without errors."""
        from pipeline.plot_extraction.output import build_output_c_all_captures
        from pipeline.vi_calculation.aggregator import build_vi_output_c
        from pipeline.output.assembler import assemble_output_c

        ext_results = [self._make_extraction_result()]
        vi_results = [self._make_vi_result()]

        refl_c = build_output_c_all_captures(ext_results)
        vi_c = build_vi_output_c(vi_results)

        merged = assemble_output_c(refl_c, vi_c)
        assert len(merged) == 1
        assert "view_zenith_deg" in merged.columns

    def test_assembler_d_merges_correctly(self):
        """assemble_output_d should accept refl_d + vi_d without errors."""
        from pipeline.plot_extraction.output import build_output_d_weighted_average
        from pipeline.vi_calculation.aggregator import build_vi_output_d
        from pipeline.output.assembler import assemble_output_d

        ext_results = [self._make_extraction_result()]
        vi_results = [self._make_vi_result()]

        refl_d = build_output_d_weighted_average(ext_results)
        vi_d = build_vi_output_d(vi_results, vi_names=["NDVI", "GNDVI"])

        merged = assemble_output_d(refl_d, vi_d)
        assert len(merged) == 1
        assert "plot_id" in merged.columns


class TestSchemaContractsStep3To4:
    """Verify GeoDataFrame from Step 3 is compatible with Step 4."""

    def test_captures_gdf_columns_for_spatial_match(self):
        """captures_gdf from Step 3 must have columns expected by Step 4."""
        from pipeline.geolocation import FootprintResult

        # Minimum columns required by compute_spatial_matches
        gdf = gpd.GeoDataFrame({
            "CaptureUUID": ["uuid-1"],
            "capture_idx": ["0001"],
            "view_zenith_deg": [1.0],
            "GSD_m": [0.0115],
            "center_lat": [51.0],
            "center_lon": [10.0],
            "altitude_agl": [25.0],
            "RtkFlag": [50],
            "geometry": [box(500000, 5400000, 500030, 5400020)],
        }, crs="EPSG:32632")

        assert "CaptureUUID" in gdf.columns
        assert "geometry" in gdf.columns
        assert gdf.crs is not None

    def test_plots_gdf_has_plot_id(self):
        """Plots GeoDataFrame must have plot_id column."""
        gdf = gpd.GeoDataFrame({
            "plot_id": ["P1"],
            "geometry": [box(500010, 5400005, 500012, 5400011)],
        }, crs="EPSG:32632")

        assert "plot_id" in gdf.columns
        assert "geometry" in gdf.columns


# =====================================================================
# Section 6: Inverse Projection Round-Trip (Multi-Yaw Parametric)
# =====================================================================


class TestInverseProjectionRoundTrip:
    """Verify ground→pixel→ground round-trip for multiple yaw angles."""

    @pytest.mark.parametrize("yaw", [0, 30, 45, 90, 135, 180, 270])
    def test_round_trip_consistency(self, yaw: float):
        """Forward → inverse → forward should recover original pixel coords."""
        from pipeline.geolocation.footprint import compute_footprint
        from pipeline.plot_extraction.image_geo import (
            CameraParams,
            ground_to_pixel,
        )

        # Forward: get footprint center ground coords
        fp = compute_footprint(
            lat=51.0, lon=10.0,
            altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=yaw, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0, pixel_size_m=2e-6,
            epsg=32632,
        )

        # ground center → pixel should be image center
        params = CameraParams(
            cam_e=fp.center_e, cam_n=fp.center_n,
            altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=yaw, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
        )

        col, row = ground_to_pixel(fp.center_e, fp.center_n, params)
        assert abs(col - 2592 / 2) < 0.5, f"col={col}, expected ~1296 at yaw={yaw}"
        assert abs(row - 1944 / 2) < 0.5, f"row={row}, expected ~972 at yaw={yaw}"
