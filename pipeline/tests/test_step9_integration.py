"""
tests/test_step9_integration.py
================================
Step 9.2 — Cross-module integration tests for MVER.

Focuses on:
- Step 5 → Step 6: extraction results feeding into VI computation
- Step 3 → Step 4: GeoDataFrame feeding into spatial match
- Step 6 → Step 8: VI outputs merging into assembler
- Step 7 → Step 8: QC summaries feeding into assembler
- Synthetic multi-step pipeline: metadata → footprint → match → extraction → VI → QC → output
- Error recovery: partial step failure handling
- Multi-date batch execution

Run with:
    pytest pipeline/tests/test_step9_integration.py -v
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# =====================================================================
# Common fixtures
# =====================================================================

_BAND_NAMES = ["Green", "Red", "RedEdge", "NIR"]


def _make_camera_params(
    cam_e: float = 500000.0,
    cam_n: float = 5400000.0,
    yaw: float = 0.0,
):
    from pipeline.plot_extraction import CameraParams

    return CameraParams(
        cam_e=cam_e, cam_n=cam_n, altitude_agl=25.0,
        gimbal_pitch=-90.0, gimbal_yaw=yaw, gimbal_roll=0.0,
        image_width=2592, image_height=1944,
        focal_length_px=2170.0,
    )


def _make_uniform_bands(
    height: int = 1944, width: int = 2592,
    green: float = 0.07, red: float = 0.05,
    red_edge: float = 0.20, nir: float = 0.45,
) -> dict[str, np.ndarray]:
    """Uniform reflectance bands (healthy vegetation)."""
    return {
        "Green": np.full((height, width), green, dtype=np.float32),
        "Red": np.full((height, width), red, dtype=np.float32),
        "RedEdge": np.full((height, width), red_edge, dtype=np.float32),
        "NIR": np.full((height, width), nir, dtype=np.float32),
    }


def _make_plot_polygon(center_e: float, center_n: float, w: float = 1.2, h: float = 5.0):
    """Rectangular plot polygon centred at given coords."""
    return box(center_e - w / 2, center_n - h / 2, center_e + w / 2, center_n + h / 2)


# =====================================================================
# Section 1: Step 5 → Step 6 Integration
# =====================================================================


class TestExtractionToVI:
    """Verify end-to-end flow: pixel extraction → VI computation → aggregation."""

    def test_extraction_and_vi_for_single_plot(self):
        """Extract reflectance, compute VIs, and aggregate for one plot."""
        from pipeline.plot_extraction.extractor import extract_plot_reflectance
        from pipeline.vi_calculation import (
            compute_vi_for_plot_pixels,
            aggregate_vi_stats,
        )

        params = _make_camera_params()
        bands = _make_uniform_bands()
        polygon = _make_plot_polygon(params.cam_e, params.cam_n)

        # Step 5: Extract plot reflectance (get stats + pixel positions)
        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=polygon,
            camera_params=params,
            scale_factor=0.8,
            ndvi_threshold=0.20,
            enable_refine=False,
            boundary_inset_m=0.0,  # 手動重建的 mask 未含 inset，需一致
        )
        assert result is not None
        assert result.n_vegetation_pixels > 0

        # Simulate pixel-level data from the extraction area
        # (in actual pipeline, pixels are in memory during step 5+6)
        from pipeline.plot_extraction.image_geo import (
            project_polygon_to_pixels,
            rasterize_polygon_mask,
        )
        from pipeline.plot_extraction.extractor import (
            scale_polygon_by_centroid,
            _compute_ndvi,
            _create_vegetation_mask,
        )

        scaled = scale_polygon_by_centroid(polygon, 0.8)
        px_coords = project_polygon_to_pixels(scaled, params)
        mask = rasterize_polygon_mask(
            px_coords, params.image_width, params.image_height,
        )

        # Vegetation mask
        ndvi = _compute_ndvi(bands["NIR"], bands["Red"])
        veg_mask = mask & _create_vegetation_mask(ndvi, 0.20) & ~np.isnan(ndvi)

        band_pixels = {}
        for name, img in bands.items():
            band_pixels[name] = img[veg_mask]

        # Step 6: Compute VIs
        vi_names = ["NDVI", "GNDVI", "SAVI"]
        vi_arrays = compute_vi_for_plot_pixels(
            band_pixels=band_pixels,
            vi_names=vi_names,
        )

        assert len(vi_arrays) == 3
        for vi_name in vi_names:
            assert vi_name in vi_arrays
            assert len(vi_arrays[vi_name]) == result.n_vegetation_pixels

        # Step 6: Aggregate statistics
        vi_result = aggregate_vi_stats(
            vi_arrays=vi_arrays,
            band_pixels=band_pixels,
            plot_id="test-plot",
            capture_uuid="test-uuid",
            view_zenith_deg=2.5,
        )

        assert vi_result.plot_id == "test-plot"
        assert vi_result.vi_means["NDVI"] > 0.5  # healthy veg
        assert vi_result.vi_means["GNDVI"] > 0
        assert vi_result.vi_means["SAVI"] > 0

    def test_vi_output_b_from_real_extraction(self):
        """Build VI Output B from actual extraction + VI computation results."""
        from pipeline.plot_extraction.extractor import (
            PlotExtractionResult,
        )
        from pipeline.vi_calculation.aggregator import (
            PlotVIResult,
            build_vi_output_b,
        )

        # Simulate 3 plots, each with a representative capture
        vi_results = []
        for pid in ["P1", "P2", "P3"]:
            vi_results.append(PlotVIResult(
                plot_id=pid,
                capture_uuid=f"uuid-{pid}",
                view_zenith_deg=3.0,
                vi_means={"NDVI": 0.6 + 0.05 * hash(pid) % 10 / 10},
                vi_medians={"NDVI": 0.6},
                vi_stds={"NDVI": 0.05},
                band_means=dict(zip(_BAND_NAMES, [0.08, 0.06, 0.20, 0.40])),
                band_medians=dict(zip(_BAND_NAMES, [0.08, 0.06, 0.20, 0.40])),
                band_stds=dict(zip(_BAND_NAMES, [0.01, 0.01, 0.02, 0.03])),
                n_vegetation_pixels=400,
                vegetation_coverage=0.80,
            ))

        assignment_df = pd.DataFrame({
            "plot_id": ["P1", "P2", "P3"],
            "representative_capture_uuid": ["uuid-P1", "uuid-P2", "uuid-P3"],
        })

        df = build_vi_output_b(vi_results, assignment_df)
        assert len(df) == 3
        assert "NDVI_mean" in df.columns
        assert "Green_mean" in df.columns


# =====================================================================
# Section 2: Step 3 → Step 4 Integration
# =====================================================================


class TestGeolocationToPlotSelection:
    """Verify GeoDataFrame from footprint feeds into spatial matching."""

    def test_footprint_gdf_to_spatial_match(self):
        """Build a capture GeoDataFrame and use it in spatial matching."""
        from pipeline.plot_selection import (
            compute_spatial_matches,
            select_representative_captures,
        )

        # Synthetic captures GeoDataFrame (2 captures overlapping 2 plots)
        cam_e, cam_n = 500010.0, 5400010.0
        fp_half_w = 12.5  # ~25m / 2
        fp_half_h = 9.5   # ~19m / 2

        captures_gdf = gpd.GeoDataFrame({
            "CaptureUUID": ["cap-1", "cap-2"],
            "capture_idx": ["0001", "0002"],
            "view_zenith_deg": [0.5, 0.3],
            "GSD_m": [0.0115, 0.0115],
            "center_lat": [51.0, 51.0001],
            "center_lon": [10.0, 10.0001],
            "altitude_agl": [25.0, 25.0],
            "RtkFlag": [50, 50],
            "geometry": [
                box(cam_e - fp_half_w, cam_n - fp_half_h,
                    cam_e + fp_half_w, cam_n + fp_half_h),
                box(cam_e - fp_half_w + 2, cam_n - fp_half_h + 1,
                    cam_e + fp_half_w + 2, cam_n + fp_half_h + 1),
            ],
        }, crs="EPSG:32632")

        # Small plots inside footprint area
        plots_gdf = gpd.GeoDataFrame({
            "plot_id": ["P1", "P2"],
            "geometry": [
                box(cam_e - 0.5, cam_n - 2.5, cam_e + 0.5, cam_n + 2.5),
                box(cam_e + 3, cam_n - 2.5, cam_e + 4, cam_n + 2.5),
            ],
        }, crs="EPSG:32632")

        # Spatial match
        matches = compute_spatial_matches(
            captures_gdf=captures_gdf,
            plots_gdf=plots_gdf,
            min_coverage_ratio=0.80,
        )

        assert len(matches) > 0
        assert "plot_id" in matches.columns
        assert "CaptureUUID" in matches.columns
        assert "coverage_ratio" in matches.columns
        assert "nadir_distance_m" in matches.columns
        assert "view_zenith_deg" in matches.columns

        # Select representatives
        assignment = select_representative_captures(matches)
        assert len(assignment) > 0
        assert "representative_capture_uuid" in assignment.columns

    def test_empty_captures_gdf(self):
        """Empty captures should produce empty matches."""
        from pipeline.plot_selection import compute_spatial_matches

        captures_gdf = gpd.GeoDataFrame(
            columns=["CaptureUUID", "capture_idx", "geometry",
                      "altitude_agl", "view_zenith_deg"],
            geometry="geometry",
            crs="EPSG:32632",
        )
        plots_gdf = gpd.GeoDataFrame({
            "plot_id": ["P1"],
            "geometry": [box(500000, 5400000, 500001, 5400006)],
        }, crs="EPSG:32632")

        matches = compute_spatial_matches(
            captures_gdf=captures_gdf,
            plots_gdf=plots_gdf,
            min_coverage_ratio=0.80,
        )
        assert len(matches) == 0


# =====================================================================
# Section 3: Step 7 → Step 8 Integration (QC → Assembler)
# =====================================================================


class TestQCToAssembler:
    """Verify QC summary DataFrames are compatible with the assembler."""

    def _make_synthetic_data(self, n_plots: int = 5, n_captures: int = 10):
        """Generate synthetic data crossing Steps 5–8."""
        from pipeline.plot_extraction.extractor import PlotExtractionResult
        from pipeline.vi_calculation.aggregator import PlotVIResult

        plot_ids = [f"P{i}" for i in range(1, n_plots + 1)]
        cap_uuids = [f"uuid-{j}" for j in range(1, n_captures + 1)]
        rng = np.random.RandomState(42)

        ext_results = []
        vi_results = []

        for pid in plot_ids:
            for cid in cap_uuids[:3]:  # each plot has 3 captures
                obs_angle = rng.uniform(1, 8)
                band_m = {b: float(rng.uniform(0.03, 0.5)) for b in _BAND_NAMES}
                band_s = {b: float(rng.uniform(0.005, 0.03)) for b in _BAND_NAMES}
                n_veg = int(rng.uniform(200, 800))

                ext_results.append(PlotExtractionResult(
                    plot_id=pid,
                    capture_uuid=cid,
                    view_zenith_deg=obs_angle,
                    band_means=band_m,
                    band_stds=band_s,
                    band_medians=band_m,
                    n_total_pixels=1000,
                    n_vegetation_pixels=n_veg,
                    vegetation_coverage=n_veg / 1000,
                ))

                vi_m = {"NDVI": float(rng.uniform(0.4, 0.85))}
                vi_results.append(PlotVIResult(
                    plot_id=pid,
                    capture_uuid=cid,
                    view_zenith_deg=obs_angle,
                    vi_means=vi_m,
                    vi_medians=vi_m,
                    vi_stds={"NDVI": float(rng.uniform(0.02, 0.08))},
                    band_means=band_m,
                    band_medians=band_m,
                    band_stds=band_s,
                    n_vegetation_pixels=n_veg,
                    vegetation_coverage=n_veg / 1000,
                ))

        assignment_df = pd.DataFrame({
            "plot_id": plot_ids,
            "representative_capture_uuid": [cap_uuids[0]] * n_plots,
            "nadir_distance_m": [1.5] * n_plots,
            "view_zenith_deg": [3.0] * n_plots,
            "coverage_ratio": [1.0] * n_plots,
            "n_qualified_captures": [3] * n_plots,
        })

        return ext_results, vi_results, assignment_df

    def test_full_qc_to_assembler_b(self):
        """Build QC summaries and feed them into assemble_output_b."""
        from pipeline.plot_extraction.output import build_output_b_representative
        from pipeline.vi_calculation.aggregator import build_vi_output_b, build_vi_output_d
        from pipeline.qc import evaluate_all_captures, build_image_qc_summary
        from pipeline.qc import evaluate_all_plots, build_plot_qc_summary
        from pipeline.output.assembler import assemble_output_b

        ext_results, vi_results, assignment_df = self._make_synthetic_data()

        # Build reflectance / VI Output B
        refl_b = build_output_b_representative(ext_results, assignment_df)
        vi_b = build_vi_output_b(vi_results, assignment_df)

        # Build capture GeoDataFrame for image QC
        captures_gdf = gpd.GeoDataFrame({
            "CaptureUUID": ["uuid-1", "uuid-2", "uuid-3"],
            "capture_idx": ["0001", "0002", "0003"],
            "RtkFlag": [50, 50, 50],
            "SurveyingMode": [1, 1, 1],
            "view_zenith_deg": [0.5, 0.3, 0.8],
            "band_align_nmi": [0.92, 0.95, 0.88],
            "geometry": [
                box(500000, 5400000, 500025, 5400019),
                box(500002, 5400001, 500027, 5400020),
                box(499998, 5399999, 500023, 5400018),
            ],
        }, crs="EPSG:32632")

        image_results = evaluate_all_captures(captures_gdf)
        image_qc = build_image_qc_summary(image_results)

        # Build VI Output D for plot QC
        vi_d = build_vi_output_d(vi_results, vi_names=["NDVI"])

        plot_results = evaluate_all_plots(vi_d)
        plot_qc = build_plot_qc_summary(plot_results)

        # Assemble
        merged = assemble_output_b(refl_b, vi_b, plot_qc, image_qc)
        assert len(merged) > 0
        assert "plot_id" in merged.columns
        # QC columns should be prefixed
        qc_cols = [c for c in merged.columns if c.startswith("plot_qc_")]
        assert len(qc_cols) > 0

    def test_full_qc_to_assembler_c(self):
        """Build QC summaries and feed them into assemble_output_c."""
        from pipeline.plot_extraction.output import build_output_c_all_captures
        from pipeline.vi_calculation.aggregator import build_vi_output_c
        from pipeline.qc import evaluate_all_captures, build_image_qc_summary
        from pipeline.output.assembler import assemble_output_c

        ext_results, vi_results, _ = self._make_synthetic_data()

        refl_c = build_output_c_all_captures(ext_results)
        vi_c = build_vi_output_c(vi_results)

        captures_gdf = gpd.GeoDataFrame({
            "CaptureUUID": [f"uuid-{j}" for j in range(1, 4)],
            "capture_idx": ["0001", "0002", "0003"],
            "RtkFlag": [50, 50, 50],
            "SurveyingMode": [1, 1, 1],
            "view_zenith_deg": [0.5, 0.3, 0.8],
            "geometry": [
                box(500000, 5400000, 500025, 5400019),
                box(500002, 5400001, 500027, 5400020),
                box(499998, 5399999, 500023, 5400018),
            ],
        }, crs="EPSG:32632")

        image_results = evaluate_all_captures(captures_gdf)
        image_qc = build_image_qc_summary(image_results)

        merged = assemble_output_c(refl_c, vi_c, image_qc)
        assert len(merged) > 0
        assert "capture_uuid" in merged.columns
        assert "view_zenith_deg" in merged.columns


# =====================================================================
# Section 4: Synthetic Multi-Step Pipeline (Steps 3→4→5+6→7→8)
# =====================================================================


class TestSyntheticPipeline:
    """Simulate full pipeline flow with synthetic data — no real images."""

    def _make_footprint_gdf(self, n_captures: int = 5):
        """Create synthetic capture GeoDataFrame mimicking Step 3 output."""
        cam_e, cam_n = 500010.0, 5400010.0
        rng = np.random.RandomState(99)

        records = []
        for i in range(n_captures):
            offset_e = rng.uniform(-2, 2)
            offset_n = rng.uniform(-2, 2)
            ce = cam_e + offset_e
            cn = cam_n + offset_n
            hw = 12.5
            hh = 9.5
            records.append({
                "CaptureUUID": f"cap-{i:03d}",
                "capture_idx": f"{i + 1:04d}",
                "view_zenith_deg": abs(rng.normal(0.5, 0.3)),
                "GSD_m": 0.0115,
                "center_lat": 51.0,
                "center_lon": 10.0 + i * 0.0001,
                "altitude_agl": 25.0,
                "RtkFlag": 50,
                "SurveyingMode": 1,
                "geometry": box(ce - hw, cn - hh, ce + hw, cn + hh),
            })

        return gpd.GeoDataFrame(records, crs="EPSG:32632")

    def _make_plots_gdf(self, n_plots: int = 3):
        """Create small rectangular plots inside typical footprint area."""
        cam_e, cam_n = 500010.0, 5400010.0
        records = []
        for i in range(n_plots):
            offset_e = (i - n_plots // 2) * 3  # spread 3m apart
            records.append({
                "plot_id": f"PLOT-{i + 1:02d}",
                "geometry": box(
                    cam_e + offset_e - 0.5, cam_n - 2.5,
                    cam_e + offset_e + 0.5, cam_n + 2.5,
                ),
            })
        return gpd.GeoDataFrame(records, crs="EPSG:32632")

    def test_pipeline_steps_3_to_8_synthetic(self):
        """Execute Steps 3→4→5+6→7→8 with synthetic data."""
        from pipeline.plot_selection import (
            compute_spatial_matches,
            select_representative_captures,
        )
        from pipeline.plot_extraction.extractor import PlotExtractionResult
        from pipeline.plot_extraction.output import (
            build_output_b_representative,
            build_output_c_all_captures,
            build_output_d_weighted_average,
        )
        from pipeline.vi_calculation.aggregator import (
            PlotVIResult,
            build_vi_output_b,
            build_vi_output_c,
            build_vi_output_d,
        )
        from pipeline.qc import (
            evaluate_all_captures,
            build_image_qc_summary,
            evaluate_all_plots,
            build_plot_qc_summary,
        )
        from pipeline.output.assembler import (
            assemble_output_b,
            assemble_output_c,
            assemble_output_d,
            export_csv,
        )

        captures_gdf = self._make_footprint_gdf(5)
        plots_gdf = self._make_plots_gdf(3)

        # --- Step 4: Spatial match ---
        matches_df = compute_spatial_matches(
            captures_gdf=captures_gdf,
            plots_gdf=plots_gdf,
            min_coverage_ratio=0.80,
        )
        assert len(matches_df) > 0, "Expected at least some spatial matches"

        assignment_df = select_representative_captures(matches_df)
        assert len(assignment_df) > 0

        # --- Step 5+6: Simulate extraction + VI results ---
        rng = np.random.RandomState(42)
        ext_results = []
        vi_results = []
        vi_names = ["NDVI", "GNDVI", "EVI2"]

        for _, row in matches_df.iterrows():
            pid = row["plot_id"]
            cid = row["CaptureUUID"]
            obs_angle = float(row["view_zenith_deg"])

            nir_val = float(rng.uniform(0.30, 0.55))
            red_val = float(rng.uniform(0.03, 0.08))
            green_val = float(rng.uniform(0.04, 0.10))
            re_val = float(rng.uniform(0.10, 0.25))
            n_veg = int(rng.uniform(300, 700))

            band_m = {"Green": green_val, "Red": red_val,
                       "RedEdge": re_val, "NIR": nir_val}
            band_s = {b: float(rng.uniform(0.005, 0.02)) for b in _BAND_NAMES}

            ext_results.append(PlotExtractionResult(
                plot_id=pid,
                capture_uuid=cid,
                view_zenith_deg=obs_angle,
                band_means=band_m,
                band_stds=band_s,
                band_medians=band_m,
                n_total_pixels=800,
                n_vegetation_pixels=n_veg,
                vegetation_coverage=n_veg / 800,
            ))

            # VI values computed from mean reflectance
            ndvi_val = (nir_val - red_val) / (nir_val + red_val)
            gndvi_val = (nir_val - green_val) / (nir_val + green_val)
            evi2_val = 2.5 * (nir_val - red_val) / (nir_val + 2.4 * red_val + 1)

            vi_m = {"NDVI": ndvi_val, "GNDVI": gndvi_val, "EVI2": evi2_val}
            vi_s = {k: float(rng.uniform(0.02, 0.06)) for k in vi_names}

            vi_results.append(PlotVIResult(
                plot_id=pid,
                capture_uuid=cid,
                view_zenith_deg=obs_angle,
                vi_means=vi_m,
                vi_medians=vi_m,
                vi_stds=vi_s,
                band_means=band_m,
                band_medians=band_m,
                band_stds=band_s,
                n_vegetation_pixels=n_veg,
                vegetation_coverage=n_veg / 800,
            ))

        # Build Output B/C/D
        refl_b = build_output_b_representative(ext_results, assignment_df)
        refl_c = build_output_c_all_captures(ext_results)
        refl_d = build_output_d_weighted_average(ext_results)
        vi_b = build_vi_output_b(vi_results, assignment_df)
        vi_c = build_vi_output_c(vi_results)
        vi_d = build_vi_output_d(vi_results, vi_names=vi_names)

        assert len(refl_b) > 0
        assert len(refl_c) > 0
        assert len(refl_d) > 0
        assert len(vi_b) > 0

        # --- Step 7: QC ---
        image_qc_results = evaluate_all_captures(captures_gdf)
        image_qc = build_image_qc_summary(image_qc_results)
        assert len(image_qc) == 5

        plot_qc_results = evaluate_all_plots(vi_d)
        plot_qc = build_plot_qc_summary(plot_qc_results)
        assert len(plot_qc) > 0

        # --- Step 8: Assemble ---
        merged_b = assemble_output_b(refl_b, vi_b, plot_qc, image_qc)
        merged_c = assemble_output_c(refl_c, vi_c, image_qc)
        merged_d = assemble_output_d(refl_d, vi_d, plot_qc)

        assert len(merged_b) > 0
        assert len(merged_c) > 0
        assert len(merged_d) > 0

        # Verify merged B has both refl + VI + QC columns
        assert "NDVI_mean" in merged_b.columns
        assert "Green_mean" in merged_b.columns
        qc_cols = [c for c in merged_b.columns if c.startswith("plot_qc_")]
        assert len(qc_cols) > 0

        # --- Step 8: Export CSV ---
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_b = export_csv(merged_b, Path(tmpdir) / "results_B.csv")
            assert csv_b.exists()
            # Read back and verify
            df_back = pd.read_csv(csv_b)
            assert len(df_back) == len(merged_b)
            assert "plot_id" in df_back.columns


# =====================================================================
# Section 5: GeoPackage Round-Trip
# =====================================================================


class TestGeoPackageRoundTrip:
    """Verify GeoPackage export and read-back integrity."""

    def test_export_and_read_back(self):
        from pipeline.output.assembler import export_geopackage

        # Create merged DataFrame with plot_id
        merged = pd.DataFrame({
            "plot_id": ["P1", "P2", "P3"],
            "NDVI_mean": [0.65, 0.70, 0.55],
            "Green_mean": [0.08, 0.07, 0.09],
        })

        plots_gdf = gpd.GeoDataFrame({
            "plot_id": ["P1", "P2", "P3"],
            "geometry": [
                box(500000, 5400000, 500001, 5400006),
                box(500003, 5400000, 500004, 5400006),
                box(500006, 5400000, 500007, 5400006),
            ],
        }, crs="EPSG:32632")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "test_output.gpkg"
            result_path = export_geopackage(
                merged, plots_gdf, out_path,
            )

            assert result_path.exists()

            # Read back
            gdf_back = gpd.read_file(result_path)
            assert len(gdf_back) == 3
            assert "NDVI_mean" in gdf_back.columns
            assert "geometry" in gdf_back.columns
            assert gdf_back.crs is not None


# =====================================================================
# Section 6: PipelineRunLog Integration
# =====================================================================


class TestRunLogIntegration:
    """Verify PipelineRunLog records step timings correctly."""

    def test_log_multiple_steps(self):
        from pipeline.output import PipelineRunLog

        log = PipelineRunLog(
            config_path="config.yaml",
            flight_date="20250506",
        )

        log.snapshot_config({"sensor": {"bands": 4}, "flight": {"altitude_m": 25}})
        log.log_step("metadata", duration_s=1.5, n_captures=89)
        log.log_step("calibration", duration_s=45.0, n_calibrated=81)
        log.log_step("geolocation", duration_s=3.2, n_retained=81)
        log.add_warning("Low vegetation coverage on 2 plots")
        log.log_step("extraction", duration_s=120.0, n_results=1649)

        log.finalise()

        text = log.format_text()
        assert "metadata" in text
        assert "calibration" in text
        assert "Low vegetation" in text

    def test_log_save_to_file(self):
        from pipeline.output import PipelineRunLog

        log = PipelineRunLog(config_path="config.yaml", flight_date="20250506")
        log.log_step("metadata", duration_s=1.0)
        log.finalise()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = log.save(output_dir=Path(tmpdir))
            assert out_path.exists()
            content = out_path.read_text(encoding="utf-8")
            assert "metadata" in content


# =====================================================================
# Section 7: Error Recovery / Step Failure
# =====================================================================


class TestStepFailureHandling:
    """Verify pipeline handles individual step failures gracefully."""

    def test_step2_failure_returns_error(self):
        """Missing raw dir should produce error dict."""
        from run_pipeline import run_pipeline_for_date

        cfg = {
            "paths": {"raw_images_dir": "nonexistent_dir", "output_dir": "/tmp/test"},
            "sensor": {"bands": {}},
            "flight": {"altitude_m": 25.0},
            "crs": {"epsg": 32632},
            "processing": {},
            "panel": {},
            "output": {},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_pipeline_for_date(
                cfg=cfg,
                date_str="20250506",
                steps=[1],
                output_dir=Path(tmpdir),
            )
            # Should have error because raw dir doesn't exist
            assert "error" in result

    def test_dry_run_does_not_execute(self):
        """Dry-run should return plan without executing any step."""
        from run_pipeline import run_pipeline_for_date

        cfg = {
            "paths": {"raw_images_dir": ".", "output_dir": "/tmp/test"},
            "sensor": {},
            "flight": {"altitude_m": 25.0},
            "crs": {"epsg": 32632},
            "processing": {},
            "panel": {},
            "output": {},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a fake raw dir
            raw_dir = Path(tmpdir) / "data" / "raw_images" / "2025-05-06"
            raw_dir.mkdir(parents=True)
            cfg["paths"]["raw_images_dir"] = str(Path(tmpdir) / "data" / "raw_images")

            result = run_pipeline_for_date(
                cfg=cfg,
                date_str="20250506",
                steps=[1, 2, 3],
                output_dir=Path(tmpdir) / "output",
                dry_run=True,
            )
            assert result.get("dry_run") is True

    def test_step_dependency_skip(self):
        """Running step 4 without 3 should return a dependency error."""
        from run_pipeline import run_pipeline_for_date

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir) / "data" / "raw_images" / "2025-05-06"
            raw_dir.mkdir(parents=True)

            cfg = {
                "paths": {
                    "raw_images_dir": str(Path(tmpdir) / "data" / "raw_images"),
                    "output_dir": str(tmpdir),
                },
                "sensor": {},
                "flight": {},
                "crs": {"epsg": 32632},
                "processing": {},
                "panel": {},
                "output": {},
            }

            result = run_pipeline_for_date(
                cfg=cfg,
                date_str="20250506",
                steps=[4],  # no step 3 → should fail
                output_dir=Path(tmpdir),
            )
            assert "error" in result


# =====================================================================
# Section 8: Multi-Date Batch
# =====================================================================


class TestMultiDateBatch:
    """Verify multi-date batch execution in main()."""

    def test_multi_date_dry_run(self):
        """Multi-date dry-run should succeed without real data."""
        from run_pipeline import main

        with tempfile.TemporaryDirectory() as tmpdir:
            import yaml

            cfg = {
                "paths": {
                    "raw_images_dir": str(Path(tmpdir) / "data" / "raw_images"),
                    "output_dir": str(tmpdir),
                    "shapefile": "dummy",
                    "panel_before_dir": "dummy",
                    "panel_after_dir": "dummy",
                    "panel_albedo_csv": "dummy",
                    "indice_list_csv": "dummy",
                },
                "sensor": {
                    "bands": {"Green": 560, "Red": 650, "RedEdge": 730, "NIR": 860},
                    "image_width_px": 2592, "image_height_px": 1944,
                    "pixel_size_um": 2.0, "focal_length_mm": 4.34,
                    "focal_length_px": 2170, "bit_depth": 16, "black_level": 3200,
                },
                "flight": {"altitude_m": 25.0, "gsd_cm_per_px": 1.15},
                "crs": {"epsg": 32632},
                "processing": {},
                "panel": {"band_wavelength_ranges": {}, "calibration_timing": "average"},
                "output": {"csv_prefix": "results", "gpkg_prefix": "results",
                           "vegetation_indices": ["NDVI"]},
            }

            cfg_path = Path(tmpdir) / "config.yaml"
            cfg_path.write_text(yaml.dump(cfg), encoding="utf-8")

            # Create raw dirs for both dates
            for date_folder in ["2025-05-06", "2025-05-10"]:
                (Path(tmpdir) / "data" / "raw_images" / date_folder).mkdir(
                    parents=True, exist_ok=True,
                )

            rc = main([
                "--config", str(cfg_path),
                "--date", "20250506,20250510",
                "--dry-run",
                "--output", str(Path(tmpdir) / "output"),
            ])
            assert rc == 0
