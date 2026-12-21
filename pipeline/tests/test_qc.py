"""
tests/test_qc.py
==================
Unit tests for Step 7: Quality Control (image-level + plot-level + visualizer).

Covers:
- Image QC: flag constants, thresholds, single + batch evaluation, summary
- Plot QC: flag constants, thresholds, single + batch evaluation, outlier detection, summary
- Visualizer: figure generation without crashing (smoke tests)
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.qc.image_qc import (
    ALL_IMAGE_FLAGS,
    FLAG_ALIGN,
    FLAG_DLS,
    FLAG_REFLECTANCE,
    FLAG_RTK,
    FLAG_SURVEY,
    FLAG_VZA,
    ImageQCResult,
    ImageQCThresholds,
    build_image_qc_summary,
    evaluate_all_captures,
    evaluate_image_qc,
)
from pipeline.qc.plot_qc import (
    ALL_PLOT_FLAGS,
    FLAG_HIGH_VZA,
    FLAG_LOW_COVERAGE,
    FLAG_LOW_PIXEL,
    FLAG_OUTLIER_VI,
    PlotQCResult,
    PlotQCThresholds,
    _check_outlier,
    build_plot_qc_summary,
    evaluate_all_plots,
    evaluate_plot_qc,
)
from pipeline.qc.visualizer import (
    plot_ndvi_heatmap,
    plot_qc_problem_map,
    plot_qc_summary_dashboard,
    plot_reflectance_quality,
)


# ===================================================================
# Section 1: Image QC — Flag Constants & Thresholds
# ===================================================================


class TestImageQCConstants:
    """Test image-level QC flag constants."""

    def test_all_image_flags_count(self):
        assert len(ALL_IMAGE_FLAGS) == 6

    def test_flag_names_unique(self):
        assert len(set(ALL_IMAGE_FLAGS)) == len(ALL_IMAGE_FLAGS)

    def test_flag_names_start_with_flag(self):
        for name in ALL_IMAGE_FLAGS:
            assert name.startswith("FLAG_"), f"{name} does not start with FLAG_"

    def test_individual_flags_in_all(self):
        expected = {FLAG_RTK, FLAG_SURVEY, FLAG_VZA, FLAG_ALIGN,
                    FLAG_REFLECTANCE, FLAG_DLS}
        assert set(ALL_IMAGE_FLAGS) == expected


class TestImageQCThresholds:
    """Test ImageQCThresholds dataclass."""

    def test_default_values(self):
        t = ImageQCThresholds()
        assert t.rtk_flag_required == 50
        assert t.vza_max_deg == 10.0
        assert t.band_align_nmi_min == 0.85

    def test_frozen(self):
        t = ImageQCThresholds()
        with pytest.raises(AttributeError):
            t.rtk_flag_required = 99  # type: ignore

    def test_custom_values(self):
        t = ImageQCThresholds(vza_max_deg=5.0, band_align_nmi_min=0.90)
        assert t.vza_max_deg == 5.0
        assert t.band_align_nmi_min == 0.90


# ===================================================================
# Section 2: Image QC — Single Capture Evaluation
# ===================================================================


class TestEvaluateImageQC:
    """Test evaluate_image_qc() for individual captures."""

    def test_good_capture_no_flags(self):
        row = {
            "capture_uuid": "CAP001",
            "capture_idx": 1,
            "RtkFlag": 50,
            "SurveyingMode": 1,
            "VZA_deg": 2.5,
            "band_align_nmi": 0.95,
            "reflectance_outlier_frac": 0.01,
            "dls_irradiance": 1.5,
        }
        result = evaluate_image_qc(row)
        assert result.passed
        assert result.n_flags == 0
        assert result.capture_uuid == "CAP001"
        assert result.capture_idx == 1

    def test_bad_rtk_flag(self):
        row = {"capture_uuid": "CAP002", "RtkFlag": 16}
        result = evaluate_image_qc(row)
        assert FLAG_RTK in result.flags
        assert "RtkFlag=16" in result.details[FLAG_RTK]

    def test_bad_survey_mode(self):
        row = {"capture_uuid": "CAP003", "SurveyingMode": 0}
        result = evaluate_image_qc(row)
        assert FLAG_SURVEY in result.flags

    def test_high_vza_flag(self):
        row = {"capture_uuid": "CAP004", "VZA_deg": 15.0}
        result = evaluate_image_qc(row)
        assert FLAG_VZA in result.flags
        assert "15.00°" in result.details[FLAG_VZA]

    def test_low_nmi_flag(self):
        row = {"capture_uuid": "CAP005", "band_align_nmi": 0.50}
        result = evaluate_image_qc(row)
        assert FLAG_ALIGN in result.flags

    def test_high_reflectance_outlier_flag(self):
        row = {"capture_uuid": "CAP006", "reflectance_outlier_frac": 0.10}
        result = evaluate_image_qc(row)
        assert FLAG_REFLECTANCE in result.flags

    def test_low_dls_flag(self):
        row = {"capture_uuid": "CAP007", "dls_irradiance": 0.0001}
        result = evaluate_image_qc(row)
        assert FLAG_DLS in result.flags

    def test_multiple_flags(self):
        row = {
            "capture_uuid": "CAP008",
            "RtkFlag": 0,
            "VZA_deg": 45.0,
            "dls_irradiance": 0.0,
        }
        result = evaluate_image_qc(row)
        assert not result.passed
        assert FLAG_RTK in result.flags
        assert FLAG_VZA in result.flags
        assert FLAG_DLS in result.flags
        assert result.n_flags == 3

    def test_missing_fields_no_flag(self):
        """Missing metadata fields should not trigger flags."""
        row = {"capture_uuid": "CAP009"}
        result = evaluate_image_qc(row)
        assert result.passed

    def test_invalid_type_triggers_flag(self):
        """Non-numeric values should trigger flags."""
        row = {"capture_uuid": "CAP010", "RtkFlag": "invalid"}
        result = evaluate_image_qc(row)
        assert FLAG_RTK in result.flags

    def test_custom_thresholds(self):
        row = {"capture_uuid": "CAP011", "VZA_deg": 6.0}
        # Default threshold 10.0 → no flag
        r1 = evaluate_image_qc(row, ImageQCThresholds())
        assert r1.passed
        # Custom threshold 5.0 → flag
        r2 = evaluate_image_qc(row, ImageQCThresholds(vza_max_deg=5.0))
        assert FLAG_VZA in r2.flags

    def test_capture_uuid_fallback(self):
        """Should accept CaptureUUID key format."""
        row = {"CaptureUUID": "UUID123"}
        result = evaluate_image_qc(row)
        assert result.capture_uuid == "UUID123"

    def test_boundary_vza_exact_threshold(self):
        """VZA exactly at threshold should pass (only > triggers)."""
        row = {"capture_uuid": "BOUNDARY", "VZA_deg": 10.0}
        result = evaluate_image_qc(row)
        assert FLAG_VZA not in result.flags

    def test_boundary_nmi_exact_threshold(self):
        """NMI exactly at threshold should pass (only < triggers)."""
        row = {"capture_uuid": "BOUNDARY", "band_align_nmi": 0.85}
        result = evaluate_image_qc(row)
        assert FLAG_ALIGN not in result.flags


# ===================================================================
# Section 3: Image QC — Batch & Summary
# ===================================================================


class TestEvaluateAllCaptures:
    """Test batch image QC evaluation."""

    @pytest.fixture()
    def sample_capture_df(self):
        return pd.DataFrame([
            {"capture_uuid": "C1", "capture_idx": 1, "RtkFlag": 50,
             "VZA_deg": 2.0, "band_align_nmi": 0.95},
            {"capture_uuid": "C2", "capture_idx": 2, "RtkFlag": 16,
             "VZA_deg": 3.0, "band_align_nmi": 0.90},
            {"capture_uuid": "C3", "capture_idx": 3, "RtkFlag": 50,
             "VZA_deg": 45.0, "band_align_nmi": 0.50},
        ])

    def test_batch_count(self, sample_capture_df):
        results = evaluate_all_captures(sample_capture_df)
        assert len(results) == 3

    def test_batch_flags(self, sample_capture_df):
        results = evaluate_all_captures(sample_capture_df)
        # C1: pass, C2: RTK fail, C3: VZA + ALIGN fail
        assert results[0].passed
        assert not results[1].passed
        assert not results[2].passed

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["capture_uuid", "RtkFlag"])
        results = evaluate_all_captures(df)
        assert len(results) == 0


class TestBuildImageQCSummary:
    """Test image QC summary DataFrame construction."""

    def test_summary_columns(self):
        results = [
            ImageQCResult(
                capture_uuid="C1", capture_idx=1,
                flags=[FLAG_RTK], details={FLAG_RTK: "bad"}
            ),
            ImageQCResult(
                capture_uuid="C2", capture_idx=2,
                flags=[], details={}
            ),
        ]
        df = build_image_qc_summary(results)
        assert "capture_uuid" in df.columns
        assert "passed" in df.columns
        assert "n_flags" in df.columns
        assert "FLAG_RTK" in df.columns
        assert "flag_details" in df.columns
        assert len(df) == 2

    def test_summary_values(self):
        results = [
            ImageQCResult(
                capture_uuid="C1", capture_idx=1,
                flags=[FLAG_RTK, FLAG_VZA],
                details={FLAG_RTK: "r", FLAG_VZA: "v"},
            ),
        ]
        df = build_image_qc_summary(results)
        assert df.iloc[0]["n_flags"] == 2
        assert not df.iloc[0]["passed"]
        assert df.iloc[0]["FLAG_RTK"]
        assert df.iloc[0]["FLAG_VZA"]
        assert not df.iloc[0]["FLAG_ALIGN"]

    def test_empty_results(self):
        df = build_image_qc_summary([])
        assert len(df) == 0


# ===================================================================
# Section 4: Plot QC — Constants & Thresholds
# ===================================================================


class TestPlotQCConstants:
    """Test plot-level QC flag constants."""

    def test_all_plot_flags_count(self):
        assert len(ALL_PLOT_FLAGS) == 4

    def test_flag_names_unique(self):
        assert len(set(ALL_PLOT_FLAGS)) == len(ALL_PLOT_FLAGS)


class TestPlotQCThresholds:
    """Test PlotQCThresholds dataclass."""

    def test_default_values(self):
        t = PlotQCThresholds()
        assert t.min_vegetation_coverage == 0.30
        assert t.min_vegetation_pixels == 100
        assert t.max_view_zenith_deg == 8.0
        assert t.vi_outlier_method == "iqr"

    def test_frozen(self):
        t = PlotQCThresholds()
        with pytest.raises(AttributeError):
            t.min_vegetation_pixels = 0  # type: ignore


# ===================================================================
# Section 5: Plot QC — Single Plot Evaluation
# ===================================================================


class TestEvaluatePlotQC:
    """Test evaluate_plot_qc() for individual plots."""

    def test_good_plot_no_flags(self):
        row = {
            "plot_id": "P001",
            "vegetation_coverage": 0.80,
            "n_vegetation_pixels": 500,
            "view_zenith_deg": 3.0,
            "NDVI_mean": 0.65,
        }
        result = evaluate_plot_qc(row)
        assert result.passed
        assert result.plot_id == "P001"

    def test_low_coverage_flag(self):
        row = {"plot_id": "P002", "vegetation_coverage": 0.10}
        result = evaluate_plot_qc(row)
        assert FLAG_LOW_COVERAGE in result.flags

    def test_low_pixel_flag(self):
        row = {"plot_id": "P003", "n_vegetation_pixels": 50}
        result = evaluate_plot_qc(row)
        assert FLAG_LOW_PIXEL in result.flags

    def test_high_vza_flag(self):
        row = {"plot_id": "P004", "view_zenith_deg": 12.0}
        result = evaluate_plot_qc(row)
        assert FLAG_HIGH_VZA in result.flags

    def test_multiple_flags(self):
        row = {
            "plot_id": "P005",
            "vegetation_coverage": 0.05,
            "n_vegetation_pixels": 10,
            "view_zenith_deg": 15.0,
        }
        result = evaluate_plot_qc(row)
        assert not result.passed
        assert result.n_flags == 3

    def test_missing_fields_no_flag(self):
        row = {"plot_id": "P006"}
        result = evaluate_plot_qc(row)
        assert result.passed

    def test_boundary_coverage_exact_threshold(self):
        """Coverage exactly at threshold should pass."""
        row = {"plot_id": "B1", "vegetation_coverage": 0.30}
        result = evaluate_plot_qc(row)
        assert FLAG_LOW_COVERAGE not in result.flags

    def test_boundary_pixels_exact_threshold(self):
        """Pixels exactly at threshold should pass."""
        row = {"plot_id": "B2", "n_vegetation_pixels": 100}
        result = evaluate_plot_qc(row)
        assert FLAG_LOW_PIXEL not in result.flags


# ===================================================================
# Section 6: Outlier Detection
# ===================================================================


class TestOutlierDetection:
    """Test _check_outlier() helper function."""

    def test_iqr_normal_no_outlier(self):
        population = [0.5, 0.55, 0.60, 0.65, 0.70, 0.50, 0.62]
        assert not _check_outlier(0.60, population, method="iqr")

    def test_iqr_extreme_outlier(self):
        population = [0.5, 0.55, 0.60, 0.65, 0.70, 0.50, 0.62]
        assert _check_outlier(2.0, population, method="iqr")

    def test_iqr_low_outlier(self):
        population = [0.5, 0.55, 0.60, 0.65, 0.70, 0.50, 0.62]
        assert _check_outlier(-1.0, population, method="iqr")

    def test_zscore_normal_no_outlier(self):
        population = [0.5, 0.55, 0.60, 0.65, 0.70, 0.50, 0.62]
        assert not _check_outlier(0.60, population, method="zscore")

    def test_zscore_extreme_outlier(self):
        population = [0.5, 0.55, 0.60, 0.65, 0.70, 0.50, 0.62]
        assert _check_outlier(5.0, population, method="zscore")

    def test_too_few_samples(self):
        """With < 3 samples, no outlier detection."""
        assert not _check_outlier(100.0, [0.5, 0.6], method="iqr")

    def test_nan_in_population(self):
        """NaN values in population should be excluded."""
        population = [0.5, 0.55, float("nan"), 0.60, 0.65, 0.70]
        assert not _check_outlier(0.60, population, method="iqr")

    def test_zero_std_no_outlier(self):
        """All same values → std=0, zscore method returns False."""
        population = [0.5, 0.5, 0.5, 0.5]
        assert not _check_outlier(0.5, population, method="zscore")

    def test_unknown_method(self):
        """Unknown method should return False (not crash)."""
        assert not _check_outlier(100.0, [0.5, 0.6, 0.7], method="unknown")


class TestPlotQCOutlierIntegration:
    """Test outlier flag through evaluate_plot_qc."""

    def test_outlier_vi_flagged(self):
        row = {
            "plot_id": "P_OUT",
            "NDVI_mean": 2.0,  # extreme outlier
            "vegetation_coverage": 0.80,
            "n_vegetation_pixels": 500,
        }
        population = {"NDVI": [0.5, 0.55, 0.60, 0.65, 0.70, 0.55, 0.60]}
        result = evaluate_plot_qc(row, all_plot_vi_values=population)
        assert FLAG_OUTLIER_VI in result.flags
        assert "NDVI" in result.details[FLAG_OUTLIER_VI]

    def test_no_outlier_when_normal(self):
        row = {
            "plot_id": "P_NORM",
            "NDVI_mean": 0.60,
            "vegetation_coverage": 0.80,
            "n_vegetation_pixels": 500,
        }
        population = {"NDVI": [0.5, 0.55, 0.60, 0.65, 0.70, 0.55, 0.60]}
        result = evaluate_plot_qc(row, all_plot_vi_values=population)
        assert FLAG_OUTLIER_VI not in result.flags

    def test_no_outlier_without_population(self):
        """Without population data, outlier check is skipped."""
        row = {"plot_id": "P_NO_POP", "NDVI_mean": 99.0}
        result = evaluate_plot_qc(row)
        assert FLAG_OUTLIER_VI not in result.flags


# ===================================================================
# Section 7: Plot QC — Batch & Summary
# ===================================================================


class TestEvaluateAllPlots:
    """Test batch plot QC evaluation."""

    @pytest.fixture()
    def sample_plot_df(self):
        return pd.DataFrame([
            {"plot_id": "P1", "vegetation_coverage": 0.80,
             "n_vegetation_pixels": 500, "NDVI_mean": 0.60},
            {"plot_id": "P2", "vegetation_coverage": 0.10,
             "n_vegetation_pixels": 30, "NDVI_mean": 0.55},
            {"plot_id": "P3", "vegetation_coverage": 0.90,
             "n_vegetation_pixels": 800, "NDVI_mean": 0.65},
        ])

    def test_batch_count(self, sample_plot_df):
        results = evaluate_all_plots(sample_plot_df)
        assert len(results) == 3

    def test_batch_identifies_flags(self, sample_plot_df):
        results = evaluate_all_plots(sample_plot_df)
        # P1: pass, P2: low coverage + low pixel, P3: pass
        assert results[0].passed
        assert not results[1].passed
        assert results[2].passed

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["plot_id", "vegetation_coverage"])
        results = evaluate_all_plots(df)
        assert len(results) == 0


class TestBuildPlotQCSummary:
    """Test plot QC summary DataFrame construction."""

    def test_summary_columns(self):
        results = [
            PlotQCResult(
                plot_id="P1",
                flags=[FLAG_LOW_COVERAGE],
                details={FLAG_LOW_COVERAGE: "low"},
            ),
        ]
        df = build_plot_qc_summary(results)
        assert "plot_id" in df.columns
        assert "passed" in df.columns
        assert "FLAG_LOW_COVERAGE" in df.columns
        assert "FLAG_LOW_PIXEL" in df.columns
        assert len(df) == 1

    def test_summary_values(self):
        results = [
            PlotQCResult(
                plot_id="P1",
                flags=[FLAG_LOW_COVERAGE, FLAG_LOW_PIXEL],
                details={FLAG_LOW_COVERAGE: "c", FLAG_LOW_PIXEL: "p"},
            ),
            PlotQCResult(plot_id="P2"),
        ]
        df = build_plot_qc_summary(results)
        row1 = df[df["plot_id"] == "P1"].iloc[0]
        row2 = df[df["plot_id"] == "P2"].iloc[0]
        assert not row1["passed"]
        assert row1["n_flags"] == 2
        assert row1["FLAG_LOW_COVERAGE"]
        assert row2["passed"]
        assert row2["n_flags"] == 0

    def test_empty_results(self):
        df = build_plot_qc_summary([])
        assert len(df) == 0


# ===================================================================
# Section 8: Visualizer — Smoke Tests
# ===================================================================


class TestVisualizerSmoke:
    """Smoke tests for visualizer functions (no crash)."""

    @pytest.fixture()
    def sample_plot_df(self):
        """Simple DataFrame with band + VI means for 5 plots."""
        rng = np.random.RandomState(42)
        n = 5
        return pd.DataFrame({
            "plot_id": [f"P{i+1:03d}" for i in range(n)],
            "centroid_x": rng.uniform(500000, 500050, n),
            "centroid_y": rng.uniform(5000000, 5000050, n),
            "NDVI_mean": rng.uniform(0.4, 0.8, n),
            "Green_mean": rng.uniform(0.05, 0.10, n),
            "Red_mean": rng.uniform(0.03, 0.08, n),
            "RedEdge_mean": rng.uniform(0.15, 0.25, n),
            "NIR_mean": rng.uniform(0.30, 0.50, n),
            "Green_std": rng.uniform(0.005, 0.01, n),
            "Red_std": rng.uniform(0.005, 0.01, n),
            "RedEdge_std": rng.uniform(0.005, 0.01, n),
            "NIR_std": rng.uniform(0.005, 0.01, n),
            "vegetation_coverage": rng.uniform(0.5, 0.9, n),
            "n_vegetation_pixels": rng.randint(200, 800, n),
        })

    @pytest.fixture()
    def sample_qc_summary(self):
        return pd.DataFrame({
            "plot_id": ["P001", "P002", "P003", "P004", "P005"],
            "passed": [True, False, True, True, False],
            "n_flags": [0, 2, 0, 0, 1],
            "FLAG_LOW_COVERAGE": [False, True, False, False, False],
            "FLAG_LOW_PIXEL": [False, True, False, False, False],
            "FLAG_HIGH_VZA": [False, False, False, False, True],
            "FLAG_OUTLIER_VI": [False, False, False, False, False],
        })

    @pytest.fixture()
    def sample_image_qc_summary(self):
        return pd.DataFrame({
            "capture_uuid": ["C1", "C2", "C3"],
            "capture_idx": [1, 2, 3],
            "passed": [True, False, True],
            "n_flags": [0, 1, 0],
            "FLAG_RTK": [False, True, False],
            "FLAG_SURVEY": [False, False, False],
            "FLAG_VZA": [False, False, False],
            "FLAG_ALIGN": [False, False, False],
            "FLAG_REFLECTANCE": [False, False, False],
            "FLAG_DLS": [False, False, False],
        })

    def test_ndvi_heatmap_no_crash(self, sample_plot_df, tmp_path):
        path = plot_ndvi_heatmap(sample_plot_df, out_dir=tmp_path)
        assert path is not None
        assert path.exists()

    def test_ndvi_heatmap_no_outdir(self, sample_plot_df):
        """Should not crash when out_dir is None."""
        path = plot_ndvi_heatmap(sample_plot_df, out_dir=None)
        assert path is None

    def test_qc_problem_map_no_crash(
        self, sample_plot_df, sample_qc_summary, tmp_path
    ):
        path = plot_qc_problem_map(
            sample_plot_df, sample_qc_summary, out_dir=tmp_path,
        )
        assert path is not None
        assert path.exists()

    def test_reflectance_quality_no_crash(self, sample_plot_df, tmp_path):
        path = plot_reflectance_quality(
            sample_plot_df, n_samples=3, out_dir=tmp_path,
        )
        assert path is not None
        assert path.exists()

    def test_reflectance_quality_empty_bands(self, tmp_path):
        """DataFrame without band columns should return None."""
        df = pd.DataFrame({"plot_id": ["P1"]})
        path = plot_reflectance_quality(df, out_dir=tmp_path)
        assert path is None

    def test_qc_summary_dashboard_both(
        self, sample_image_qc_summary, sample_qc_summary, tmp_path
    ):
        path = plot_qc_summary_dashboard(
            image_qc_df=sample_image_qc_summary,
            plot_qc_df=sample_qc_summary,
            out_dir=tmp_path,
        )
        assert path is not None
        assert path.exists()

    def test_qc_summary_dashboard_image_only(
        self, sample_image_qc_summary, tmp_path
    ):
        path = plot_qc_summary_dashboard(
            image_qc_df=sample_image_qc_summary,
            out_dir=tmp_path,
            filename="img_only.png",
        )
        assert path is not None

    def test_qc_summary_dashboard_plot_only(
        self, sample_qc_summary, tmp_path
    ):
        path = plot_qc_summary_dashboard(
            plot_qc_df=sample_qc_summary,
            out_dir=tmp_path,
            filename="plot_only.png",
        )
        assert path is not None

    def test_qc_summary_dashboard_none(self, tmp_path):
        """No data → returns None."""
        path = plot_qc_summary_dashboard(out_dir=tmp_path)
        assert path is None


# ===================================================================
# Section 9: ImageQCResult Properties
# ===================================================================


class TestImageQCResult:
    """Test ImageQCResult dataclass properties."""

    def test_passed_when_empty(self):
        r = ImageQCResult(capture_uuid="X")
        assert r.passed
        assert r.n_flags == 0

    def test_not_passed_with_flags(self):
        r = ImageQCResult(capture_uuid="X", flags=[FLAG_RTK])
        assert not r.passed
        assert r.n_flags == 1


class TestPlotQCResult:
    """Test PlotQCResult dataclass properties."""

    def test_passed_when_empty(self):
        r = PlotQCResult(plot_id="P1")
        assert r.passed
        assert r.n_flags == 0

    def test_not_passed_with_flags(self):
        r = PlotQCResult(plot_id="P1", flags=[FLAG_LOW_COVERAGE, FLAG_LOW_PIXEL])
        assert not r.passed
        assert r.n_flags == 2


# ===================================================================
# Section 10: Integration — Full Pipeline Smoke Test
# ===================================================================


class TestQCPipelineIntegration:
    """Full QC pipeline: generate synthetic data → evaluate → summarize → visualize."""

    def test_full_pipeline(self, tmp_path):
        """End-to-end QC pipeline with synthetic data."""
        rng = np.random.RandomState(42)
        n_captures = 10
        n_plots = 8

        # --- Image QC ---
        capture_df = pd.DataFrame({
            "capture_uuid": [f"CAP{i:03d}" for i in range(n_captures)],
            "capture_idx": list(range(1, n_captures + 1)),
            "RtkFlag": [50] * 8 + [16, 50],
            "SurveyingMode": [1] * n_captures,
            "view_zenith_deg": rng.uniform(0, 12, n_captures),
            "band_align_nmi": rng.uniform(0.70, 0.99, n_captures),
            "reflectance_outlier_frac": rng.uniform(0, 0.08, n_captures),
            "dls_irradiance": rng.uniform(0.5, 2.0, n_captures),
        })

        image_results = evaluate_all_captures(capture_df)
        image_summary = build_image_qc_summary(image_results)
        assert len(image_summary) == n_captures
        assert "passed" in image_summary.columns

        # --- Plot QC ---
        plot_df = pd.DataFrame({
            "plot_id": [f"P{i:03d}" for i in range(n_plots)],
            "vegetation_coverage": [0.8, 0.1, 0.9, 0.7, 0.85, 0.05, 0.75, 0.90],
            "n_vegetation_pixels": [500, 30, 800, 450, 600, 10, 400, 700],
            "view_zenith_deg": rng.uniform(1, 5, n_plots),
            "NDVI_mean": [0.6, 0.55, 0.65, 0.60, 0.62, 0.58, 0.61, 2.5],
            "centroid_x": rng.uniform(500000, 500050, n_plots),
            "centroid_y": rng.uniform(5000000, 5000050, n_plots),
            "Green_mean": rng.uniform(0.05, 0.10, n_plots),
            "Red_mean": rng.uniform(0.03, 0.08, n_plots),
            "RedEdge_mean": rng.uniform(0.15, 0.25, n_plots),
            "NIR_mean": rng.uniform(0.30, 0.50, n_plots),
            "Green_std": rng.uniform(0.005, 0.01, n_plots),
            "Red_std": rng.uniform(0.005, 0.01, n_plots),
            "RedEdge_std": rng.uniform(0.005, 0.01, n_plots),
            "NIR_std": rng.uniform(0.005, 0.01, n_plots),
        })

        plot_results = evaluate_all_plots(plot_df)
        plot_summary = build_plot_qc_summary(plot_results)
        assert len(plot_summary) == n_plots

        # At least some flags should be raised (P001 low cov, P005 low pix)
        n_flagged = sum(1 for r in plot_results if not r.passed)
        assert n_flagged >= 2

        # --- Visualisation ---
        plot_ndvi_heatmap(plot_df, out_dir=tmp_path)
        plot_qc_problem_map(plot_df, plot_summary, out_dir=tmp_path)
        plot_reflectance_quality(plot_df, n_samples=4, out_dir=tmp_path)
        plot_qc_summary_dashboard(
            image_qc_df=image_summary,
            plot_qc_df=plot_summary,
            out_dir=tmp_path,
        )

        # Check output files
        assert (tmp_path / "qc_ndvi_heatmap.png").exists()
        assert (tmp_path / "qc_problem_map.png").exists()
        assert (tmp_path / "qc_reflectance_quality.png").exists()
        assert (tmp_path / "qc_summary_dashboard.png").exists()

        # Save CSV outputs
        image_summary.to_csv(tmp_path / "image_qc_summary.csv", index=False)
        plot_summary.to_csv(tmp_path / "plot_qc_summary.csv", index=False)
        assert (tmp_path / "image_qc_summary.csv").exists()
        assert (tmp_path / "plot_qc_summary.csv").exists()
