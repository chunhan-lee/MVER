"""
tests/test_report_builder.py
==============================
Unit and integration tests for the quality report module (Step 11.4).
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest


# =====================================================================
# Fixtures
# =====================================================================


@pytest.fixture
def report_module():
    """Deferred import of report builder."""
    from pipeline.report.report_builder import (
        ReportData,
        collect_report_data,
        generate_quality_report,
        _collect_figure_paths,
        _compute_pass_rate,
        _build_vi_summary,
        _embed_figure,
        _format_figure_caption,
        _render_html,
        _esc,
        _export_pdf,
    )
    return {
        "ReportData": ReportData,
        "collect_report_data": collect_report_data,
        "generate_quality_report": generate_quality_report,
        "_collect_figure_paths": _collect_figure_paths,
        "_compute_pass_rate": _compute_pass_rate,
        "_build_vi_summary": _build_vi_summary,
        "_embed_figure": _embed_figure,
        "_format_figure_caption": _format_figure_caption,
        "_render_html": _render_html,
        "_esc": _esc,
        "_export_pdf": _export_pdf,
    }


@pytest.fixture
def sample_report_data(report_module):
    """Create a minimal ReportData for testing."""
    ReportData = report_module["ReportData"]
    return ReportData(
        flight_date="20250506",
        generation_time="2026-03-01T12:00:00",
        n_captures=89,
        n_retained=81,
        n_plots=80,
        n_vis=35,
        pipeline_duration_s=201.5,
        step_timings=(
            {"name": "metadata", "status": "completed", "duration_s": 1.2, "details": {"n_captures": 89}},
            {"name": "calibration", "status": "completed", "duration_s": 45.3, "details": {}},
            {"name": "geolocation", "status": "completed", "duration_s": 5.0, "details": {}},
        ),
        qc_pass_rate_image=0.91,
        qc_pass_rate_plot=0.95,
        vi_summary={
            "NDVI": {"mean": 0.65, "std": 0.12, "min": 0.3, "max": 0.92},
            "GNDVI": {"mean": 0.55, "std": 0.10, "min": 0.2, "max": 0.78},
        },
        figure_paths={},
        config_snapshot={"flight.altitude_m": 25, "sensor.bands.Green": 560},
        environment={"python_version": "3.10.0", "numpy_version": "1.24.0"},
        warnings=("3 captures excluded by VZA filter",),
        errors=(),
    )


@pytest.fixture
def results_dir_with_figures(tmp_path):
    """Create a temporary results directory with dummy figures and CSVs."""
    results = tmp_path / "20250506"
    results.mkdir()

    # figures/
    fig_dir = results / "figures"
    fig_dir.mkdir()
    # Create a minimal 1x1 PNG (smallest valid PNG: 67 bytes)
    _write_tiny_png(fig_dir / "footprint_map.png")
    _write_tiny_png(fig_dir / "vza_histogram.png")
    _write_tiny_png(fig_dir / "reflectance_boxplot.png")
    _write_tiny_png(fig_dir / "ndvi_spatial_map.png")

    # qc_figures/
    qc_dir = results / "qc_figures"
    qc_dir.mkdir()
    _write_tiny_png(qc_dir / "qc_ndvi_heatmap.png")
    _write_tiny_png(qc_dir / "qc_summary_dashboard.png")

    # CSV files
    _write_image_qc_csv(results / "image_qc_summary.csv")
    _write_plot_qc_csv(results / "plot_qc_summary.csv")
    _write_output_d_csv(results / "output_d_20250506.csv")

    return results


def _write_tiny_png(path: Path) -> None:
    """Write a minimal valid 1x1 red PNG file."""
    import struct
    import zlib

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        c = chunk_type + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    raw_data = b"\x00\xff\x00\x00"  # filter byte + RGB
    idat = _chunk(b"IDAT", zlib.compress(raw_data))
    iend = _chunk(b"IEND", b"")
    path.write_bytes(sig + ihdr + idat + iend)


def _write_image_qc_csv(path: Path) -> None:
    df = pd.DataFrame({
        "capture_idx": [f"{i:04d}" for i in range(1, 11)],
        "passed": [True]*8 + [False]*2,
        "n_flags": [0]*8 + [1, 2],
        "FLAG_RTK": [False]*9 + [True],
        "FLAG_VZA": [False]*8 + [True, True],
    })
    df.to_csv(path, index=False)


def _write_plot_qc_csv(path: Path) -> None:
    df = pd.DataFrame({
        "plot_id": [f"P{i:03d}" for i in range(1, 21)],
        "passed": [True]*18 + [False]*2,
        "n_flags": [0]*18 + [1, 1],
        "FLAG_LOW_COVERAGE": [False]*19 + [True],
        "FLAG_OUTLIER_VI": [False]*18 + [True, False],
    })
    df.to_csv(path, index=False)


def _write_output_d_csv(path: Path) -> None:
    rng = np.random.RandomState(42)
    n = 20
    df = pd.DataFrame({
        "plot_id": [f"P{i:03d}" for i in range(1, n+1)],
        "NDVI_weighted_mean": rng.uniform(0.4, 0.9, n),
        "GNDVI_weighted_mean": rng.uniform(0.3, 0.7, n),
        "NDRE_weighted_mean": rng.uniform(0.1, 0.5, n),
        "EVI2_weighted_mean": rng.uniform(0.2, 0.6, n),
    })
    df.to_csv(path, index=False)


# Mock run_log
class _MockRunLog:
    def __init__(self):
        self.total_duration_s = 201.5
        self.config_snapshot = {"flight.altitude_m": 25}
        self.environment = {"python_version": "3.10.0"}
        self.warnings = ["test warning"]
        self.errors = []
        self.steps = [_MockStep("metadata", "completed", 1.2, {"n_captures": 89})]


class _MockStep:
    def __init__(self, name, status, dur, details):
        self.step_name = name
        self.status = status
        self.duration_s = dur
        self.details = details


# =====================================================================
# Tests: ReportData dataclass
# =====================================================================


class TestReportData:
    """Tests for the ReportData frozen dataclass."""

    def test_creation_defaults(self, report_module):
        rd = report_module["ReportData"]()
        assert rd.flight_date == ""
        assert rd.n_captures == 0
        assert rd.n_vis == 35
        assert rd.qc_pass_rate_image == 0.0
        assert rd.vi_summary == {}
    def test_creation_with_values(self, sample_report_data):
        rd = sample_report_data
        assert rd.flight_date == "20250506"
        assert rd.n_captures == 89
        assert rd.n_retained == 81
        assert rd.n_plots == 80
        assert rd.pipeline_duration_s == 201.5
        assert len(rd.step_timings) == 3
        assert rd.qc_pass_rate_image == 0.91
        assert len(rd.warnings) == 1

    def test_frozen_immutable(self, sample_report_data):
        with pytest.raises(AttributeError):
            sample_report_data.n_captures = 100  # type: ignore[misc]

    def test_vi_summary_content(self, sample_report_data):
        assert "NDVI" in sample_report_data.vi_summary
        assert sample_report_data.vi_summary["NDVI"]["mean"] == 0.65


# =====================================================================
# Tests: Helper functions
# =====================================================================


class TestHelpers:
    """Tests for private helper functions."""

    def test_esc_basic(self, report_module):
        esc = report_module["_esc"]
        assert esc("<script>") == "&lt;script&gt;"
        assert esc('a="b"') == 'a=&quot;b&quot;'
        assert esc("a & b") == "a &amp; b"

    def test_compute_pass_rate_with_passed_column(self, report_module):
        fn = report_module["_compute_pass_rate"]
        df = pd.DataFrame({"passed": [True, True, False, True]})
        assert fn(df) == pytest.approx(0.75)

    def test_compute_pass_rate_with_n_flags(self, report_module):
        fn = report_module["_compute_pass_rate"]
        df = pd.DataFrame({"n_flags": [0, 0, 1, 2]})
        assert fn(df) == pytest.approx(0.5)

    def test_compute_pass_rate_empty(self, report_module):
        fn = report_module["_compute_pass_rate"]
        assert fn(None) == 0.0
        assert fn(pd.DataFrame()) == 0.0

    def test_embed_figure_valid_png(self, report_module, tmp_path):
        fn = report_module["_embed_figure"]
        png = tmp_path / "test.png"
        _write_tiny_png(png)
        result = fn(png)
        assert result.startswith("data:image/png;base64,")
        assert len(result) > 30

    def test_embed_figure_missing_file(self, report_module, tmp_path):
        fn = report_module["_embed_figure"]
        assert fn(tmp_path / "nonexistent.png") == ""

    def test_format_figure_caption_ndvi(self, report_module):
        fn = report_module["_format_figure_caption"]
        assert fn("ndvi_spatial_map") == (
            "NDVI (Normalized Difference Vegetation Index) Spatial Map"
        )

    def test_format_figure_caption_dls(self, report_module):
        fn = report_module["_format_figure_caption"]
        assert fn("dls_irradiance") == "DLS (Downwelling Light Sensor) Irradiance"

    def test_format_figure_caption_qc(self, report_module):
        fn = report_module["_format_figure_caption"]
        assert fn("qc_summary_dashboard") == "QC Summary Dashboard"

    def test_format_figure_caption_plain(self, report_module):
        fn = report_module["_format_figure_caption"]
        assert fn("calibration_pipeline") == "Calibration Pipeline"

    def test_format_figure_caption_dewarp(self, report_module):
        fn = report_module["_format_figure_caption"]
        assert fn("dewarp_displacement") == "Dewarp Displacement"

    def test_format_figure_caption_vignette(self, report_module):
        fn = report_module["_format_figure_caption"]
        assert fn("vignette_gain_maps") == "Vignette Gain Maps"


class TestCollectFigurePaths:
    """Tests for _collect_figure_paths."""

    def test_finds_figures_in_subdirs(self, report_module, results_dir_with_figures):
        fn = report_module["_collect_figure_paths"]
        paths = fn(results_dir_with_figures)
        assert "footprint_map" in paths
        assert "vza_histogram" in paths
        assert "qc_ndvi_heatmap" in paths
        assert len(paths) == 6  # 4 figures + 2 qc

    def test_empty_dir(self, report_module, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        assert report_module["_collect_figure_paths"](d) == {}


class TestBuildViSummary:
    """Tests for _build_vi_summary."""

    def test_reads_output_d(self, report_module, results_dir_with_figures):
        fn = report_module["_build_vi_summary"]
        summary = fn(results_dir_with_figures)
        assert "NDVI" in summary
        assert "mean" in summary["NDVI"]
        assert "std" in summary["NDVI"]
        assert "min" in summary["NDVI"]
        assert "max" in summary["NDVI"]

    def test_no_csv(self, report_module, tmp_path):
        d = tmp_path / "nocsv"
        d.mkdir()
        assert report_module["_build_vi_summary"](d) == {}


# =====================================================================
# Tests: collect_report_data
# =====================================================================


class TestCollectReportData:
    """Tests for collect_report_data."""

    def test_from_results_dir(self, report_module, results_dir_with_figures):
        fn = report_module["collect_report_data"]
        data = fn(results_dir=results_dir_with_figures)
        assert data.flight_date == "20250506"
        assert data.qc_pass_rate_image == pytest.approx(0.8)
        assert data.qc_pass_rate_plot == pytest.approx(0.9)
        assert len(data.figure_paths) == 6

    def test_with_run_log(self, report_module, results_dir_with_figures):
        fn = report_module["collect_report_data"]
        log = _MockRunLog()
        data = fn(results_dir=results_dir_with_figures, run_log=log)
        assert data.pipeline_duration_s == 201.5
        assert len(data.step_timings) == 1
        assert data.environment["python_version"] == "3.10.0"
        assert len(data.warnings) == 1

    def test_with_state(self, report_module, results_dir_with_figures):
        fn = report_module["collect_report_data"]
        state = {
            "metadata_df": pd.DataFrame({"x": range(89)}),
            "retained_metadata_df": pd.DataFrame({"x": range(81)}),
            "assignment_df": pd.DataFrame({"x": range(80)}),
        }
        data = fn(results_dir=results_dir_with_figures, state=state)
        assert data.n_captures == 89
        assert data.n_retained == 81
        assert data.n_plots == 80

    def test_empty_results_dir(self, report_module, tmp_path):
        d = tmp_path / "20250506"
        d.mkdir()
        data = report_module["collect_report_data"](results_dir=d)
        assert data.flight_date == "20250506"
        assert data.qc_pass_rate_image == 0.0


# =====================================================================
# Tests: HTML rendering
# =====================================================================


class TestRenderHtml:
    """Tests for HTML report rendering."""

    def test_contains_all_sections(self, report_module, sample_report_data):
        fn = report_module["_render_html"]
        html = fn(sample_report_data)

        # Check all 7 sections exist
        assert "1. Executive Summary" in html
        assert "2. Data Acquisition Overview" in html
        assert "3. Radiometric Calibration" in html
        assert "4. Geolocation" in html
        assert "5. Reflectance" in html
        assert "6. Quality Control" in html

    def test_contains_stats(self, report_module, sample_report_data):
        fn = report_module["_render_html"]
        html = fn(sample_report_data)
        assert "89" in html  # n_captures
        assert "81" in html  # n_retained
        assert "80" in html  # n_plots
        assert "201.5" in html  # duration

    def test_contains_vi_table(self, report_module, sample_report_data):
        fn = report_module["_render_html"]
        html = fn(sample_report_data)
        assert "NDVI" in html
        assert "GNDVI" in html
        assert "0.65" in html

    def test_contains_step_timings(self, report_module, sample_report_data):
        fn = report_module["_render_html"]
        html = fn(sample_report_data)
        assert "metadata" in html
        assert "calibration" in html

    def test_contains_warnings(self, report_module, sample_report_data):
        fn = report_module["_render_html"]
        html = fn(sample_report_data)
        assert "VZA filter" in html

    def test_contains_config_snapshot(self, report_module, sample_report_data):
        fn = report_module["_render_html"]
        html = fn(sample_report_data)
        assert "flight.altitude_m" in html

    def test_valid_html_structure(self, report_module, sample_report_data):
        fn = report_module["_render_html"]
        html = fn(sample_report_data)
        assert html.startswith("<!DOCTYPE html>")
        assert "</html>" in html
        assert "<body>" in html
        assert "</body>" in html

    def test_empty_data_renders(self, report_module):
        rd = report_module["ReportData"]()
        html = report_module["_render_html"](rd)
        assert "<!DOCTYPE html>" in html
        assert "Executive Summary" in html


# =====================================================================
# Tests: generate_quality_report
# =====================================================================


class TestGenerateQualityReport:
    """Tests for the main report generation function."""

    def test_creates_html_file(self, report_module, sample_report_data, tmp_path):
        fn = report_module["generate_quality_report"]
        out_dir = tmp_path / "output"
        path = fn(sample_report_data, out_dir)
        assert path.exists()
        assert path.suffix == ".html"
        assert path.name == "quality_report_20250506.html"
        content = path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content

    def test_creates_output_dir(self, report_module, sample_report_data, tmp_path):
        fn = report_module["generate_quality_report"]
        out_dir = tmp_path / "new" / "nested" / "dir"
        path = fn(sample_report_data, out_dir)
        assert path.exists()

    def test_html_contains_flight_date(self, report_module, sample_report_data, tmp_path):
        fn = report_module["generate_quality_report"]
        path = fn(sample_report_data, tmp_path)
        content = path.read_text(encoding="utf-8")
        assert "2025-05-06" in content

    def test_with_figures_embedded(self, report_module, results_dir_with_figures, tmp_path):
        collect = report_module["collect_report_data"]
        generate = report_module["generate_quality_report"]
        data = collect(results_dir=results_dir_with_figures)
        path = generate(data, tmp_path)
        content = path.read_text(encoding="utf-8")
        # Figures should be embedded as base64
        assert "data:image/png;base64," in content

    def test_file_size_nonzero(self, report_module, sample_report_data, tmp_path):
        fn = report_module["generate_quality_report"]
        path = fn(sample_report_data, tmp_path)
        assert path.stat().st_size > 1000  # At least 1KB for minimal report

    def test_pdf_export_without_weasyprint(self, report_module, sample_report_data, tmp_path):
        """PDF export should gracefully skip when weasyprint is not installed."""
        fn = report_module["generate_quality_report"]
        # This should not raise even when weasyprint is not installed
        path = fn(sample_report_data, tmp_path, export_pdf=True)
        assert path.exists()


# =====================================================================
# Tests: Integration with run_pipeline.py
# =====================================================================


class TestPipelineIntegration:
    """Tests for report/figures CLI flag integration in run_pipeline.py."""

    def test_default_generates_report_and_figures(self):
        """Default invocation: both report and figures enabled."""
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506"])
        assert args.no_report is False
        assert args.no_figures is False

    def test_no_report_flag(self):
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506", "--no-report"])
        assert args.no_report is True
        assert args.no_figures is False

    def test_no_figures_flag(self):
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506", "--no-figures"])
        assert args.no_figures is True
        assert args.no_report is False

    def test_no_report_no_figures(self):
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506", "--no-report", "--no-figures"])
        assert args.no_report is True
        assert args.no_figures is True


class TestEndToEndReport:
    """End-to-end test: collect data -> generate report."""

    def test_full_cycle(self, report_module, results_dir_with_figures, tmp_path):
        collect = report_module["collect_report_data"]
        generate = report_module["generate_quality_report"]

        log = _MockRunLog()
        state = {
            "metadata_df": pd.DataFrame({"x": range(89)}),
            "retained_metadata_df": pd.DataFrame({"x": range(81)}),
            "assignment_df": pd.DataFrame({"x": range(80)}),
        }

        data = collect(
            results_dir=results_dir_with_figures,
            run_log=log,
            state=state,
        )

        out_dir = tmp_path / "report_out"
        path = generate(data, out_dir)

        assert path.exists()
        content = path.read_text(encoding="utf-8")

        # Verify key content
        assert "89" in content       # n_captures from state
        assert "81" in content       # n_retained
        assert "80" in content       # n_plots
        assert "201.5" in content    # duration from run_log
        assert "NDVI" in content     # VI summary
        assert "data:image/png;base64," in content  # embedded figures

    def test_minimal_report(self, report_module, tmp_path):
        """Generate report with no data at all — should not crash."""
        collect = report_module["collect_report_data"]
        generate = report_module["generate_quality_report"]

        empty_dir = tmp_path / "20250506"
        empty_dir.mkdir()

        data = collect(results_dir=empty_dir)
        path = generate(data, tmp_path / "out")
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Executive Summary" in content


# =====================================================================
# Tests: Module import
# =====================================================================


class TestModuleImport:
    """Test that the report module is importable via alias."""

    def test_import_via_alias(self):
        from pipeline.report import ReportData
        assert ReportData is not None

    def test_import_via_direct_path(self):
        from pipeline.report.report_builder import (
            collect_report_data,
            generate_quality_report,
        )
        assert callable(collect_report_data)
        assert callable(generate_quality_report)

    def test_all_exports(self):
        import pipeline.report as report_mod
        assert hasattr(report_mod, "ReportData")
        assert hasattr(report_mod, "collect_report_data")
        assert hasattr(report_mod, "generate_quality_report")
