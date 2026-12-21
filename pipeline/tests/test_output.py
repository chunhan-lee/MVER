"""
tests/test_output.py
======================
Unit tests for Step 8: Output assembly, CSV/GeoPackage export, and run logger.

Covers:
- Assembler: Output B/C/D merging, supplementary column injection, QC attachment
- Export: CSV export, GeoPackage export (with mock geometry)
- High-level: assemble_and_export_all
- Run Logger: PipelineRunLog creation, step logging, formatting, save
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.output.assembler import (
    assemble_and_export_all,
    assemble_output_b,
    assemble_output_c,
    assemble_output_d,
    export_csv,
    export_geopackage,
    _attach_image_qc,
    _attach_plot_centroid,
    _merge_reflectance_columns,
)
from pipeline.output.run_logger import (
    PipelineRunLog,
    StepRecord,
    _collect_environment,
    _flatten_dict,
)


# ===================================================================
# Test fixtures
# ===================================================================


def _make_refl_b(n_plots: int = 5) -> pd.DataFrame:
    """Create a synthetic reflectance Output B DataFrame."""
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n_plots):
        rows.append({
            "plot_id": f"P{i + 1:03d}",
            "capture_uuid": f"cap_{i + 1:03d}",
            "view_zenith_deg": rng.uniform(1, 5),
            "Green_mean": rng.uniform(0.04, 0.08),
            "Green_std": rng.uniform(0.005, 0.01),
            "Green_median": rng.uniform(0.04, 0.08),
            "Red_mean": rng.uniform(0.03, 0.06),
            "Red_std": rng.uniform(0.005, 0.01),
            "Red_median": rng.uniform(0.03, 0.06),
            "RedEdge_mean": rng.uniform(0.08, 0.15),
            "RedEdge_std": rng.uniform(0.01, 0.02),
            "RedEdge_median": rng.uniform(0.08, 0.15),
            "NIR_mean": rng.uniform(0.20, 0.40),
            "NIR_std": rng.uniform(0.02, 0.05),
            "NIR_median": rng.uniform(0.20, 0.40),
            "n_vegetation_pixels": rng.integers(200, 500),
            "vegetation_coverage": rng.uniform(0.5, 0.9),
        })
    return pd.DataFrame(rows)


def _make_vi_b(n_plots: int = 5) -> pd.DataFrame:
    """Create a synthetic VI Output B DataFrame (superset of refl_b)."""
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n_plots):
        rows.append({
            "plot_id": f"P{i + 1:03d}",
            "capture_uuid": f"cap_{i + 1:03d}",
            "view_zenith_deg": rng.uniform(1, 5),
            "Green_mean": rng.uniform(0.04, 0.08),
            "Green_std": rng.uniform(0.005, 0.01),
            "Green_median": rng.uniform(0.04, 0.08),
            "Red_mean": rng.uniform(0.03, 0.06),
            "Red_std": rng.uniform(0.005, 0.01),
            "Red_median": rng.uniform(0.03, 0.06),
            "RedEdge_mean": rng.uniform(0.08, 0.15),
            "RedEdge_std": rng.uniform(0.01, 0.02),
            "RedEdge_median": rng.uniform(0.08, 0.15),
            "NIR_mean": rng.uniform(0.20, 0.40),
            "NIR_std": rng.uniform(0.02, 0.05),
            "NIR_median": rng.uniform(0.20, 0.40),
            "NDVI_mean": rng.uniform(0.5, 0.85),
            "NDVI_std": rng.uniform(0.02, 0.08),
            "NDVI_median": rng.uniform(0.5, 0.85),
            "GNDVI_mean": rng.uniform(0.4, 0.7),
            "GNDVI_std": rng.uniform(0.02, 0.06),
            "GNDVI_median": rng.uniform(0.4, 0.7),
            "n_vegetation_pixels": rng.integers(200, 500),
            "vegetation_coverage": rng.uniform(0.5, 0.9),
        })
    return pd.DataFrame(rows)


def _make_refl_c(n_plots: int = 5, n_captures: int = 3) -> pd.DataFrame:
    """Create a synthetic reflectance Output C DataFrame."""
    rng = np.random.default_rng(123)
    rows = []
    for i in range(n_plots):
        for j in range(n_captures):
            rows.append({
                "plot_id": f"P{i + 1:03d}",
                "capture_uuid": f"cap_{j + 1:03d}",
                "view_zenith_deg": rng.uniform(1, 7),
                "Green_mean": rng.uniform(0.04, 0.08),
                "Red_mean": rng.uniform(0.03, 0.06),
                "RedEdge_mean": rng.uniform(0.08, 0.15),
                "NIR_mean": rng.uniform(0.20, 0.40),
                "n_vegetation_pixels": rng.integers(200, 500),
                "vegetation_coverage": rng.uniform(0.5, 0.9),
            })
    return pd.DataFrame(rows)


def _make_vi_c(n_plots: int = 5, n_captures: int = 3) -> pd.DataFrame:
    """Create a synthetic VI Output C DataFrame."""
    rng = np.random.default_rng(123)
    rows = []
    for i in range(n_plots):
        for j in range(n_captures):
            rows.append({
                "plot_id": f"P{i + 1:03d}",
                "capture_uuid": f"cap_{j + 1:03d}",
                "view_zenith_deg": rng.uniform(1, 7),
                "Green_mean": rng.uniform(0.04, 0.08),
                "Red_mean": rng.uniform(0.03, 0.06),
                "RedEdge_mean": rng.uniform(0.08, 0.15),
                "NIR_mean": rng.uniform(0.20, 0.40),
                "NDVI_mean": rng.uniform(0.5, 0.85),
                "NDVI_std": rng.uniform(0.02, 0.08),
                "n_vegetation_pixels": rng.integers(200, 500),
                "vegetation_coverage": rng.uniform(0.5, 0.9),
            })
    return pd.DataFrame(rows)


def _make_refl_d(n_plots: int = 5) -> pd.DataFrame:
    """Create a synthetic reflectance Output D DataFrame."""
    rng = np.random.default_rng(99)
    rows = []
    for i in range(n_plots):
        rows.append({
            "plot_id": f"P{i + 1:03d}",
            "Green_weighted_mean": rng.uniform(0.04, 0.08),
            "Red_weighted_mean": rng.uniform(0.03, 0.06),
            "RedEdge_weighted_mean": rng.uniform(0.08, 0.15),
            "NIR_weighted_mean": rng.uniform(0.20, 0.40),
            "n_captures": rng.integers(5, 20),
            "mean_view_zenith_deg": rng.uniform(2, 5),
            "total_vegetation_pixels": rng.integers(1000, 5000),
        })
    return pd.DataFrame(rows)


def _make_vi_d(n_plots: int = 5) -> pd.DataFrame:
    """Create a synthetic VI Output D DataFrame."""
    rng = np.random.default_rng(99)
    rows = []
    for i in range(n_plots):
        rows.append({
            "plot_id": f"P{i + 1:03d}",
            "Green_weighted_mean": rng.uniform(0.04, 0.08),
            "Red_weighted_mean": rng.uniform(0.03, 0.06),
            "RedEdge_weighted_mean": rng.uniform(0.08, 0.15),
            "NIR_weighted_mean": rng.uniform(0.20, 0.40),
            "NDVI_weighted_mean": rng.uniform(0.5, 0.85),
            "GNDVI_weighted_mean": rng.uniform(0.4, 0.7),
            "n_captures": rng.integers(5, 20),
            "mean_view_zenith_deg": rng.uniform(2, 5),
            "total_vegetation_pixels": rng.integers(1000, 5000),
        })
    return pd.DataFrame(rows)


def _make_plot_qc_summary(n_plots: int = 5) -> pd.DataFrame:
    """Create a synthetic plot QC summary DataFrame."""
    rows = []
    for i in range(n_plots):
        flagged = i == 2  # third plot flagged
        rows.append({
            "plot_id": f"P{i + 1:03d}",
            "n_flags": 1 if flagged else 0,
            "passed": not flagged,
            "FLAG_LOW_COVERAGE": flagged,
            "FLAG_LOW_PIXEL": False,
            "FLAG_HIGH_VZA": False,
            "FLAG_OUTLIER_VI": False,
            "flag_details": "FLAG_LOW_COVERAGE: coverage=0.10" if flagged else "",
        })
    return pd.DataFrame(rows)


def _make_image_qc_summary(n_captures: int = 3) -> pd.DataFrame:
    """Create a synthetic image QC summary DataFrame."""
    rows = []
    for j in range(n_captures):
        flagged = j == 0
        rows.append({
            "capture_uuid": f"cap_{j + 1:03d}",
            "capture_idx": j + 1,
            "n_flags": 1 if flagged else 0,
            "passed": not flagged,
            "FLAG_RTK": flagged,
            "FLAG_SURVEY": False,
            "FLAG_VZA": False,
            "FLAG_ALIGN": False,
            "FLAG_REFLECTANCE": False,
            "FLAG_DLS": False,
            "flag_details": "FLAG_RTK: RtkFlag=0" if flagged else "",
        })
    return pd.DataFrame(rows)


# ===================================================================
# Section 1: Assembler — Output B
# ===================================================================


class TestAssembleOutputB:
    """Test assemble_output_b merging."""

    def test_basic_merge(self):
        refl_b = _make_refl_b()
        vi_b = _make_vi_b()
        result = assemble_output_b(refl_b, vi_b)
        assert len(result) == 5
        assert "NDVI_mean" in result.columns
        assert "Green_mean" in result.columns

    def test_sorted_by_plot_id(self):
        vi_b = _make_vi_b()
        refl_b = _make_refl_b()
        result = assemble_output_b(refl_b, vi_b)
        plot_ids = result["plot_id"].tolist()
        assert plot_ids == sorted(plot_ids)

    def test_with_plot_qc(self):
        refl_b = _make_refl_b()
        vi_b = _make_vi_b()
        qc = _make_plot_qc_summary()
        result = assemble_output_b(refl_b, vi_b, plot_qc_summary=qc)
        assert "plot_qc_passed" in result.columns
        assert "plot_qc_n_flags" in result.columns
        assert "plot_qc_FLAG_LOW_COVERAGE" in result.columns

    def test_with_image_qc(self):
        refl_b = _make_refl_b()
        vi_b = _make_vi_b()
        img_qc = _make_image_qc_summary()
        result = assemble_output_b(refl_b, vi_b, image_qc_summary=img_qc)
        assert "image_qc_passed" in result.columns

    def test_with_both_qc(self):
        refl_b = _make_refl_b()
        vi_b = _make_vi_b()
        plot_qc = _make_plot_qc_summary()
        img_qc = _make_image_qc_summary()
        result = assemble_output_b(
            refl_b, vi_b,
            plot_qc_summary=plot_qc,
            image_qc_summary=img_qc,
        )
        assert "plot_qc_passed" in result.columns
        assert "image_qc_passed" in result.columns

    def test_empty_vi_b(self):
        refl_b = _make_refl_b()
        vi_b = pd.DataFrame()
        result = assemble_output_b(refl_b, vi_b)
        assert len(result) == 0

    def test_no_qc(self):
        refl_b = _make_refl_b()
        vi_b = _make_vi_b()
        result = assemble_output_b(refl_b, vi_b)
        qc_cols = [c for c in result.columns if "qc_" in c]
        assert len(qc_cols) == 0


# ===================================================================
# Section 2: Assembler — Output C
# ===================================================================


class TestAssembleOutputC:
    """Test assemble_output_c merging."""

    def test_basic_merge(self):
        refl_c = _make_refl_c()
        vi_c = _make_vi_c()
        result = assemble_output_c(refl_c, vi_c)
        assert len(result) == 15  # 5 plots × 3 captures
        assert "NDVI_mean" in result.columns

    def test_sorted_by_plot_and_angle(self):
        refl_c = _make_refl_c()
        vi_c = _make_vi_c()
        result = assemble_output_c(refl_c, vi_c)
        # Check plot_id monotonically non-decreasing
        plot_ids = result["plot_id"].tolist()
        assert plot_ids == sorted(plot_ids)

    def test_with_image_qc(self):
        refl_c = _make_refl_c()
        vi_c = _make_vi_c()
        img_qc = _make_image_qc_summary()
        result = assemble_output_c(refl_c, vi_c, image_qc_summary=img_qc)
        assert "image_qc_passed" in result.columns

    def test_empty_input(self):
        result = assemble_output_c(pd.DataFrame(), pd.DataFrame())
        assert len(result) == 0


# ===================================================================
# Section 3: Assembler — Output D
# ===================================================================


class TestAssembleOutputD:
    """Test assemble_output_d merging."""

    def test_basic_merge(self):
        refl_d = _make_refl_d()
        vi_d = _make_vi_d()
        result = assemble_output_d(refl_d, vi_d)
        assert len(result) == 5
        assert "NDVI_weighted_mean" in result.columns
        assert "Green_weighted_mean" in result.columns

    def test_with_plot_qc(self):
        refl_d = _make_refl_d()
        vi_d = _make_vi_d()
        qc = _make_plot_qc_summary()
        result = assemble_output_d(refl_d, vi_d, plot_qc_summary=qc)
        assert "plot_qc_passed" in result.columns

    def test_no_duplicate_columns(self):
        refl_d = _make_refl_d()
        vi_d = _make_vi_d()
        result = assemble_output_d(refl_d, vi_d)
        # No duplicate column names
        assert len(result.columns) == len(set(result.columns))

    def test_empty_input(self):
        result = assemble_output_d(pd.DataFrame(), pd.DataFrame())
        assert len(result) == 0


# ===================================================================
# Section 4: Merge helpers
# ===================================================================


class TestMergeHelpers:
    """Test private merge helper functions."""

    def test_merge_reflectance_adds_missing_cols(self):
        target = pd.DataFrame({
            "plot_id": ["P001", "P002"],
            "capture_uuid": ["c1", "c2"],
            "NDVI_mean": [0.7, 0.8],
        })
        source = pd.DataFrame({
            "plot_id": ["P001", "P002"],
            "capture_uuid": ["c1", "c2"],
            "NDVI_mean": [0.7, 0.8],
            "extra_col": [1.0, 2.0],
        })
        result = _merge_reflectance_columns(target, source)
        assert "extra_col" in result.columns

    def test_merge_reflectance_no_overwrite(self):
        target = pd.DataFrame({
            "plot_id": ["P001"],
            "capture_uuid": ["c1"],
            "val": [100],
        })
        source = pd.DataFrame({
            "plot_id": ["P001"],
            "capture_uuid": ["c1"],
            "val": [999],  # should not overwrite
        })
        result = _merge_reflectance_columns(target, source)
        assert result["val"].iloc[0] == 100

    def test_merge_empty_source(self):
        target = pd.DataFrame({"plot_id": ["P001"], "val": [1]})
        result = _merge_reflectance_columns(target, pd.DataFrame())
        assert len(result) == 1

    def test_merge_empty_target(self):
        target = pd.DataFrame()
        source = pd.DataFrame({"plot_id": ["P001"], "val": [1]})
        result = _merge_reflectance_columns(target, source)
        assert len(result) == 0

    def test_attach_image_qc(self):
        df = pd.DataFrame({
            "plot_id": ["P001", "P002"],
            "capture_uuid": ["cap_001", "cap_002"],
        })
        img_qc = _make_image_qc_summary()
        result = _attach_image_qc(df, img_qc)
        assert "image_qc_passed" in result.columns
        assert "image_qc_n_flags" in result.columns

    def test_attach_image_qc_no_capture_col(self):
        df = pd.DataFrame({"plot_id": ["P001"]})
        img_qc = _make_image_qc_summary()
        result = _attach_image_qc(df, img_qc)
        # Should return unchanged
        assert "image_qc_passed" not in result.columns

    def test_attach_plot_centroid(self):
        try:
            import geopandas as gpd
            from shapely.geometry import box
        except ImportError:
            pytest.skip("geopandas/shapely not installed")

        df = pd.DataFrame({"plot_id": ["P002", "P001"]})  # deliberately out of order
        plots_gdf = gpd.GeoDataFrame(
            {"plot_id": ["P001", "P002"],
             "geometry": [box(0, 0, 5, 5), box(10, 0, 15, 5)]},
            crs="EPSG:32632",
        )
        result = _attach_plot_centroid(df, plots_gdf)
        row_p001 = result[result["plot_id"] == "P001"].iloc[0]
        row_p002 = result[result["plot_id"] == "P002"].iloc[0]
        assert row_p001["plot_center_x"] == pytest.approx(2.5)
        assert row_p002["plot_center_x"] == pytest.approx(12.5)
        assert row_p001["plot_center_y"] == pytest.approx(2.5)

    def test_attach_plot_centroid_empty_df(self):
        result = _attach_plot_centroid(pd.DataFrame(), None)
        assert len(result) == 0


# ===================================================================
# Section 5: CSV Export
# ===================================================================


class TestExportCSV:
    """Test CSV export functionality."""

    def test_basic_export(self, tmp_path):
        df = _make_vi_b()
        out = export_csv(df, tmp_path / "test.csv")
        assert out.exists()
        loaded = pd.read_csv(out)
        assert len(loaded) == len(df)

    def test_creates_parent_dirs(self, tmp_path):
        df = _make_vi_b()
        out = export_csv(df, tmp_path / "sub" / "dir" / "test.csv")
        assert out.exists()

    def test_float_format(self, tmp_path):
        df = pd.DataFrame({"val": [0.123456789]})
        out = export_csv(df, tmp_path / "test.csv", float_format="%.3f")
        content = out.read_text()
        assert "0.123" in content

    def test_empty_dataframe(self, tmp_path):
        df = pd.DataFrame({"a": [], "b": []})
        out = export_csv(df, tmp_path / "empty.csv")
        assert out.exists()
        loaded = pd.read_csv(out)
        assert len(loaded) == 0

    def test_returns_absolute_path(self, tmp_path):
        df = _make_vi_b()
        out = export_csv(df, tmp_path / "test.csv")
        assert out.is_absolute()


# ===================================================================
# Section 6: GeoPackage Export
# ===================================================================


class TestExportGeoPackage:
    """Test GeoPackage export functionality."""

    @pytest.fixture
    def mock_plots_gdf(self):
        """Create a mock GeoDataFrame with plot polygons."""
        try:
            import geopandas as gpd
            from shapely.geometry import box
        except ImportError:
            pytest.skip("geopandas/shapely not installed")

        geoms = [box(i * 10, 0, i * 10 + 5, 5) for i in range(5)]
        return gpd.GeoDataFrame(
            {"plot_id": [f"P{i + 1:03d}" for i in range(5)],
             "geometry": geoms},
            crs="EPSG:32632",
        )

    def test_basic_export(self, tmp_path, mock_plots_gdf):
        df = _make_vi_d()
        out = export_geopackage(
            df, mock_plots_gdf, tmp_path / "test.gpkg",
        )
        assert out.exists()

    def test_layer_name(self, tmp_path, mock_plots_gdf):
        import geopandas as gpd

        df = _make_vi_d()
        out = export_geopackage(
            df, mock_plots_gdf, tmp_path / "test.gpkg",
            layer_name="my_layer",
        )
        # Verify layer is readable
        loaded = gpd.read_file(str(out), layer="my_layer")
        assert len(loaded) == 5

    def test_plot_id_type_mismatch(self, tmp_path, mock_plots_gdf):
        """plot_id as int in df vs str in gdf should still work."""
        df = _make_vi_d()
        df["plot_id"] = range(5)  # int
        mock_plots_gdf["plot_id"] = [str(i) for i in range(5)]
        # Should not raise (types coerced to str internally)
        out = export_geopackage(
            df, mock_plots_gdf, tmp_path / "test.gpkg",
        )
        assert out.exists()


# ===================================================================
# Section 7: High-level assemble_and_export_all
# ===================================================================


class TestAssembleAndExportAll:
    """Test the high-level integration function."""

    def test_csv_only(self, tmp_path):
        exported = assemble_and_export_all(
            refl_b=_make_refl_b(),
            refl_c=_make_refl_c(),
            refl_d=_make_refl_d(),
            vi_b=_make_vi_b(),
            vi_c=_make_vi_c(),
            vi_d=_make_vi_d(),
            output_dir=tmp_path,
            date_tag="20250506",
        )
        assert "csv_b" in exported
        assert "csv_c" in exported
        assert "csv_d" in exported
        assert exported["csv_b"].exists()
        assert "results_B_20250506.csv" in exported["csv_b"].name

    def test_with_qc(self, tmp_path):
        exported = assemble_and_export_all(
            refl_b=_make_refl_b(),
            refl_c=_make_refl_c(),
            refl_d=_make_refl_d(),
            vi_b=_make_vi_b(),
            vi_c=_make_vi_c(),
            vi_d=_make_vi_d(),
            plot_qc_summary=_make_plot_qc_summary(),
            image_qc_summary=_make_image_qc_summary(),
            output_dir=tmp_path,
            date_tag="20250506",
        )
        assert "csv_image_qc" in exported
        assert "csv_plot_qc" in exported

    def test_with_geopackage(self, tmp_path):
        try:
            import geopandas as gpd
            from shapely.geometry import box
        except ImportError:
            pytest.skip("geopandas/shapely not installed")

        plots_gdf = gpd.GeoDataFrame(
            {"plot_id": [f"P{i + 1:03d}" for i in range(5)],
             "geometry": [box(i * 10, 0, i * 10 + 5, 5) for i in range(5)]},
            crs="EPSG:32632",
        )

        exported = assemble_and_export_all(
            refl_b=_make_refl_b(),
            refl_c=_make_refl_c(),
            refl_d=_make_refl_d(),
            vi_b=_make_vi_b(),
            vi_c=_make_vi_c(),
            vi_d=_make_vi_d(),
            plots_gdf=plots_gdf,
            output_dir=tmp_path,
            date_tag="20250506",
        )
        assert "gpkg_b" in exported
        assert "gpkg_d" in exported

    def test_csv_gets_plot_centroid_columns(self, tmp_path):
        """Output CSVs must carry each plot's shapefile centroid so a
        ROW/COL-derived plot_id (see spatial_match._dedupe_plot_id) can still
        be traced back to a location on the ground."""
        try:
            import geopandas as gpd
            from shapely.geometry import box
        except ImportError:
            pytest.skip("geopandas/shapely not installed")

        plots_gdf = gpd.GeoDataFrame(
            {"plot_id": [f"P{i + 1:03d}" for i in range(5)],
             "geometry": [box(i * 10, 0, i * 10 + 5, 5) for i in range(5)]},
            crs="EPSG:32632",
        )

        exported = assemble_and_export_all(
            refl_b=_make_refl_b(), refl_c=_make_refl_c(), refl_d=_make_refl_d(),
            vi_b=_make_vi_b(), vi_c=_make_vi_c(), vi_d=_make_vi_d(),
            plots_gdf=plots_gdf, output_dir=tmp_path, date_tag="20250506",
        )

        result_b = pd.read_csv(exported["csv_b"])
        assert "plot_center_x" in result_b.columns
        assert "plot_center_y" in result_b.columns
        row_p001 = result_b[result_b["plot_id"] == "P001"].iloc[0]
        assert row_p001["plot_center_x"] == pytest.approx(2.5)
        assert row_p001["plot_center_y"] == pytest.approx(2.5)

    def test_date_tag_auto(self, tmp_path):
        exported = assemble_and_export_all(
            refl_b=_make_refl_b(),
            refl_c=_make_refl_c(),
            refl_d=_make_refl_d(),
            vi_b=_make_vi_b(),
            vi_c=_make_vi_c(),
            vi_d=_make_vi_d(),
            output_dir=tmp_path,
        )
        # Date tag should be today's date
        today = datetime.now().strftime("%Y%m%d")
        assert today in exported["csv_b"].name

    def test_csv_prefix(self, tmp_path):
        exported = assemble_and_export_all(
            refl_b=_make_refl_b(),
            refl_c=_make_refl_c(),
            refl_d=_make_refl_d(),
            vi_b=_make_vi_b(),
            vi_c=_make_vi_c(),
            vi_d=_make_vi_d(),
            output_dir=tmp_path,
            csv_prefix="m3m_flight",
            date_tag="20250506",
        )
        assert "m3m_flight_B_20250506.csv" in exported["csv_b"].name


# ===================================================================
# Section 8: StepRecord
# ===================================================================


class TestStepRecord:
    """Test StepRecord dataclass."""

    def test_defaults(self):
        r = StepRecord(step_name="test")
        assert r.step_name == "test"
        assert r.status == "completed"
        assert r.duration_s == 0.0
        assert r.details == {}

    def test_custom_values(self):
        r = StepRecord(
            step_name="02_calibration",
            status="completed",
            duration_s=45.3,
            details={"n_captures": 89},
        )
        assert r.details["n_captures"] == 89


# ===================================================================
# Section 9: PipelineRunLog — Creation & Steps
# ===================================================================


class TestPipelineRunLogCreation:
    """Test PipelineRunLog initialization."""

    def test_defaults(self):
        log = PipelineRunLog()
        assert isinstance(log.start_time, datetime)
        assert log.end_time is None
        assert log.steps == []
        assert log.warnings == []
        assert log.errors == []

    def test_custom_init(self):
        log = PipelineRunLog(
            config_path="config.yaml",
            flight_date="2025-05-06",
        )
        assert log.config_path == "config.yaml"
        assert log.flight_date == "2025-05-06"

    def test_environment_populated(self):
        log = PipelineRunLog()
        assert "python_version" in log.environment
        assert "os" in log.environment

    def test_log_step(self):
        log = PipelineRunLog()
        log.log_step("01_metadata", duration_s=1.2, n_captures=89)
        assert len(log.steps) == 1
        assert log.steps[0].step_name == "01_metadata"
        assert log.steps[0].details["n_captures"] == 89

    def test_log_multiple_steps(self):
        log = PipelineRunLog()
        log.log_step("step_1", duration_s=1.0)
        log.log_step("step_2", duration_s=2.0)
        log.log_step("step_3", status="skipped")
        assert len(log.steps) == 3

    def test_add_warning(self):
        log = PipelineRunLog()
        log.add_warning("Test warning")
        assert len(log.warnings) == 1
        assert "Test warning" in log.warnings[0]

    def test_add_error(self):
        log = PipelineRunLog()
        log.add_error("Test error")
        assert len(log.errors) == 1

    def test_snapshot_config(self):
        log = PipelineRunLog()
        log.snapshot_config({"a": 1, "b": {"c": 2}})
        assert "a" in log.config_snapshot
        assert "b.c" in log.config_snapshot


# ===================================================================
# Section 10: PipelineRunLog — Finalise & Duration
# ===================================================================


class TestPipelineRunLogFinalise:
    """Test PipelineRunLog finalisation and timing."""

    def test_finalise(self):
        log = PipelineRunLog()
        log.finalise()
        assert log.end_time is not None

    def test_total_duration(self):
        log = PipelineRunLog()
        dur = log.total_duration_s
        assert dur >= 0

    def test_total_duration_after_finalise(self):
        log = PipelineRunLog()
        log.finalise()
        dur = log.total_duration_s
        assert dur >= 0


# ===================================================================
# Section 11: PipelineRunLog — Formatting
# ===================================================================


class TestPipelineRunLogFormat:
    """Test text formatting."""

    def test_format_text_basic(self):
        log = PipelineRunLog(
            config_path="config.yaml",
            flight_date="2025-05-06",
        )
        log.log_step("01_metadata", duration_s=1.2)
        text = log.format_text()
        assert "MVER PIPELINE" in text
        assert "2025-05-06" in text
        assert "01_metadata" in text

    def test_format_text_includes_warnings(self):
        log = PipelineRunLog()
        log.add_warning("high VZA captures excluded")
        text = log.format_text()
        assert "WARNINGS" in text
        assert "high VZA" in text

    def test_format_text_includes_errors(self):
        log = PipelineRunLog()
        log.add_error("calibration failed")
        text = log.format_text()
        assert "ERRORS" in text
        assert "calibration failed" in text

    def test_format_text_includes_environment(self):
        log = PipelineRunLog()
        text = log.format_text()
        assert "ENVIRONMENT" in text
        assert "python_version" in text

    def test_format_text_includes_config_snapshot(self):
        log = PipelineRunLog()
        log.snapshot_config({"flight": {"altitude_m": 25}})
        text = log.format_text()
        assert "CONFIGURATION SNAPSHOT" in text
        assert "altitude_m" in text

    def test_format_text_step_status_icons(self):
        log = PipelineRunLog()
        log.log_step("good_step")
        log.log_step("bad_step", status="failed")
        log.log_step("skip_step", status="skipped")
        text = log.format_text()
        # Completed, failed, skipped icons present
        assert "completed" in text
        assert "failed" in text
        assert "skipped" in text


# ===================================================================
# Section 12: PipelineRunLog — Save
# ===================================================================


class TestPipelineRunLogSave:
    """Test log file saving."""

    def test_save_explicit_path(self, tmp_path):
        log = PipelineRunLog()
        log.log_step("test_step")
        out = log.save(output_path=tmp_path / "my_log.txt")
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "test_step" in content

    def test_save_auto_filename(self, tmp_path):
        log = PipelineRunLog()
        out = log.save(output_dir=tmp_path)
        assert out.exists()
        assert "pipeline_log_" in out.name

    def test_save_creates_dirs(self, tmp_path):
        log = PipelineRunLog()
        out = log.save(output_path=tmp_path / "sub" / "dir" / "log.txt")
        assert out.exists()

    def test_save_returns_absolute(self, tmp_path):
        log = PipelineRunLog()
        out = log.save(output_dir=tmp_path)
        assert out.is_absolute()


# ===================================================================
# Section 13: Private helpers
# ===================================================================


class TestPrivateHelpers:
    """Test private utility functions."""

    def test_collect_environment(self):
        env = _collect_environment()
        assert isinstance(env, dict)
        assert "python_version" in env
        assert "os" in env

    def test_flatten_dict_simple(self):
        d = {"a": 1, "b": 2}
        flat = _flatten_dict(d)
        assert flat == {"a": 1, "b": 2}

    def test_flatten_dict_nested(self):
        d = {"a": {"b": {"c": 3}}}
        flat = _flatten_dict(d)
        assert "a.b.c" in flat
        assert flat["a.b.c"] == 3

    def test_flatten_dict_max_depth(self):
        d = {"a": {"b": {"c": {"d": 4}}}}
        flat = _flatten_dict(d, max_depth=2)
        # At depth 2, {"d": 4} should be preserved as dict value
        assert "a.b.c" in flat
        assert flat["a.b.c"] == {"d": 4}

    def test_flatten_dict_with_parent_key(self):
        d = {"x": 1}
        flat = _flatten_dict(d, parent_key="root")
        assert "root.x" in flat
