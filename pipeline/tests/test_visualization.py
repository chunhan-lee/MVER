"""
tests/test_visualization.py
============================
Unit tests for ``pipeline/visualization.py`` — diagnostic figure
generation for each pipeline step.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

try:
    import geopandas as gpd
    from shapely.geometry import box
    _HAS_GEO = True
except ImportError:
    _HAS_GEO = False

import sys

_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_ROOT))

from pipeline.visualization import (
    generate_step2_figures,
    generate_step3_figures,
    generate_step4_figures,
    generate_step56_figures,
    generate_step7_figures,
    generate_all_figures,
    _count_representative_plots_per_capture,
    _render_basemap,
    _sort_captures_for_flight_path,
)


# =====================================================================
# Fixtures
# =====================================================================


def _make_plots_gdf(n: int = 5) -> "gpd.GeoDataFrame":
    """Synthetic plot GeoDataFrame."""
    polys = [box(100 + i * 2, 200, 101 + i * 2, 201) for i in range(n)]
    return gpd.GeoDataFrame(
        {"plot_id": [str(i + 1) for i in range(n)], "geometry": polys},
        crs="EPSG:32632",
    )


def _make_captures_gdf(n: int = 10) -> "gpd.GeoDataFrame":
    """Synthetic capture GeoDataFrame."""
    polys = [box(95, 195, 110, 210) for _ in range(n)]
    return gpd.GeoDataFrame(
        {
            "CaptureUUID": [f"cap_{i}" for i in range(n)],
            "capture_idx": [f"{i + 1:04d}" for i in range(n)],
            "VZA_deg": np.random.uniform(0, 5, n),
            "GSD_m": np.random.uniform(0.011, 0.012, n),
            "geometry": polys,
        },
        crs="EPSG:32632",
    )


class _FakeFootprint:
    """Minimal stub for FootprintResult."""
    def __init__(
        self, vza: float, gsd: float,
        center_e: float = 102.0, center_n: float = 200.0,
    ):
        self.vza_deg = vza
        self.gsd_m = gsd
        self.center_e = center_e
        self.center_n = center_n


def _make_footprints(n: int = 15) -> list:
    """Synthetic FootprintResult list (incl. some high VZA)."""
    return [
        _FakeFootprint(
            vza=np.random.uniform(0, 3), gsd=0.0115,
            center_e=100.0 + i * 0.5, center_n=200.0 + i * 0.3,
        )
        for i in range(n - 3)
    ] + [
        _FakeFootprint(vza=45.0, gsd=0.025, center_e=110.0, center_n=205.0),
        _FakeFootprint(vza=42.0, gsd=0.024, center_e=111.0, center_n=206.0),
        _FakeFootprint(vza=44.0, gsd=0.024, center_e=112.0, center_n=207.0),
    ]


def _make_assignment_df(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame({
        "plot_id": [str(i + 1) for i in range(n)],
        "representative_capture_uuid": [f"cap_{i}" for i in range(n)],
        "nadir_distance_m": np.random.uniform(1.0, 3.0, n),
        "view_zenith_deg": np.random.uniform(2.0, 6.0, n),
        "n_qualified_captures": np.random.randint(10, 25, n),
    })


def _make_refl_d(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame({
        "plot_id": [str(i + 1) for i in range(n)],
        "Green_weighted_mean": np.random.uniform(0.05, 0.15, n),
        "Red_weighted_mean": np.random.uniform(0.03, 0.10, n),
        "RedEdge_weighted_mean": np.random.uniform(0.10, 0.25, n),
        "NIR_weighted_mean": np.random.uniform(0.30, 0.50, n),
        "Green_mean": np.random.uniform(0.05, 0.15, n),
        "Red_mean": np.random.uniform(0.03, 0.10, n),
        "RedEdge_mean": np.random.uniform(0.10, 0.25, n),
        "NIR_mean": np.random.uniform(0.30, 0.50, n),
    })


def _make_vi_d(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame({
        "plot_id": [str(i + 1) for i in range(n)],
        "NDVI_weighted_mean": np.random.uniform(0.4, 0.9, n),
        "GNDVI_weighted_mean": np.random.uniform(0.3, 0.7, n),
    })


def _make_qc_summary(n: int = 5, is_image: bool = False) -> pd.DataFrame:
    if is_image:
        return pd.DataFrame({
            "CaptureUUID": [f"cap_{i}" for i in range(n)],
            "passed": [True] * (n - 1) + [False],
            "FLAG_RTK": [False] * n,
            "FLAG_SURVEY": [False] * n,
            "FLAG_VZA": [False] * (n - 1) + [True],
            "FLAG_ALIGN": [False] * n,
            "FLAG_REFLECTANCE": [False] * n,
            "FLAG_DLS": [False] * n,
        })
    else:
        return pd.DataFrame({
            "plot_id": [str(i + 1) for i in range(n)],
            "passed": [True] * (n - 1) + [False],
            "FLAG_LOW_COVERAGE": [False] * n,
            "FLAG_LOW_PIXEL": [False] * n,
            "FLAG_HIGH_VZA": [False] * n,
            "FLAG_OUTLIER_VI": [False] * (n - 1) + [True],
        })


def _make_metadata_df_with_dewarp(n: int = 5) -> pd.DataFrame:
    """Synthetic metadata DataFrame with dewarp and vignette columns."""
    # Common DewarpData (same for all rows in real data)
    data: dict = {
        "capture_idx": [f"{i + 1:04d}" for i in range(n)],
        "dewarp_fx": [2198.57] * n,
        "dewarp_fy": [2203.77] * n,
        "dewarp_cx": [1315.57] * n,
        "dewarp_cy": [964.19] * n,
        "dewarp_k1": [-0.05] * n,
        "dewarp_k2": [0.08] * n,
        "dewarp_p1": [0.001] * n,
        "dewarp_p2": [-0.001] * n,
        "dewarp_k3": [-0.03] * n,
    }
    # Per-band columns
    for prefix in ("green", "red", "re", "nir"):
        data[f"{prefix}_CalibratedOpticalCenterX"] = [1296.0] * n
        data[f"{prefix}_CalibratedOpticalCenterY"] = [972.0] * n
        data[f"{prefix}_Irradiance"] = np.random.uniform(0.5, 1.5, n)
        for ki in range(6):
            data[f"{prefix}_vignette_k{ki}"] = [0.0001 * (ki + 1)] * n
    return pd.DataFrame(data)


class _FakeCalibResult:
    """Minimal stub for PanelCalibResult."""
    def __init__(self):
        self.slope = 0.45
        self.intercept = 0.0
        self.panel_albedo = 0.42
        self.panel_cv_pct = 2.5
        self.panel_pixel_count = 8000
        self.panel_x_rel_mean = 0.93


def _make_calib_coeffs() -> dict:
    """Fake calib_coeffs for 4 bands."""
    return {b: _FakeCalibResult() for b in ("Green", "Red", "RedEdge", "NIR")}


# =====================================================================
# Tests: Step 2 Figures
# =====================================================================


class TestStep2Figures:
    """Calibration diagnostic figures tests."""

    def test_generates_base_figures(self, tmp_path):
        """Basic figures (pipeline + panel_detection + dls) from coeffs/metadata."""
        saved = generate_step2_figures(
            calib_coeffs=_make_calib_coeffs(),
            metadata_df=_make_metadata_df_with_dewarp(),
            fig_dir=tmp_path,
        )
        names = [p.name for p in saved]
        assert "calibration_pipeline.png" in names
        assert "panel_detection.png" in names
        assert "dls_irradiance.png" in names

    def test_dewarp_displacement_figure(self, tmp_path):
        saved = generate_step2_figures(
            calib_coeffs=_make_calib_coeffs(),
            metadata_df=_make_metadata_df_with_dewarp(),
            fig_dir=tmp_path,
        )
        names = [p.name for p in saved]
        assert "dewarp_displacement.png" in names

    def test_vignette_gain_maps_figure(self, tmp_path):
        saved = generate_step2_figures(
            calib_coeffs=_make_calib_coeffs(),
            metadata_df=_make_metadata_df_with_dewarp(),
            fig_dir=tmp_path,
        )
        names = [p.name for p in saved]
        assert "vignette_gain_maps.png" in names

    def test_no_panel_paths_skips_panel_crops(self, tmp_path):
        saved = generate_step2_figures(
            calib_coeffs=_make_calib_coeffs(),
            metadata_df=_make_metadata_df_with_dewarp(),
            fig_dir=tmp_path,
            panel_paths=None,
        )
        names = [p.name for p in saved]
        assert "panel_crops.png" not in names

    def test_total_figure_count_without_panels(self, tmp_path):
        saved = generate_step2_figures(
            calib_coeffs=_make_calib_coeffs(),
            metadata_df=_make_metadata_df_with_dewarp(),
            fig_dir=tmp_path,
        )
        # 5 figures: pipeline + panel_detection + dls + dewarp + vignette
        assert len(saved) == 5


# =====================================================================
# Tests: Step 3 Figures
# =====================================================================


@pytest.mark.skipif(not _HAS_GEO, reason="geopandas not installed")
class TestStep3Figures:
    """Geolocation visualization tests."""

    def test_generates_three_figures(self, tmp_path):
        plots_gdf = _make_plots_gdf()
        captures_gdf = _make_captures_gdf()
        fps = _make_footprints()

        saved = generate_step3_figures(
            captures_gdf=captures_gdf,
            plots_gdf=plots_gdf,
            footprints=fps,
            fig_dir=tmp_path,
        )
        assert len(saved) == 3
        assert all(p.exists() and p.stat().st_size > 0 for p in saved)

    def test_footprint_map_exists(self, tmp_path):
        saved = generate_step3_figures(
            _make_captures_gdf(), _make_plots_gdf(), _make_footprints(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "footprint_map.png" in names

    def test_vza_histogram_exists(self, tmp_path):
        saved = generate_step3_figures(
            _make_captures_gdf(), _make_plots_gdf(), _make_footprints(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "vza_histogram.png" in names

    def test_gsd_histogram_exists(self, tmp_path):
        saved = generate_step3_figures(
            _make_captures_gdf(), _make_plots_gdf(), _make_footprints(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "gsd_histogram.png" in names


# =====================================================================
# Tests: Step 4 Figures
# =====================================================================


@pytest.mark.skipif(not _HAS_GEO, reason="geopandas not installed")
class TestStep4Figures:
    """Plot selection visualization tests."""

    def test_generates_four_figures(self, tmp_path):
        saved = generate_step4_figures(
            plots_gdf=_make_plots_gdf(),
            captures_gdf=_make_captures_gdf(),
            assignment_df=_make_assignment_df(),
            matches_df=pd.DataFrame(),
            fig_dir=tmp_path,
        )
        assert len(saved) == 4
        assert all(p.exists() for p in saved)

    def test_spatial_matches_map(self, tmp_path):
        saved = generate_step4_figures(
            _make_plots_gdf(), _make_captures_gdf(),
            _make_assignment_df(), pd.DataFrame(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "spatial_matches_map.png" in names

    def test_nadir_distance_map(self, tmp_path):
        saved = generate_step4_figures(
            _make_plots_gdf(), _make_captures_gdf(),
            _make_assignment_df(), pd.DataFrame(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "nadir_distance_map.png" in names

    def test_representative_footprint_density_map(self, tmp_path):
        saved = generate_step4_figures(
            _make_plots_gdf(), _make_captures_gdf(),
            _make_assignment_df(), pd.DataFrame(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "representative_footprint_density_map.png" in names

    def test_representative_count_helper(self):
        assignment_df = pd.DataFrame({
            "plot_id": ["1", "2", "3", "4", "5"],
            "representative_capture_uuid": ["cap_0", "cap_0", "cap_2", None, "cap_2"],
        })
        counts = _count_representative_plots_per_capture(assignment_df)
        assert counts.to_dict() == {"cap_0": 2, "cap_2": 2}

    def test_capture_sort_helper_prefers_capture_idx(self):
        captures_gdf = _make_captures_gdf(4).iloc[[2, 0, 3, 1]].copy()
        captures_gdf["capture_idx"] = ["0003", "0001", "0004", "0002"]
        ordered = _sort_captures_for_flight_path(captures_gdf)
        assert ordered["capture_idx"].tolist() == ["0001", "0002", "0003", "0004"]

    def test_observation_angle_hist(self, tmp_path):
        saved = generate_step4_figures(
            _make_plots_gdf(), _make_captures_gdf(),
            _make_assignment_df(), pd.DataFrame(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "observation_angle_histogram.png" in names


# =====================================================================
# Tests: Step 5+6 Figures
# =====================================================================


@pytest.mark.skipif(not _HAS_GEO, reason="geopandas not installed")
class TestStep56Figures:
    """Extraction & VI visualization tests."""

    def test_generates_two_figures(self, tmp_path):
        saved = generate_step56_figures(
            refl_d=_make_refl_d(),
            vi_d=_make_vi_d(),
            plots_gdf=_make_plots_gdf(),
            fig_dir=tmp_path,
        )
        assert len(saved) == 2

    def test_reflectance_boxplot(self, tmp_path):
        saved = generate_step56_figures(
            _make_refl_d(), _make_vi_d(), _make_plots_gdf(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "violin_reflectance_ndvi.png" in names

    def test_ndvi_map(self, tmp_path):
        saved = generate_step56_figures(
            _make_refl_d(), _make_vi_d(), _make_plots_gdf(), tmp_path,
        )
        names = [p.name for p in saved]
        assert "ndvi_spatial_map.png" in names

    def test_no_weighted_mean_cols(self, tmp_path):
        """Graceful when no weighted_mean columns exist."""
        refl_d = pd.DataFrame({"plot_id": ["1"], "some_col": [0.5]})
        vi_d = _make_vi_d(1)
        saved = generate_step56_figures(refl_d, vi_d, _make_plots_gdf(1), tmp_path)
        # NDVI map should still be generated
        assert any("ndvi_spatial_map.png" in p.name for p in saved)


# =====================================================================
# Tests: Step 7 Figures
# =====================================================================


@pytest.mark.skipif(not _HAS_GEO, reason="geopandas not installed")
class TestStep7Figures:
    """QC visualization tests."""

    def test_generates_four_figures(self, tmp_path):
        saved = generate_step7_figures(
            plots_gdf=_make_plots_gdf(),
            refl_d=_make_refl_d(),
            image_qc_summary=_make_qc_summary(10, is_image=True),
            plot_qc_summary=_make_qc_summary(5),
            fig_dir=tmp_path,
        )
        assert len(saved) == 4

    def test_qc_ndvi_heatmap(self, tmp_path):
        saved = generate_step7_figures(
            _make_plots_gdf(), _make_refl_d(),
            _make_qc_summary(10, True), _make_qc_summary(5), tmp_path,
        )
        names = [p.name for p in saved]
        assert "qc_ndvi_heatmap.png" in names

    def test_qc_dashboard(self, tmp_path):
        saved = generate_step7_figures(
            _make_plots_gdf(), _make_refl_d(),
            _make_qc_summary(10, True), _make_qc_summary(5), tmp_path,
        )
        names = [p.name for p in saved]
        assert "qc_summary_dashboard.png" in names


# =====================================================================
# Tests: generate_all_figures
# =====================================================================


@pytest.mark.skipif(not _HAS_GEO, reason="geopandas not installed")
class TestGenerateAllFigures:
    """Master figure generation tests."""

    def test_with_full_state(self, tmp_path):
        state = {
            "captures_gdf": _make_captures_gdf(),
            "footprints": _make_footprints(),
            "plots_gdf": _make_plots_gdf(),
            "assignment_df": _make_assignment_df(),
            "matches_df": pd.DataFrame(),
            "refl_d": _make_refl_d(),
            "vi_d": _make_vi_d(),
            "image_qc_summary": _make_qc_summary(10, True),
            "plot_qc_summary": _make_qc_summary(5),
        }
        results = generate_all_figures(state, tmp_path)
        assert "step3" in results
        assert "step4" in results
        assert "step56" in results
        assert "step7" in results
        total = sum(len(v) for v in results.values())
        assert total >= 10  # 3+3+2+4 = 12 expected

    def test_with_partial_state(self, tmp_path):
        """Only generates figures for available steps."""
        state = {
            "captures_gdf": _make_captures_gdf(),
            "footprints": _make_footprints(),
        }
        results = generate_all_figures(state, tmp_path)
        assert "step3" in results
        assert "step4" not in results

    def test_empty_state(self, tmp_path):
        results = generate_all_figures({}, tmp_path)
        assert len(results) == 0


# =====================================================================
# Tests: --visualize CLI flag parsing
# =====================================================================


class TestVisualizeCLI:
    """Tests for --no-figures / --no-report argument parsing."""

    def test_no_figures_default_false(self):
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506"])
        assert args.no_figures is False

    def test_no_figures_flag_set(self):
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506", "--no-figures"])
        assert args.no_figures is True

    def test_no_report_default_false(self):
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506"])
        assert args.no_report is False

    def test_no_report_flag_set(self):
        from run_pipeline import parse_args
        args = parse_args(["--date", "20250506", "--no-report"])
        assert args.no_report is True


# =====================================================================
# Tests: Basemap rendering
# =====================================================================


try:
    import rasterio
    from rasterio.transform import from_bounds
    _HAS_RASTERIO = True
except ImportError:
    _HAS_RASTERIO = False


def _make_basemap_tif(tmp_path: Path, n_bands: int = 4) -> Path:
    """Create a minimal 4-band GeoTIFF basemap for testing."""
    import rasterio
    from rasterio.transform import from_bounds

    tmp_path.mkdir(parents=True, exist_ok=True)
    h, w = 50, 50
    transform = from_bounds(100, 200, 110, 210, w, h)
    tif_path = tmp_path / "test_basemap.tif"
    with rasterio.open(
        tif_path, "w", driver="GTiff",
        height=h, width=w, count=n_bands, dtype="float32",
        crs="EPSG:32632", transform=transform,
    ) as dst:
        for i in range(1, n_bands + 1):
            band = np.random.uniform(0.01, 0.5, (h, w)).astype(np.float32)
            dst.write(band, i)
    return tif_path


@pytest.mark.skipif(not _HAS_RASTERIO, reason="rasterio not installed")
class TestRenderBasemap:
    """Basemap rendering helper tests."""

    def test_returns_true_on_valid_tif(self, tmp_path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        basemap = _make_basemap_tif(tmp_path)
        fig, ax = plt.subplots()
        result = _render_basemap(ax, basemap)
        plt.close(fig)
        assert result is True

    def test_returns_false_on_none(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        result = _render_basemap(ax, None)
        plt.close(fig)
        assert result is False

    def test_returns_false_on_missing_file(self, tmp_path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        result = _render_basemap(ax, tmp_path / "nonexistent.tif")
        plt.close(fig)
        assert result is False


@pytest.mark.skipif(
    not (_HAS_GEO and _HAS_RASTERIO),
    reason="geopandas or rasterio not installed",
)
class TestBasemapIntegration:
    """Basemap integration with step-level figure generators."""

    def test_step3_with_basemap(self, tmp_path):
        basemap = _make_basemap_tif(tmp_path / "bm")
        saved = generate_step3_figures(
            captures_gdf=_make_captures_gdf(),
            plots_gdf=_make_plots_gdf(),
            footprints=_make_footprints(),
            fig_dir=tmp_path / "figs",
            basemap_path=basemap,
        )
        assert len(saved) == 3
        assert all(p.exists() for p in saved)

    def test_step4_with_basemap(self, tmp_path):
        basemap = _make_basemap_tif(tmp_path / "bm")
        saved = generate_step4_figures(
            plots_gdf=_make_plots_gdf(),
            captures_gdf=_make_captures_gdf(),
            assignment_df=_make_assignment_df(),
            matches_df=pd.DataFrame(),
            fig_dir=tmp_path / "figs",
            basemap_path=basemap,
        )
        assert len(saved) == 4

    def test_step56_with_basemap(self, tmp_path):
        basemap = _make_basemap_tif(tmp_path / "bm")
        saved = generate_step56_figures(
            refl_d=_make_refl_d(),
            vi_d=_make_vi_d(),
            plots_gdf=_make_plots_gdf(),
            fig_dir=tmp_path / "figs",
            basemap_path=basemap,
        )
        assert len(saved) == 2

    def test_generate_all_with_basemap(self, tmp_path):
        basemap = _make_basemap_tif(tmp_path / "bm")
        state = {
            "captures_gdf": _make_captures_gdf(),
            "footprints": _make_footprints(),
            "plots_gdf": _make_plots_gdf(),
            "assignment_df": _make_assignment_df(),
            "matches_df": pd.DataFrame(),
            "refl_d": _make_refl_d(),
            "vi_d": _make_vi_d(),
            "image_qc_summary": _make_qc_summary(10, True),
            "plot_qc_summary": _make_qc_summary(5),
        }
        results = generate_all_figures(
            state, tmp_path / "figs", basemap_path=basemap,
        )
        total = sum(len(v) for v in results.values())
        assert total >= 10
