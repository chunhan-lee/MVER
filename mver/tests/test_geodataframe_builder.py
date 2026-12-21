"""Tests for mver.geolocation.geodataframe_builder."""

from __future__ import annotations

import pandas as pd
import pytest
from shapely.geometry import Polygon

from mver.geolocation.footprint import FootprintResult
from mver.geolocation.geodataframe_builder import (
    build_capture_geodataframe,
    save_geodataframe,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

EPSG = 32632

# Synthetic footprint polygon (small square in UTM)
_CENTER_E, _CENTER_N = 500_000.0, 5_000_000.0
_HALF = 10.0  # 20m x 20m footprint


def _make_footprint_result(
    idx: int = 0,
    vza: float = 1.0,
    gsd: float = 0.0115,
) -> FootprintResult:
    """Create a synthetic FootprintResult for testing."""
    offset_e = idx * 30.0  # shift each capture east
    poly = Polygon([
        (_CENTER_E + offset_e - _HALF, _CENTER_N - _HALF),
        (_CENTER_E + offset_e + _HALF, _CENTER_N - _HALF),
        (_CENTER_E + offset_e + _HALF, _CENTER_N + _HALF),
        (_CENTER_E + offset_e - _HALF, _CENTER_N + _HALF),
    ])
    return FootprintResult(
        footprint=poly,
        center_e=_CENTER_E + offset_e,
        center_n=_CENTER_N,
        center_lat=48.0 + idx * 0.001,
        center_lon=11.0 + idx * 0.001,
        vza_deg=vza,
        gsd_m=gsd,
        altitude_agl=25.0,
        epsg=EPSG,
    )


def _make_metadata_df(n: int = 3) -> pd.DataFrame:
    """Build a minimal metadata DataFrame with n rows."""
    return pd.DataFrame({
        "CaptureUUID": [f"uuid-{i:04d}" for i in range(n)],
        "capture_idx": [f"{i + 1:04d}" for i in range(n)],
        "RtkFlag": [50] * n,
        "nir_Irradiance": [1.2 + i * 0.1 for i in range(n)],
    })


# ---------------------------------------------------------------------------
# build_capture_geodataframe
# ---------------------------------------------------------------------------

class TestBuildCaptureGeoDataFrame:
    """Tests for the GeoDataFrame builder."""

    def test_returns_geodataframe(self):
        df = _make_metadata_df(3)
        fps = [_make_footprint_result(i) for i in range(3)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        import geopandas as gpd
        assert isinstance(gdf, gpd.GeoDataFrame)

    def test_correct_row_count(self):
        df = _make_metadata_df(5)
        fps = [_make_footprint_result(i) for i in range(5)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        assert len(gdf) == 5

    def test_crs_set(self):
        df = _make_metadata_df(2)
        fps = [_make_footprint_result(i) for i in range(2)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        assert gdf.crs is not None
        assert gdf.crs.to_epsg() == EPSG

    def test_required_columns_present(self):
        df = _make_metadata_df(2)
        fps = [_make_footprint_result(i) for i in range(2)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        required = [
            "CaptureUUID", "capture_idx", "geometry",
            "VZA_deg", "GSD_m", "center_lat", "center_lon",
            "altitude_agl", "RtkFlag",
        ]
        for col in required:
            assert col in gdf.columns, f"Missing column: {col}"

    def test_geometry_is_polygon(self):
        df = _make_metadata_df(3)
        fps = [_make_footprint_result(i) for i in range(3)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        for geom in gdf.geometry:
            assert isinstance(geom, Polygon)

    def test_with_retained_idx(self):
        """Only retained rows should appear in output."""
        df = _make_metadata_df(5)
        retained = [0, 2, 4]
        fps = [_make_footprint_result(i) for i in retained]
        gdf = build_capture_geodataframe(
            df, fps, retained_idx=retained, epsg=EPSG,
        )
        assert len(gdf) == 3
        assert list(gdf["CaptureUUID"]) == ["uuid-0000", "uuid-0002", "uuid-0004"]

    def test_mismatched_lengths_raises(self):
        """Mismatch between footprints and rows should raise ValueError."""
        df = _make_metadata_df(3)
        fps = [_make_footprint_result(0), _make_footprint_result(1)]
        with pytest.raises(ValueError, match="Mismatch"):
            build_capture_geodataframe(df, fps, epsg=EPSG)

    def test_extra_columns_included(self):
        """Extra metadata columns should be carried over."""
        df = _make_metadata_df(2)
        fps = [_make_footprint_result(i) for i in range(2)]
        gdf = build_capture_geodataframe(
            df, fps, epsg=EPSG, extra_columns=["nir_Irradiance"],
        )
        assert "nir_Irradiance" in gdf.columns
        assert abs(gdf.iloc[0]["nir_Irradiance"] - 1.2) < 0.01

    def test_extra_column_missing_silently(self):
        """Non-existent extra column should not crash."""
        df = _make_metadata_df(2)
        fps = [_make_footprint_result(i) for i in range(2)]
        gdf = build_capture_geodataframe(
            df, fps, epsg=EPSG, extra_columns=["nonexistent_col"],
        )
        assert "nonexistent_col" not in gdf.columns
        assert len(gdf) == 2

    def test_empty_input(self):
        """Empty df + empty list should return empty GeoDataFrame."""
        df = _make_metadata_df(0)
        gdf = build_capture_geodataframe(df, [], epsg=EPSG)
        assert len(gdf) == 0

    def test_values_from_footprint_result(self):
        """VZA/GSD/center values should come from FootprintResult."""
        df = _make_metadata_df(1)
        fp = _make_footprint_result(0, vza=3.5, gsd=0.012)
        gdf = build_capture_geodataframe(df, [fp], epsg=EPSG)
        assert abs(gdf.iloc[0]["VZA_deg"] - 3.5) < 1e-6
        assert abs(gdf.iloc[0]["GSD_m"] - 0.012) < 1e-6

    def test_column_order(self):
        """CaptureUUID and capture_idx should be first columns."""
        df = _make_metadata_df(2)
        fps = [_make_footprint_result(i) for i in range(2)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        cols = list(gdf.columns)
        assert cols[0] == "CaptureUUID"
        assert cols[1] == "capture_idx"
        assert cols[-1] == "geometry"


# ---------------------------------------------------------------------------
# save_geodataframe
# ---------------------------------------------------------------------------

class TestSaveGeoDataFrame:
    """Tests for saving GeoDataFrame to disk."""

    def test_save_gpkg(self, tmp_path):
        """GeoPackage file should be created."""
        df = _make_metadata_df(3)
        fps = [_make_footprint_result(i) for i in range(3)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        out = tmp_path / "test.gpkg"
        result = save_geodataframe(gdf, out)
        assert out.exists()
        assert result == out

    def test_save_roundtrip(self, tmp_path):
        """Save then load should preserve row count and CRS."""
        import geopandas as gpd

        df = _make_metadata_df(3)
        fps = [_make_footprint_result(i) for i in range(3)]
        gdf = build_capture_geodataframe(df, fps, epsg=EPSG)
        out = tmp_path / "roundtrip.gpkg"
        save_geodataframe(gdf, out)

        loaded = gpd.read_file(out)
        assert len(loaded) == 3
        assert loaded.crs.to_epsg() == EPSG


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for GeoDataFrame builder."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_geodataframe.py")
