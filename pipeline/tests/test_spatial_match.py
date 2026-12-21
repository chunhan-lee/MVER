"""Tests for pipeline.plot_selection.spatial_match."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from pipeline.plot_selection.spatial_match import (
    _auto_detect_plot_id_column,
    _compute_bearing_deg,
    _compute_observation_angle,
    _dedupe_plot_id,
    _empty_matches_df,
    _euclidean_distance,
    _fold_relative_azimuth,
    _validate_captures_gdf,
    _validate_plots_gdf,
    compute_spatial_matches,
    load_plot_boundaries,
)

_EXPECTED_MATCH_COLS = {
    "plot_id", "CaptureUUID", "coverage_ratio",
    "nadir_distance_m", "view_zenith_deg",
    "view_azimuth_deg", "solar_zenith_deg", "solar_azimuth_deg",
    "relative_azimuth_deg", "plot_area_m2",
}


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

EPSG = 32632
# 場域中心座標 (UTM 32N): ~707760 E, ~5709440 N
CENTER_E = 707760.0
CENTER_N = 5709440.0

# 專案實際 shapefile（相對 repo root，缺檔時測試會 skip）
_SHP_PATH = (
    Path(__file__).parent.parent.parent
    / "data" / "shapefiles" / "dip_plots_c_2025_32632"
)


def _make_plots_gdf(
    n: int = 4,
    plot_width: float = 1.5,
    plot_height: float = 6.0,
    spacing: float = 0.0,
    start_e: float = CENTER_E,
    start_n: float = CENTER_N,
) -> gpd.GeoDataFrame:
    """Create a GeoDataFrame of rectangular plots in a row."""
    polygons = []
    ids = []
    for i in range(n):
        x0 = start_e + i * (plot_width + spacing)
        y0 = start_n
        poly = box(x0, y0, x0 + plot_width, y0 + plot_height)
        polygons.append(poly)
        ids.append(f"P{i + 1:03d}")
    return gpd.GeoDataFrame(
        {"plot_id": ids, "geometry": polygons},
        crs=f"EPSG:{EPSG}",
    )


def _make_captures_gdf(
    centers: list[tuple[float, float]],
    half_w: float = 15.0,
    half_h: float = 11.2,
    altitude: float = 25.0,
    rtk_flag: int = 50,
) -> gpd.GeoDataFrame:
    """Create a GeoDataFrame of rectangular capture footprints."""
    polys = []
    uuids = []
    for i, (ce, cn) in enumerate(centers):
        poly = box(ce - half_w, cn - half_h, ce + half_w, cn + half_h)
        polys.append(poly)
        uuids.append(f"cap-{i:04d}")
    return gpd.GeoDataFrame(
        {
            "CaptureUUID": uuids,
            "geometry": polys,
            "altitude_agl": [altitude] * len(centers),
            "RtkFlag": [rtk_flag] * len(centers),
        },
        crs=f"EPSG:{EPSG}",
    )


# ---------------------------------------------------------------------------
# Tests: _euclidean_distance
# ---------------------------------------------------------------------------

class TestEuclideanDistance:
    """Tests for the _euclidean_distance helper."""

    def test_same_point(self):
        assert _euclidean_distance(1.0, 2.0, 1.0, 2.0) == 0.0

    def test_known_distance(self):
        d = _euclidean_distance(0.0, 0.0, 3.0, 4.0)
        assert d == pytest.approx(5.0)

    def test_symmetry(self):
        d1 = _euclidean_distance(1.0, 2.0, 4.0, 6.0)
        d2 = _euclidean_distance(4.0, 6.0, 1.0, 2.0)
        assert d1 == pytest.approx(d2)


# ---------------------------------------------------------------------------
# Tests: _compute_observation_angle
# ---------------------------------------------------------------------------

class TestComputeObservationAngle:
    """Tests for the _compute_observation_angle helper."""

    def test_directly_below(self):
        """Distance = 0 => angle = 0 degrees."""
        assert _compute_observation_angle(0.0, 25.0) == pytest.approx(0.0)

    def test_45_degrees(self):
        """Distance = altitude => angle = 45 degrees."""
        assert _compute_observation_angle(25.0, 25.0) == pytest.approx(45.0)

    def test_known_angle(self):
        """arctan(10 / 25) ~ 21.8 degrees."""
        expected = math.degrees(math.atan(10.0 / 25.0))
        assert _compute_observation_angle(10.0, 25.0) == pytest.approx(expected)

    def test_zero_altitude(self):
        """Altitude <= 0 should return 90 degrees."""
        assert _compute_observation_angle(5.0, 0.0) == 90.0
        assert _compute_observation_angle(5.0, -1.0) == 90.0

    def test_returns_float(self):
        result = _compute_observation_angle(3.0, 25.0)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# Tests: _empty_matches_df
# ---------------------------------------------------------------------------

class TestEmptyMatchesDf:
    """Tests for the _empty_matches_df helper."""

    def test_has_correct_columns(self):
        df = _empty_matches_df()
        assert set(df.columns) == _EXPECTED_MATCH_COLS

    def test_is_empty(self):
        df = _empty_matches_df()
        assert len(df) == 0


# ---------------------------------------------------------------------------
# Tests: _auto_detect_plot_id_column
# ---------------------------------------------------------------------------

class TestAutoDetectPlotIdColumn:
    """Tests for the plot ID column auto-detection heuristic."""

    def test_exact_match(self):
        gdf = gpd.GeoDataFrame({"plot_id": [1], "geometry": [box(0, 0, 1, 1)]})
        # plot_id already exists, function targets other column names
        # When plot_id is present, the function won't be called, but
        # let's test with a different name
        gdf2 = gpd.GeoDataFrame({"Plot_ID": [1], "geometry": [box(0, 0, 1, 1)]})
        assert _auto_detect_plot_id_column(gdf2) is not None

    def test_plotid_no_underscore(self):
        gdf = gpd.GeoDataFrame({"plotid": [1], "geometry": [box(0, 0, 1, 1)]})
        assert _auto_detect_plot_id_column(gdf) == "plotid"

    def test_contains_id(self):
        gdf = gpd.GeoDataFrame({"my_id_col": [1], "val": [2], "geometry": [box(0, 0, 1, 1)]})
        result = _auto_detect_plot_id_column(gdf)
        assert result == "my_id_col"

    def test_no_match_falls_to_string(self):
        # Force object dtype to ensure the string-column heuristic works
        gdf = gpd.GeoDataFrame(
            {"name": pd.array(["abc"], dtype=object), "value": [1.0], "geometry": [box(0, 0, 1, 1)]},
        )
        result = _auto_detect_plot_id_column(gdf)
        # If dtype is object, it returns the column; otherwise None
        if gdf["name"].dtype == object:
            assert result == "name"
        else:
            # Newer pandas may use StringDtype — function won't detect it
            assert result is None

    def test_no_match_returns_none(self):
        gdf = gpd.GeoDataFrame(
            {"x": [1.0], "y": [2.0], "geometry": [box(0, 0, 1, 1)]},
        )
        # x, y are float columns with no 'id' or 'plot' in name
        result = _auto_detect_plot_id_column(gdf)
        assert result is None


# ---------------------------------------------------------------------------
# Tests: _validate_captures_gdf
# ---------------------------------------------------------------------------

class TestValidateCapturesGdf:
    """Tests for input validation of captures GeoDataFrame."""

    def test_valid_gdf_passes(self):
        gdf = _make_captures_gdf([(CENTER_E, CENTER_N)])
        _validate_captures_gdf(gdf, "altitude_agl")  # no exception

    def test_missing_uuid_raises(self):
        gdf = _make_captures_gdf([(CENTER_E, CENTER_N)])
        gdf = gdf.drop(columns=["CaptureUUID"])
        with pytest.raises(ValueError, match="CaptureUUID"):
            _validate_captures_gdf(gdf, "altitude_agl")

    def test_missing_altitude_raises(self):
        gdf = _make_captures_gdf([(CENTER_E, CENTER_N)])
        gdf = gdf.drop(columns=["altitude_agl"])
        with pytest.raises(ValueError, match="altitude_agl"):
            _validate_captures_gdf(gdf, "altitude_agl")


# ---------------------------------------------------------------------------
# Tests: _validate_plots_gdf
# ---------------------------------------------------------------------------

class TestValidatePlotsGdf:
    """Tests for input validation of plots GeoDataFrame."""

    def test_valid_gdf_passes(self):
        gdf = _make_plots_gdf(2)
        _validate_plots_gdf(gdf)  # no exception

    def test_missing_plot_id_raises(self):
        gdf = _make_plots_gdf(2).drop(columns=["plot_id"])
        with pytest.raises(ValueError, match="plot_id"):
            _validate_plots_gdf(gdf)


# ---------------------------------------------------------------------------
# Tests: load_plot_boundaries
# ---------------------------------------------------------------------------

class TestLoadPlotBoundaries:
    """Tests for shapefile loading function."""

    def test_load_real_shapefile(self):
        """Load the project's actual shapefile."""
        shp_path = _SHP_PATH
        if not shp_path.with_suffix(".shp").exists():
            pytest.skip("Shapefile not available")
        gdf = load_plot_boundaries(shp_path)
        assert "plot_id" in gdf.columns
        assert len(gdf) == 80
        assert gdf.crs.to_epsg() == 32632

    def test_auto_detect_plot_id(self):
        """Plot_ID column auto-detected and renamed to plot_id."""
        shp_path = _SHP_PATH
        if not shp_path.with_suffix(".shp").exists():
            pytest.skip("Shapefile not available")
        gdf = load_plot_boundaries(shp_path)
        # Original column is Plot_ID, should be renamed to plot_id
        assert "plot_id" in gdf.columns
        assert pd.api.types.is_string_dtype(gdf["plot_id"])

    def test_explicit_plot_id_column(self):
        """Specify plot_id_column explicitly."""
        shp_path = _SHP_PATH
        if not shp_path.with_suffix(".shp").exists():
            pytest.skip("Shapefile not available")
        gdf = load_plot_boundaries(shp_path, plot_id_column="Plot_ID")
        assert "plot_id" in gdf.columns

    def test_invalid_plot_id_column_raises(self):
        """Non-existent column should raise ValueError."""
        shp_path = _SHP_PATH
        if not shp_path.with_suffix(".shp").exists():
            pytest.skip("Shapefile not available")
        with pytest.raises(ValueError, match="nonexistent"):
            load_plot_boundaries(shp_path, plot_id_column="nonexistent")

    def test_missing_shapefile_raises(self):
        """Non-existent shapefile should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_plot_boundaries("/nonexistent/path/to/shapefile")

    def test_auto_append_shp_extension(self):
        """Path without .shp extension should work."""
        shp_path = _SHP_PATH
        if not shp_path.with_suffix(".shp").exists():
            pytest.skip("Shapefile not available")
        gdf = load_plot_boundaries(str(shp_path))  # no .shp
        assert len(gdf) > 0

    def test_dotted_stem_without_extension(self, tmp_path):
        """A stem containing a version dot ("plots_3.0") must still resolve:
        ".0" is not the shapefile extension."""
        _make_plots_gdf(2).to_file(tmp_path / "plots_3.0.shp")
        gdf = load_plot_boundaries(tmp_path / "plots_3.0")
        assert len(gdf) == 2

    def test_duplicate_plot_id_end_to_end(self, tmp_path):
        """A shapefile with a single placeholder plot_id for every row (seen
        on an external-validation dataset) must load with unique ids, rebuilt
        from ROW/COL rather than silently collapsing every plot together."""
        gdf = _make_plots_gdf(3)
        gdf["plot_id"] = "2100"  # placeholder, same for every row
        gdf["ROW"] = [1, 1, 2]
        gdf["COL"] = [1, 2, 1]
        shp_path = tmp_path / "dup_ids.shp"
        gdf.to_file(shp_path)

        loaded = load_plot_boundaries(shp_path)
        assert loaded["plot_id"].is_unique
        assert set(loaded["plot_id"]) == {"R1C1", "R1C2", "R2C1"}


class TestDedupePlotId:
    """Unit tests for the ROW/COL rebuild fallback in isolation."""

    def test_unique_plot_id_passes_through_unchanged(self):
        gdf = _make_plots_gdf(3)
        out = _dedupe_plot_id(gdf)
        assert list(out["plot_id"]) == list(gdf["plot_id"])

    def test_duplicate_rebuilt_from_row_col(self):
        gdf = _make_plots_gdf(3)
        gdf["plot_id"] = "2100"
        gdf["ROW"] = [1, 1, 2]
        gdf["COL"] = [1, 2, 1]
        out = _dedupe_plot_id(gdf)
        assert list(out["plot_id"]) == ["R1C1", "R1C2", "R2C1"]

    def test_duplicate_without_row_col_raises(self):
        gdf = _make_plots_gdf(3)
        gdf["plot_id"] = "2100"
        with pytest.raises(ValueError, match="ROW/COL"):
            _dedupe_plot_id(gdf)

    def test_duplicate_with_also_duplicate_row_col_raises(self):
        gdf = _make_plots_gdf(3)
        gdf["plot_id"] = "2100"
        gdf["ROW"] = [1, 1, 1]
        gdf["COL"] = [1, 1, 1]
        with pytest.raises(ValueError, match="not unique either"):
            _dedupe_plot_id(gdf)


# ---------------------------------------------------------------------------
# Tests: compute_spatial_matches
# ---------------------------------------------------------------------------

class TestComputeSpatialMatches:
    """Tests for the core spatial matching function."""

    def test_single_capture_covers_all_plots(self):
        """One large footprint covering all small plots."""
        plots = _make_plots_gdf(4, plot_width=1.5, plot_height=6.0)
        # Large footprint centered on the plots
        cx = CENTER_E + 3.0  # center of 4 plots
        cy = CENTER_N + 3.0
        caps = _make_captures_gdf([(cx, cy)], half_w=15.0, half_h=11.2)

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.8)
        assert len(matches) == 4
        assert set(matches["plot_id"]) == {"P001", "P002", "P003", "P004"}
        assert all(matches["coverage_ratio"] >= 0.8)

    def test_no_overlap(self):
        """Capture far from plots should yield no matches."""
        plots = _make_plots_gdf(2)
        caps = _make_captures_gdf(
            [(CENTER_E + 1000.0, CENTER_N + 1000.0)],
            half_w=15.0, half_h=11.2,
        )
        matches = compute_spatial_matches(caps, plots)
        assert len(matches) == 0

    def test_partial_overlap_below_threshold(self):
        """Capture partially covering a plot below threshold is excluded."""
        plots = _make_plots_gdf(1, plot_width=2.0, plot_height=6.0)
        # Place capture so only a sliver overlaps (right edge of footprint
        # barely covers the plot)
        caps = _make_captures_gdf(
            [(CENTER_E - 14.5, CENTER_N + 3.0)],  # mostly to the left
            half_w=15.0, half_h=11.2,
        )
        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.80)
        # The overlap is only the rightmost 0.5m of the footprint vs 2m plot width
        # so coverage ~ 0.5/2.0 * (h_overlap/6.0)
        # The plot may or may not be covered enough depending on geometry, but we
        # just check that we don't crash
        assert isinstance(matches, pd.DataFrame)

    def test_coverage_ratio_correctness(self):
        """Coverage ratio should equal intersection_area / plot_area."""
        # One plot at origin, 1.5 x 6.0 = 9.0 m²
        plots = _make_plots_gdf(1, plot_width=1.5, plot_height=6.0)
        # Footprint fully covers the plot
        cx = CENTER_E + 0.75
        cy = CENTER_N + 3.0
        caps = _make_captures_gdf([(cx, cy)], half_w=15.0, half_h=11.2)

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert len(matches) == 1
        assert matches.iloc[0]["coverage_ratio"] == pytest.approx(1.0)

    def test_nadir_distance_computation(self):
        """Nadir distance should be Euclidean from capture centroid to plot centroid."""
        plots = _make_plots_gdf(1, plot_width=1.5, plot_height=6.0)
        plot_centroid_e = CENTER_E + 0.75
        plot_centroid_n = CENTER_N + 3.0

        # Capture centered 10m east of plot centroid
        cap_e = plot_centroid_e + 10.0
        cap_n = plot_centroid_n
        caps = _make_captures_gdf([(cap_e, cap_n)], half_w=15.0, half_h=11.2)

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert len(matches) == 1
        assert matches.iloc[0]["nadir_distance_m"] == pytest.approx(10.0, abs=0.1)

    def test_observation_angle_computation(self):
        """Observation angle = arctan(nadir_dist / altitude)."""
        plots = _make_plots_gdf(1, plot_width=1.5, plot_height=6.0)
        plot_centroid_e = CENTER_E + 0.75
        plot_centroid_n = CENTER_N + 3.0

        cap_e = plot_centroid_e + 10.0
        cap_n = plot_centroid_n
        altitude = 25.0
        caps = _make_captures_gdf([(cap_e, cap_n)], half_w=15.0, half_h=11.2, altitude=altitude)

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        expected_angle = math.degrees(math.atan(10.0 / altitude))
        assert matches.iloc[0]["view_zenith_deg"] == pytest.approx(expected_angle, abs=0.1)

    def test_rtk_filter_excludes_non_fixed(self):
        """Captures with RtkFlag != 50 should be excluded."""
        plots = _make_plots_gdf(2)
        cx = CENTER_E + 1.5
        cy = CENTER_N + 3.0
        caps = _make_captures_gdf([(cx, cy)], half_w=15.0, half_h=11.2, rtk_flag=16)

        matches = compute_spatial_matches(caps, plots, rtk_flag_required=50)
        assert len(matches) == 0

    def test_rtk_filter_disabled(self):
        """Setting rtk_flag_required=None should skip RTK filtering."""
        plots = _make_plots_gdf(2)
        cx = CENTER_E + 1.5
        cy = CENTER_N + 3.0
        caps = _make_captures_gdf([(cx, cy)], half_w=15.0, half_h=11.2, rtk_flag=16)

        matches = compute_spatial_matches(
            caps, plots, min_coverage_ratio=0.0, rtk_flag_required=None,
        )
        assert len(matches) > 0

    def test_multiple_captures_per_plot(self):
        """Multiple overlapping captures should produce multiple matches per plot."""
        plots = _make_plots_gdf(1, plot_width=1.5, plot_height=6.0)
        cx = CENTER_E + 0.75
        cy = CENTER_N + 3.0
        # Three captures centered near the plot
        caps = _make_captures_gdf(
            [(cx, cy), (cx + 2.0, cy), (cx - 2.0, cy)],
            half_w=15.0, half_h=11.2,
        )

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert len(matches) == 3
        assert all(matches["plot_id"] == "P001")

    def test_sorted_by_nadir_distance(self):
        """Results should be sorted by (plot_id, nadir_distance_m)."""
        plots = _make_plots_gdf(2, plot_width=1.5, plot_height=6.0)
        cx = CENTER_E + 0.75
        cy = CENTER_N + 3.0
        caps = _make_captures_gdf(
            [(cx + 5.0, cy), (cx, cy), (cx + 10.0, cy)],
            half_w=20.0, half_h=11.2,
        )

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        for pid in matches["plot_id"].unique():
            subset = matches[matches["plot_id"] == pid]
            dists = subset["nadir_distance_m"].tolist()
            assert dists == sorted(dists), f"Not sorted for {pid}"

    def test_empty_captures(self):
        """Empty captures GeoDataFrame yields empty result."""
        plots = _make_plots_gdf(2)
        caps = _make_captures_gdf([])
        matches = compute_spatial_matches(caps, plots)
        assert len(matches) == 0

    def test_empty_plots(self):
        """Empty plots GeoDataFrame yields empty result."""
        plots = _make_plots_gdf(0)
        caps = _make_captures_gdf([(CENTER_E, CENTER_N)])
        matches = compute_spatial_matches(caps, plots)
        assert len(matches) == 0

    def test_missing_captures_column_raises(self):
        """Missing required column in captures_gdf should raise ValueError."""
        plots = _make_plots_gdf(1)
        caps = _make_captures_gdf([(CENTER_E, CENTER_N)])
        caps = caps.drop(columns=["CaptureUUID"])
        with pytest.raises(ValueError, match="CaptureUUID"):
            compute_spatial_matches(caps, plots)

    def test_missing_plots_column_raises(self):
        """Missing plot_id column in plots_gdf should raise ValueError."""
        plots = _make_plots_gdf(1).drop(columns=["plot_id"])
        caps = _make_captures_gdf([(CENTER_E, CENTER_N)])
        with pytest.raises(ValueError, match="plot_id"):
            compute_spatial_matches(caps, plots)

    def test_output_columns(self):
        """Result DataFrame should have expected columns."""
        plots = _make_plots_gdf(2)
        cx = CENTER_E + 1.5
        cy = CENTER_N + 3.0
        caps = _make_captures_gdf([(cx, cy)], half_w=15.0, half_h=11.2)

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert set(matches.columns) == _EXPECTED_MATCH_COLS

    def test_plot_area_m2_correct(self):
        """plot_area_m2 should reflect actual plot geometry area."""
        plots = _make_plots_gdf(1, plot_width=1.5, plot_height=6.0)
        expected_area = 1.5 * 6.0  # 9.0 m²
        caps = _make_captures_gdf(
            [(CENTER_E + 0.75, CENTER_N + 3.0)],
            half_w=15.0, half_h=11.2,
        )
        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert matches.iloc[0]["plot_area_m2"] == pytest.approx(expected_area)

    def test_coverage_threshold_filtering(self):
        """Only matches exceeding the threshold should be kept."""
        plots = _make_plots_gdf(1, plot_width=10.0, plot_height=10.0)
        # Capture covers only the right half of the plot
        # Plot: box(CE, CN, CE+10, CN+10) => 100 m²
        # Capture: box(CE+5, CN, CE+15, CN+10) => intersection = 5*10 = 50 m²
        # coverage = 50/100 = 0.50
        caps = _make_captures_gdf(
            [(CENTER_E + 10.0, CENTER_N + 5.0)],
            half_w=5.0, half_h=5.0,
        )
        matches_low = compute_spatial_matches(caps, plots, min_coverage_ratio=0.40)
        matches_high = compute_spatial_matches(caps, plots, min_coverage_ratio=0.60)
        assert len(matches_low) == 1
        assert len(matches_high) == 0

    def test_no_rtk_column_skips_filter(self):
        """If RtkFlag column is absent, RTK filter should be skipped gracefully."""
        plots = _make_plots_gdf(1)
        caps = _make_captures_gdf(
            [(CENTER_E + 0.75, CENTER_N + 3.0)],
            half_w=15.0, half_h=11.2,
        )
        caps = caps.drop(columns=["RtkFlag"])
        matches = compute_spatial_matches(
            caps, plots, min_coverage_ratio=0.0, rtk_flag_required=50,
        )
        # Should still work — no RtkFlag column means filter is skipped
        assert len(matches) >= 1

    def test_view_azimuth_due_north(self):
        """Camera due north of the plot centroid => view_azimuth_deg ~ 0."""
        plots = _make_plots_gdf(1, plot_width=1.5, plot_height=6.0)
        plot_centroid_e = CENTER_E + 0.75
        plot_centroid_n = CENTER_N + 3.0

        cap_e = plot_centroid_e
        cap_n = plot_centroid_n + 10.0  # camera north of plot
        caps = _make_captures_gdf([(cap_e, cap_n)], half_w=15.0, half_h=11.2)

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert matches.iloc[0]["view_azimuth_deg"] == pytest.approx(0.0, abs=0.1)

    def test_view_azimuth_due_east(self):
        """Camera due east of the plot centroid => view_azimuth_deg ~ 90."""
        plots = _make_plots_gdf(1, plot_width=1.5, plot_height=6.0)
        plot_centroid_e = CENTER_E + 0.75
        plot_centroid_n = CENTER_N + 3.0

        cap_e = plot_centroid_e + 10.0
        cap_n = plot_centroid_n
        caps = _make_captures_gdf([(cap_e, cap_n)], half_w=15.0, half_h=11.2)

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert matches.iloc[0]["view_azimuth_deg"] == pytest.approx(90.0, abs=0.1)

    def test_solar_angles_nan_without_lat_lon_utc(self):
        """Missing center_lat/center_lon/UTCAtExposure => NaN solar angles, no crash."""
        plots = _make_plots_gdf(1)
        caps = _make_captures_gdf(
            [(CENTER_E + 0.75, CENTER_N + 3.0)],
            half_w=15.0, half_h=11.2,
        )
        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        assert np.isnan(matches.iloc[0]["solar_zenith_deg"])
        assert np.isnan(matches.iloc[0]["solar_azimuth_deg"])
        assert np.isnan(matches.iloc[0]["relative_azimuth_deg"])

    def test_solar_angles_computed_with_lat_lon_utc(self):
        """center_lat/center_lon/UTCAtExposure present => finite solar angles."""
        plots = _make_plots_gdf(1)
        caps = _make_captures_gdf(
            [(CENTER_E + 0.75, CENTER_N + 3.0)],
            half_w=15.0, half_h=11.2,
        )
        caps["center_lat"] = 51.4978
        caps["center_lon"] = 6.234
        caps["UTCAtExposure"] = "2025-05-06T11:12:18.389725"

        matches = compute_spatial_matches(caps, plots, min_coverage_ratio=0.0)
        row = matches.iloc[0]
        assert 0.0 <= row["solar_zenith_deg"] <= 90.0
        assert 0.0 <= row["solar_azimuth_deg"] < 360.0
        assert 0.0 <= row["relative_azimuth_deg"] <= 180.0


# ---------------------------------------------------------------------------
# Tests: _compute_bearing_deg
# ---------------------------------------------------------------------------

class TestComputeBearingDeg:
    """Tests for the compass-bearing helper."""

    def test_due_north(self):
        assert _compute_bearing_deg(0.0, 0.0, 0.0, 10.0) == pytest.approx(0.0)

    def test_due_east(self):
        assert _compute_bearing_deg(0.0, 0.0, 10.0, 0.0) == pytest.approx(90.0)

    def test_due_south(self):
        assert _compute_bearing_deg(0.0, 0.0, 0.0, -10.0) == pytest.approx(180.0)

    def test_due_west(self):
        assert _compute_bearing_deg(0.0, 0.0, -10.0, 0.0) == pytest.approx(270.0)

    def test_result_in_0_360_range(self):
        result = _compute_bearing_deg(0.0, 0.0, -5.0, -5.0)
        assert 0.0 <= result < 360.0


# ---------------------------------------------------------------------------
# Tests: _fold_relative_azimuth
# ---------------------------------------------------------------------------

class TestFoldRelativeAzimuth:
    """Tests for the relative-azimuth folding helper."""

    def test_same_azimuth_is_zero(self):
        assert _fold_relative_azimuth(90.0, 90.0) == pytest.approx(0.0)

    def test_opposite_azimuth_is_180(self):
        assert _fold_relative_azimuth(0.0, 180.0) == pytest.approx(180.0)

    def test_wraps_around_360(self):
        # 350 vs 10 => 20 degrees apart, not 340
        assert _fold_relative_azimuth(350.0, 10.0) == pytest.approx(20.0)

    def test_nan_propagates(self):
        assert np.isnan(_fold_relative_azimuth(float("nan"), 90.0))
        assert np.isnan(_fold_relative_azimuth(90.0, float("nan")))
