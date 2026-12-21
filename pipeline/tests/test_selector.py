"""Tests for pipeline.plot_selection.selector."""

from __future__ import annotations

import pandas as pd
import pytest

from pipeline.plot_selection.selector import (
    CoverageReport,
    _empty_assignment_df,
    _pick_best_capture,
    _validate_matches_df,
    build_coverage_report,
    select_representative_captures,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_matches_df(
    rows: list[dict],
) -> pd.DataFrame:
    """Build a matches DataFrame from a list of row dicts."""
    if not rows:
        return pd.DataFrame(columns=[
            "plot_id", "CaptureUUID", "coverage_ratio",
            "nadir_distance_m", "view_zenith_deg", "plot_area_m2",
        ])
    return pd.DataFrame(rows)


def _row(
    plot_id: str = "P001",
    uuid: str = "cap-0000",
    nadir: float = 5.0,
    obs_angle: float = 11.3,
    coverage: float = 1.0,
    area: float = 9.0,
) -> dict:
    """Shorthand for a single match row."""
    return {
        "plot_id": plot_id,
        "CaptureUUID": uuid,
        "nadir_distance_m": nadir,
        "view_zenith_deg": obs_angle,
        "coverage_ratio": coverage,
        "plot_area_m2": area,
    }


# ---------------------------------------------------------------------------
# Tests: _validate_matches_df
# ---------------------------------------------------------------------------

class TestValidateMatchesDf:
    """Tests for input validation."""

    def test_valid_df_passes(self):
        df = _make_matches_df([_row()])
        _validate_matches_df(df)  # no exception

    def test_missing_column_raises(self):
        df = _make_matches_df([_row()]).drop(columns=["CaptureUUID"])
        with pytest.raises(ValueError, match="CaptureUUID"):
            _validate_matches_df(df)

    def test_empty_df_passes(self):
        df = _make_matches_df([])
        _validate_matches_df(df)  # no exception (columns present)


# ---------------------------------------------------------------------------
# Tests: _empty_assignment_df
# ---------------------------------------------------------------------------

class TestEmptyAssignmentDf:
    """Tests for the empty assignment DataFrame factory."""

    def test_has_correct_columns(self):
        df = _empty_assignment_df()
        expected = {
            "plot_id", "representative_capture_uuid",
            "nadir_distance_m", "view_zenith_deg",
            "pixel_vza_deg", "coverage_ratio", "n_qualified_captures",
        }
        assert set(df.columns) == expected

    def test_is_empty(self):
        assert len(_empty_assignment_df()) == 0


# ---------------------------------------------------------------------------
# Tests: _pick_best_capture
# ---------------------------------------------------------------------------

class TestPickBestCapture:
    """Tests for the per-plot best capture picker."""

    def test_single_candidate(self):
        df = _make_matches_df([_row(uuid="cap-A", nadir=3.0)])
        best = _pick_best_capture(df, nadir_tie_tolerance_m=1.0, use_pixel_vza=False)
        assert best["CaptureUUID"] == "cap-A"

    def test_picks_smallest_nadir(self):
        df = _make_matches_df([
            _row(uuid="cap-A", nadir=10.0, coverage=1.0),
            _row(uuid="cap-B", nadir=3.0, coverage=0.9),
            _row(uuid="cap-C", nadir=7.0, coverage=1.0),
        ])
        best = _pick_best_capture(df, nadir_tie_tolerance_m=1.0, use_pixel_vza=False)
        assert best["CaptureUUID"] == "cap-B"

    def test_tie_break_by_coverage(self):
        """When nadir distances are within tolerance, prefer higher coverage."""
        df = _make_matches_df([
            _row(uuid="cap-A", nadir=5.0, coverage=0.85),
            _row(uuid="cap-B", nadir=5.5, coverage=0.99),  # within 1m, higher cov
        ])
        best = _pick_best_capture(df, nadir_tie_tolerance_m=1.0, use_pixel_vza=False)
        assert best["CaptureUUID"] == "cap-B"

    def test_no_tie_break_beyond_tolerance(self):
        """If nadir diff > tolerance, always pick smallest nadir."""
        df = _make_matches_df([
            _row(uuid="cap-A", nadir=5.0, coverage=0.85),
            _row(uuid="cap-B", nadir=7.0, coverage=0.99),  # diff=2m > 1m
        ])
        best = _pick_best_capture(df, nadir_tie_tolerance_m=1.0, use_pixel_vza=False)
        assert best["CaptureUUID"] == "cap-A"

    def test_tie_break_same_coverage(self):
        """If nadir within tolerance and same coverage, first (smaller nadir) wins."""
        df = _make_matches_df([
            _row(uuid="cap-A", nadir=5.0, coverage=0.90),
            _row(uuid="cap-B", nadir=5.3, coverage=0.90),
        ])
        best = _pick_best_capture(df, nadir_tie_tolerance_m=1.0, use_pixel_vza=False)
        assert best["CaptureUUID"] == "cap-A"


# ---------------------------------------------------------------------------
# Tests: select_representative_captures
# ---------------------------------------------------------------------------

class TestSelectRepresentativeCaptures:
    """Tests for the main selection function."""

    def test_one_plot_one_capture(self):
        df = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A", nadir=5.0),
        ])
        result = select_representative_captures(df)
        assert len(result) == 1
        assert result.iloc[0]["plot_id"] == "P001"
        assert result.iloc[0]["representative_capture_uuid"] == "cap-A"
        assert result.iloc[0]["n_qualified_captures"] == 1

    def test_one_plot_multiple_captures(self):
        df = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A", nadir=8.0),
            _row(plot_id="P001", uuid="cap-B", nadir=3.0),
            _row(plot_id="P001", uuid="cap-C", nadir=12.0),
        ])
        result = select_representative_captures(df)
        assert len(result) == 1
        assert result.iloc[0]["representative_capture_uuid"] == "cap-B"
        assert result.iloc[0]["n_qualified_captures"] == 3

    def test_multiple_plots(self):
        df = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A", nadir=5.0),
            _row(plot_id="P001", uuid="cap-B", nadir=3.0),
            _row(plot_id="P002", uuid="cap-A", nadir=7.0),
            _row(plot_id="P002", uuid="cap-C", nadir=2.0),
            _row(plot_id="P003", uuid="cap-B", nadir=6.0),
        ])
        result = select_representative_captures(df)
        assert len(result) == 3
        assert list(result["plot_id"]) == ["P001", "P002", "P003"]
        # P001 -> cap-B (nadir=3), P002 -> cap-C (nadir=2), P003 -> cap-B
        assert result[result["plot_id"] == "P001"].iloc[0]["representative_capture_uuid"] == "cap-B"
        assert result[result["plot_id"] == "P002"].iloc[0]["representative_capture_uuid"] == "cap-C"

    def test_output_columns(self):
        df = _make_matches_df([_row()])
        result = select_representative_captures(df)
        expected = {
            "plot_id", "representative_capture_uuid",
            "nadir_distance_m", "view_zenith_deg",
            "pixel_vza_deg", "coverage_ratio", "n_qualified_captures",
        }
        assert set(result.columns) == expected

    def test_empty_matches(self):
        df = _make_matches_df([])
        result = select_representative_captures(df)
        assert len(result) == 0

    def test_sorted_by_plot_id(self):
        df = _make_matches_df([
            _row(plot_id="P003", uuid="cap-A", nadir=5.0),
            _row(plot_id="P001", uuid="cap-B", nadir=3.0),
            _row(plot_id="P002", uuid="cap-C", nadir=4.0),
        ])
        result = select_representative_captures(df)
        assert list(result["plot_id"]) == ["P001", "P002", "P003"]

    def test_nadir_distance_propagated(self):
        """Best capture's nadir distance should appear in the output."""
        df = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A", nadir=3.5, obs_angle=8.0),
        ])
        result = select_representative_captures(df)
        assert result.iloc[0]["nadir_distance_m"] == pytest.approx(3.5)
        assert result.iloc[0]["view_zenith_deg"] == pytest.approx(8.0)

    def test_missing_column_raises(self):
        df = pd.DataFrame({"plot_id": ["P001"], "some_col": [1]})
        with pytest.raises(ValueError, match="missing required columns"):
            select_representative_captures(df)

    def test_custom_tie_tolerance(self):
        """With a large tie tolerance, coverage should dominate."""
        df = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A", nadir=5.0, coverage=0.80),
            _row(plot_id="P001", uuid="cap-B", nadir=8.0, coverage=0.99),
        ])
        # tolerance=10m => diff=3m < 10m => tie-break by coverage
        result = select_representative_captures(df, nadir_tie_tolerance_m=10.0)
        assert result.iloc[0]["representative_capture_uuid"] == "cap-B"


# ---------------------------------------------------------------------------
# Tests: build_coverage_report
# ---------------------------------------------------------------------------

class TestBuildCoverageReport:
    """Tests for the coverage report builder."""

    def test_all_plots_matched(self):
        all_ids = ["P001", "P002", "P003"]
        matches = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A"),
            _row(plot_id="P002", uuid="cap-A"),
            _row(plot_id="P002", uuid="cap-B"),
            _row(plot_id="P003", uuid="cap-C"),
        ])
        report = build_coverage_report(matches, all_ids)
        assert report.n_plots_total == 3
        assert report.n_plots_matched == 3
        assert report.n_plots_unmatched == 0
        assert report.unmatched_plot_ids == []

    def test_some_plots_unmatched(self):
        all_ids = ["P001", "P002", "P003", "P004"]
        matches = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A"),
            _row(plot_id="P003", uuid="cap-B"),
        ])
        report = build_coverage_report(matches, all_ids)
        assert report.n_plots_total == 4
        assert report.n_plots_matched == 2
        assert report.n_plots_unmatched == 2
        assert set(report.unmatched_plot_ids) == {"P002", "P004"}

    def test_qualified_counts(self):
        all_ids = ["P001", "P002"]
        matches = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A"),
            _row(plot_id="P001", uuid="cap-B"),
            _row(plot_id="P001", uuid="cap-C"),
            _row(plot_id="P002", uuid="cap-A"),
        ])
        report = build_coverage_report(matches, all_ids)
        assert report.qualified_counts["P001"] == 3
        assert report.qualified_counts["P002"] == 1

    def test_min_nadir_distances(self):
        all_ids = ["P001"]
        matches = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A", nadir=10.0),
            _row(plot_id="P001", uuid="cap-B", nadir=3.0),
            _row(plot_id="P001", uuid="cap-C", nadir=7.0),
        ])
        report = build_coverage_report(matches, all_ids)
        assert report.min_nadir_distances["P001"] == pytest.approx(3.0)

    def test_empty_matches(self):
        all_ids = ["P001", "P002"]
        matches = _make_matches_df([])
        report = build_coverage_report(matches, all_ids)
        assert report.n_plots_total == 2
        assert report.n_plots_matched == 0
        assert report.n_plots_unmatched == 2
        assert len(report.qualified_counts) == 0

    def test_frozen_dataclass(self):
        report = CoverageReport(
            n_plots_total=5,
            n_plots_matched=3,
            n_plots_unmatched=2,
        )
        with pytest.raises(AttributeError):
            report.n_plots_total = 10  # type: ignore[misc]

    def test_ids_as_series(self):
        """all_plot_ids can be a pd.Series."""
        all_ids = pd.Series(["P001", "P002"])
        matches = _make_matches_df([
            _row(plot_id="P001", uuid="cap-A"),
        ])
        report = build_coverage_report(matches, all_ids)
        assert report.n_plots_total == 2
        assert report.n_plots_unmatched == 1
