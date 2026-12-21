"""Tests for pipeline.geolocation.capture_filter."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from pipeline.geolocation.capture_filter import (
    FilterReport,
    filter_captures_by_vza,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_metadata_df(
    vzas: list[float],
    capture_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Build a minimal metadata DataFrame with VZA_deg column."""
    n = len(vzas)
    if capture_ids is None:
        capture_ids = [f"uuid-{i:04d}" for i in range(n)]
    return pd.DataFrame({
        "CaptureUUID": capture_ids,
        "capture_idx": [f"{i + 1:04d}" for i in range(n)],
        "VZA_deg": vzas,
    })


# ---------------------------------------------------------------------------
# FilterReport dataclass
# ---------------------------------------------------------------------------

class TestFilterReport:
    """Tests for the FilterReport dataclass."""

    def test_n_retained_property(self):
        report = FilterReport(total=5, retained_idx=[0, 1, 2])
        assert report.n_retained == 3

    def test_n_excluded_property(self):
        report = FilterReport(total=5, excluded_idx=[3, 4])
        assert report.n_excluded == 2

    def test_default_empty_lists(self):
        report = FilterReport(total=0)
        assert report.retained_idx == []
        assert report.excluded_idx == []
        assert report.excluded_reasons == {}


# ---------------------------------------------------------------------------
# filter_captures_by_vza
# ---------------------------------------------------------------------------

class TestFilterCapturesByVza:
    """Tests for the VZA-based capture filter."""

    def test_all_nadir_retained(self):
        """All captures with VZA=0 should be retained."""
        df = _make_metadata_df([0.0, 0.0, 0.0, 0.0, 0.0])
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        assert report.n_retained == 5
        assert report.n_excluded == 0
        assert report.total == 5

    def test_all_oblique_excluded(self):
        """All captures with VZA=45 should be excluded."""
        df = _make_metadata_df([45.0, 45.0, 45.0])
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        assert report.n_retained == 0
        assert report.n_excluded == 3

    def test_mixed_captures(self):
        """Mix of nadir and oblique captures."""
        vzas = [0.5, 1.0, 2.0, 15.0, 45.0]
        df = _make_metadata_df(vzas)
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        assert report.n_retained == 3
        assert report.n_excluded == 2
        assert report.retained_idx == [0, 1, 2]
        assert report.excluded_idx == [3, 4]

    def test_threshold_boundary_included(self):
        """VZA exactly at threshold should be retained (<=)."""
        df = _make_metadata_df([10.0])
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        assert report.n_retained == 1
        assert report.n_excluded == 0

    def test_threshold_boundary_excluded(self):
        """VZA slightly above threshold should be excluded (>)."""
        df = _make_metadata_df([10.001])
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        assert report.n_retained == 0
        assert report.n_excluded == 1

    def test_nan_vza_excluded(self):
        """NaN VZA should be excluded with reason."""
        df = _make_metadata_df([0.0, float("nan"), 2.0])
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        assert report.n_retained == 2
        assert report.n_excluded == 1
        assert 1 in report.excluded_reasons
        assert "NaN" in report.excluded_reasons[1]

    def test_custom_threshold(self):
        """Custom VZA threshold (5.0 deg)."""
        vzas = [0.0, 3.0, 5.0, 5.1, 10.0]
        df = _make_metadata_df(vzas)
        report = filter_captures_by_vza(df, vza_max_deg=5.0)
        assert report.n_retained == 3  # 0.0, 3.0, 5.0
        assert report.n_excluded == 2  # 5.1, 10.0
        assert report.vza_threshold == 5.0

    def test_missing_column_raises(self):
        """Missing VZA column should raise KeyError."""
        df = pd.DataFrame({"CaptureUUID": ["a"], "other": [1.0]})
        with pytest.raises(KeyError, match="VZA_deg"):
            filter_captures_by_vza(df)

    def test_empty_dataframe(self):
        """Empty input should return empty report."""
        df = _make_metadata_df([])
        report = filter_captures_by_vza(df)
        assert report.total == 0
        assert report.n_retained == 0
        assert report.n_excluded == 0

    def test_report_counts_consistent(self):
        """n_retained + n_excluded must equal total."""
        vzas = [0.0, 5.0, 10.0, 15.0, 20.0, 45.0]
        df = _make_metadata_df(vzas)
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        assert report.n_retained + report.n_excluded == report.total

    def test_custom_vza_column(self):
        """Custom column name for VZA."""
        df = pd.DataFrame({
            "CaptureUUID": ["a", "b"],
            "my_vza": [5.0, 20.0],
        })
        report = filter_captures_by_vza(df, vza_max_deg=10.0, vza_column="my_vza")
        assert report.n_retained == 1
        assert report.n_excluded == 1

    def test_excluded_reasons_populated(self):
        """Each excluded capture should have a reason string."""
        vzas = [0.0, 15.0, 45.0]
        df = _make_metadata_df(vzas)
        report = filter_captures_by_vza(df, vza_max_deg=10.0)
        for idx in report.excluded_idx:
            assert idx in report.excluded_reasons
            assert isinstance(report.excluded_reasons[idx], str)
            assert len(report.excluded_reasons[idx]) > 0
