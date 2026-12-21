"""Tests for pipeline.outlier_filter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.outlier_filter import (
    OutlierFilterResult,
    _iqr_bounds,
    replace_outliers_with_nan,
)


# ---------------------------------------------------------------------------
# Tests: _iqr_bounds
# ---------------------------------------------------------------------------

class TestIqrBounds:
    """Tests for the IQR bounds helper."""

    def test_too_few_samples_returns_none(self):
        assert _iqr_bounds(np.array([1.0, 2.0, 3.0]), 1.5) is None

    def test_zero_iqr_returns_none(self):
        assert _iqr_bounds(np.full(10, 5.0), 1.5) is None

    def test_known_bounds(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        bounds = _iqr_bounds(values, 1.5)
        assert bounds is not None
        lower, upper = bounds
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        assert lower == pytest.approx(q1 - 1.5 * iqr)
        assert upper == pytest.approx(q3 + 1.5 * iqr)


# ---------------------------------------------------------------------------
# Tests: replace_outliers_with_nan
# ---------------------------------------------------------------------------

def _make_df(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "plot_id": [f"P{i:03d}" for i in range(len(values))],
        "ndvi": values,
    })


class TestReplaceOutliersWithNan:
    """Tests for the public outlier-replacement API."""

    def test_extreme_outlier_replaced(self):
        values = [0.5, 0.51, 0.52, 0.53, 0.49, 0.48, 0.50, 0.52, 99.0]
        result = replace_outliers_with_nan(_make_df(values), ["ndvi"])
        assert np.isnan(result.filtered_df["ndvi"].iloc[-1])
        # 其餘值保持不變
        assert result.filtered_df["ndvi"].iloc[:-1].notna().all()
        assert len(result.summary_df) == 1
        assert result.summary_df["n_outliers"].iloc[0] == 1
        assert "P008" in result.summary_df["plot_ids"].iloc[0]

    def test_clean_data_unchanged(self):
        values = [0.5, 0.51, 0.52, 0.53, 0.49, 0.48, 0.50, 0.52]
        df = _make_df(values)
        result = replace_outliers_with_nan(df, ["ndvi"])
        pd.testing.assert_frame_equal(result.filtered_df, df)
        assert result.summary_df.empty

    def test_below_min_samples_skipped(self):
        values = [0.5, 0.51, 99.0]
        result = replace_outliers_with_nan(_make_df(values), ["ndvi"])
        # 樣本數不足 → 不動任何值
        assert result.filtered_df["ndvi"].notna().all()
        assert result.summary_df.empty

    def test_missing_column_skipped(self):
        df = _make_df([0.5] * 10)
        result = replace_outliers_with_nan(df, ["nonexistent"])
        pd.testing.assert_frame_equal(result.filtered_df, df)
        assert result.summary_df.empty

    def test_input_not_mutated(self):
        values = [0.5, 0.51, 0.52, 0.53, 0.49, 0.48, 0.50, 0.52, 99.0]
        df = _make_df(values)
        replace_outliers_with_nan(df, ["ndvi"])
        assert df["ndvi"].iloc[-1] == 99.0

    def test_returns_result_dataclass(self):
        result = replace_outliers_with_nan(_make_df([0.5] * 8), ["ndvi"])
        assert isinstance(result, OutlierFilterResult)
