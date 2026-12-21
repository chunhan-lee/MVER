"""Tests for pipeline.ml_canopy.flight_classify."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.ml_canopy.flight_classify import (
    INLINE_LABEL,
    TURN_LABEL,
    _angular_distance,
    _deviation_from_line,
    _group_runs,
    auto_detect_line_heading,
    classify_captures,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_metadata(yaws: list[float]) -> pd.DataFrame:
    """Build a minimal metadata DataFrame with GimbalYawDegree."""
    return pd.DataFrame({
        "capture_idx": [f"{i:04d}" for i in range(1, len(yaws) + 1)],
        "GimbalYawDegree": yaws,
    })


# ---------------------------------------------------------------------------
# auto_detect_line_heading
# ---------------------------------------------------------------------------

class TestAutoDetectLineHeading:
    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            auto_detect_line_heading([])

    def test_uniform_east(self):
        # All captures flying east ≈ 90°
        yaws = [90.0] * 30
        heading = auto_detect_line_heading(yaws)
        assert abs(heading - 90.0) <= 5.0

    def test_uniform_north(self):
        yaws = [0.0] * 20
        heading = auto_detect_line_heading(yaws)
        assert abs(heading - 2.5) <= 5.0  # bin centre for [0, 5)

    def test_bidirectional_flight(self):
        # Typical racetrack: 90° and 270° → both fold to 90°
        yaws = [90.0] * 15 + [270.0] * 15
        heading = auto_detect_line_heading(yaws)
        assert abs(heading - 90.0) <= 5.0

    def test_mixed_with_turns(self):
        # 40 in-line (heading ≈ 90°) + 10 random turn values
        yaws = [90.0] * 20 + [270.0] * 20 + [45.0, 135.0, 0.0, 180.0, 60.0,
                                               120.0, 30.0, 150.0, 75.0, 105.0]
        heading = auto_detect_line_heading(yaws)
        assert abs(heading - 90.0) <= 10.0

    def test_returns_float(self):
        heading = auto_detect_line_heading([45.0, 225.0])
        assert isinstance(heading, float)

    def test_negative_yaws_normalised(self):
        # -90° ≡ 270° → folds to 90°
        yaws = [-90.0] * 20 + [90.0] * 20
        heading = auto_detect_line_heading(yaws)
        assert abs(heading - 90.0) <= 5.0


# ---------------------------------------------------------------------------
# _angular_distance / _deviation_from_line
# ---------------------------------------------------------------------------

class TestAngularHelpers:
    @pytest.mark.parametrize("a, b, expected", [
        (0.0, 0.0, 0.0),
        (10.0, 0.0, 10.0),
        (350.0, 0.0, 10.0),
        (180.0, 0.0, 180.0),
        (181.0, 0.0, 179.0),
    ])
    def test_angular_distance(self, a, b, expected):
        assert abs(_angular_distance(a, b) - expected) < 1e-9

    @pytest.mark.parametrize("yaw, heading, expected", [
        (90.0, 90.0, 0.0),
        (270.0, 90.0, 0.0),   # 180° opposite is still inline
        (0.0, 90.0, 90.0),
        (45.0, 90.0, 45.0),
    ])
    def test_deviation_from_line(self, yaw, heading, expected):
        assert abs(_deviation_from_line(yaw, heading) - expected) < 1e-9


# ---------------------------------------------------------------------------
# _group_runs
# ---------------------------------------------------------------------------

class TestGroupRuns:
    def test_empty(self):
        assert _group_runs([]) == []

    def test_single_element(self):
        runs = _group_runs(["in_line"])
        assert runs == [(0, 0, "in_line")]

    def test_all_same(self):
        runs = _group_runs(["in_line"] * 5)
        assert runs == [(0, 4, "in_line")]

    def test_alternating(self):
        runs = _group_runs(["a", "b", "a"])
        assert runs == [(0, 0, "a"), (1, 1, "b"), (2, 2, "a")]

    def test_realistic_flight(self):
        labels = (
            ["in_line"] * 5 + ["turn_around"] * 3 + ["in_line"] * 6
        )
        runs = _group_runs(labels)
        assert len(runs) == 3
        assert runs[0] == (0, 4, "in_line")
        assert runs[1] == (5, 7, "turn_around")
        assert runs[2] == (8, 13, "in_line")


# ---------------------------------------------------------------------------
# classify_captures — basic
# ---------------------------------------------------------------------------

class TestClassifyCapturesBasic:
    def test_missing_column_raises(self):
        df = pd.DataFrame({"capture_idx": ["0001"]})
        with pytest.raises(ValueError, match="GimbalYawDegree"):
            classify_captures(df, line_heading_deg=90.0)

    def test_all_inline(self):
        yaws = [90.0] * 10
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0)
        assert result["is_inline"].all()
        assert "line_heading_deg" in result.columns

    def test_all_turn(self):
        # 45° deviation from heading=90° exceeds default 10° threshold
        yaws = [45.0] * 10
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0)
        assert not result["is_inline"].any()

    def test_mixed_inline_and_turn(self):
        # 15 in-line (90°), 5 turn (45°), 10 in-line (270° ≡ 90° axis)
        yaws = [90.0] * 15 + [45.0] * 5 + [270.0] * 10
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0)
        # First 15 should be inline
        assert result["is_inline"].iloc[:15].all()
        # Last 10 should be inline
        assert result["is_inline"].iloc[20:].all()

    def test_returns_copy(self):
        yaws = [90.0] * 5
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0)
        assert "is_inline" not in df.columns, "Original should not be modified"
        assert "is_inline" in result.columns

    def test_heading_stored_in_column(self):
        df = _make_metadata([90.0] * 5)
        result = classify_captures(df, line_heading_deg=45.0)
        assert (result["line_heading_deg"] == 45.0).all()

    def test_auto_detect_heading(self):
        # Dominant heading should be ~90° from these yaws
        yaws = [90.0] * 30 + [270.0] * 30 + [45.0] * 5
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=None)
        detected = float(result["line_heading_deg"].iloc[0])
        assert abs(detected - 90.0) <= 10.0


# ---------------------------------------------------------------------------
# classify_captures — short-run suppression
# ---------------------------------------------------------------------------

class TestClassifyCapturesShortRunSuppression:
    def test_short_inline_run_suppressed(self):
        # Pattern: 10 turns, 2 inline (< min_stable_inline_run=3), 10 turns
        # The 2-capture inline run should be relabelled as turn
        yaws = (
            [45.0] * 10    # turn (heading=90°)
            + [90.0] * 2   # short inline run (length 2 < 3)
            + [45.0] * 10  # turn
        )
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0, min_stable_inline_run=3)
        # The 2-capture "inline" run should have been suppressed
        assert not result["is_inline"].iloc[10:12].any()

    def test_long_inline_run_preserved(self):
        # Pattern: 10 turns, 5 inline (>= min_stable_inline_run=3), 10 turns
        yaws = (
            [45.0] * 10
            + [90.0] * 5   # run length 5 ≥ 3 → preserved
            + [45.0] * 10
        )
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0, min_stable_inline_run=3)
        assert result["is_inline"].iloc[10:15].all()

    def test_suppression_not_applied_to_isolated_turns(self):
        # Short turn run between two inline runs should NOT be suppressed
        # (suppression only applies to short *inline* runs adjacent to turns)
        yaws = (
            [90.0] * 10    # inline
            + [45.0] * 2   # short turn run
            + [90.0] * 10  # inline
        )
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0, min_stable_inline_run=3)
        # First and last inline runs should be preserved regardless
        assert result["is_inline"].iloc[:10].all()
        assert result["is_inline"].iloc[12:].all()

    def test_min_run_boundary(self):
        # Exactly min_stable_inline_run=3 → should be preserved
        yaws = (
            [45.0] * 8
            + [90.0] * 3   # exactly 3 → kept
            + [45.0] * 8
        )
        df = _make_metadata(yaws)
        result = classify_captures(df, line_heading_deg=90.0, min_stable_inline_run=3)
        assert result["is_inline"].iloc[8:11].all()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestClassifyCapturesEdgeCases:
    def test_single_capture_inline(self):
        df = _make_metadata([90.0])
        result = classify_captures(df, line_heading_deg=90.0)
        assert len(result) == 1
        # Single capture is always in-line (no adjacent turns to trigger suppression)
        assert result["is_inline"].iloc[0]

    def test_preserves_original_columns(self):
        df = _make_metadata([90.0] * 5)
        result = classify_captures(df, line_heading_deg=90.0)
        for col in df.columns:
            assert col in result.columns

    def test_threshold_boundary(self):
        # yaw exactly at threshold should be classified inline
        df = _make_metadata([100.0] * 10)  # deviation = 10° from heading=90°
        result = classify_captures(df, line_heading_deg=90.0, inline_threshold_deg=10.0)
        assert result["is_inline"].all()

    def test_threshold_just_over(self):
        df = _make_metadata([100.1] * 10)  # deviation = 10.1° > 10°
        result = classify_captures(df, line_heading_deg=90.0, inline_threshold_deg=10.0)
        assert not result["is_inline"].any()

    def test_opposite_direction_inline(self):
        # 270° is the opposite of 90°, should still be in-line
        df = _make_metadata([270.0] * 10)
        result = classify_captures(df, line_heading_deg=90.0)
        assert result["is_inline"].all()
