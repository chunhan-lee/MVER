"""
03_geolocation/flight_classify.py
==================================
Step 2.5: Classify captures as in-line or turn-around based on GimbalYawDegree.

Auto-detects the dominant flight-line heading from the data (histogram mode
over [0°, 180°)), then labels each capture as ``in_line`` or ``turn_around``
using an angular threshold plus short-run suppression.

The classification logic is adapted from
``canopy_segment/sam/prepare_line_turn_dataset.py`` with the following changes:
- Accepts a DataFrame instead of raw metadata dicts
- Returns an augmented DataFrame instead of writing files
- Auto-detects the line heading when none is supplied
- No hardcoded paths or file I/O
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "auto_detect_line_heading",
    "classify_captures",
    "INLINE_LABEL",
    "TURN_LABEL",
]

INLINE_LABEL = "in_line"
TURN_LABEL = "turn_around"

_DEFAULT_INLINE_THRESHOLD_DEG: float = 10.0
_DEFAULT_MIN_STABLE_RUN: int = 3
_POST_TURN_START_THRESHOLD_DEG: float = 3.0


# ---------------------------------------------------------------------------
# Heading auto-detection
# ---------------------------------------------------------------------------


def auto_detect_line_heading(yaw_degrees: Sequence[float]) -> float:
    """Return the dominant flight-line axis in [0°, 180°).

    Folds all GimbalYawDegree values into [0°, 180°) and returns the centre
    of the histogram bin with the highest count (bin width 5°).

    Parameters
    ----------
    yaw_degrees:
        GimbalYawDegree values (degrees, any range).

    Returns
    -------
    float
        Dominant heading in [0, 180), degrees.

    Raises
    ------
    ValueError
        If *yaw_degrees* is empty.
    """
    if not yaw_degrees:
        raise ValueError("yaw_degrees must not be empty")

    yaws = np.array(yaw_degrees, dtype=float)
    folded = yaws % 180.0          # fold into [0°, 180°)

    # 36 bins of 5° each spanning [0°, 180°)
    counts, bin_edges = np.histogram(folded, bins=36, range=(0.0, 180.0))
    dominant_bin = int(np.argmax(counts))
    heading = float(bin_edges[dominant_bin]) + 2.5  # bin centre

    logger.info(
        "Auto-detected flight-line heading: %.1f° (bin %d, count %d / %d captures)",
        heading, dominant_bin, int(counts[dominant_bin]), len(yaws),
    )
    return heading


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------


def _angular_distance(angle: float, reference: float) -> float:
    """Smallest signed-absolute angular distance between two angles."""
    diff = (angle - reference + 180.0) % 360.0 - 180.0
    return abs(diff)


def _deviation_from_line(yaw: float, heading: float) -> float:
    """Deviation of *yaw* from the flight-line axis (bidirectional)."""
    return min(
        _angular_distance(yaw, heading),
        _angular_distance(yaw, (heading + 180.0) % 360.0),
    )


def _group_runs(labels: list[str]) -> list[tuple[int, int, str]]:
    """Return ``(start, end, label)`` tuples for each consecutive run."""
    if not labels:
        return []
    runs: list[tuple[int, int, str]] = []
    start = 0
    cur = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != cur:
            runs.append((start, i - 1, cur))
            start = i
            cur = labels[i]
    runs.append((start, len(labels) - 1, cur))
    return runs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_captures(
    metadata_df: pd.DataFrame,
    line_heading_deg: float | None = None,
    inline_threshold_deg: float = _DEFAULT_INLINE_THRESHOLD_DEG,
    min_stable_inline_run: int = _DEFAULT_MIN_STABLE_RUN,
) -> pd.DataFrame:
    """Classify each capture as ``in_line`` or ``turn_around``.

    The classification uses GimbalYawDegree: captures within
    *inline_threshold_deg* of the dominant flight heading (or its 180° opposite)
    are provisional in-line; short in-line runs (< *min_stable_inline_run*)
    adjacent to turn-around segments are relabelled as turn-around.

    Parameters
    ----------
    metadata_df:
        Capture metadata DataFrame ordered by capture sequence
        (``capture_idx`` ascending).  Must include a ``GimbalYawDegree``
        column.
    line_heading_deg:
        Flight-line heading in degrees [0, 360).  Pass ``None`` (default) to
        auto-detect from the data via :func:`auto_detect_line_heading`.
    inline_threshold_deg:
        Maximum allowed deviation [°] from the line heading for in-line
        classification.  Default 10°.
    min_stable_inline_run:
        Minimum number of consecutive in-line captures to preserve a run.
        Shorter runs adjacent to a turn-around segment are relabelled.
        Default 3.

    Returns
    -------
    pd.DataFrame
        Copy of *metadata_df* with two additional columns:

        ``line_heading_deg`` (float)
            The detected or supplied flight-line heading.
        ``is_inline`` (bool)
            True for captures classified as in-line.

    Raises
    ------
    ValueError
        If *metadata_df* is missing the ``GimbalYawDegree`` column.
    """
    if "GimbalYawDegree" not in metadata_df.columns:
        raise ValueError(
            "metadata_df must contain a 'GimbalYawDegree' column; "
            f"found: {list(metadata_df.columns)}"
        )

    # a camera with a body-fixed mount (Altum) records the airframe heading in xmp_yaw
    yaw_col = "xmp_yaw" if "xmp_yaw" in metadata_df.columns else "GimbalYawDegree"
    yaws: list[float] = [float(v) for v in metadata_df[yaw_col]]

    if line_heading_deg is None:
        line_heading_deg = auto_detect_line_heading(yaws)

    deviations: list[float] = [
        _deviation_from_line(y, line_heading_deg) for y in yaws
    ]

    # Provisional: in-line if deviation ≤ threshold
    provisional: list[str] = [
        INLINE_LABEL if d <= inline_threshold_deg else TURN_LABEL
        for d in deviations
    ]

    # Suppress short in-line runs adjacent to turn-around
    final = provisional[:]
    runs = _group_runs(provisional)
    for ri, (start, end, label) in enumerate(runs):
        run_len = end - start + 1
        adjacent_turn = (
            (ri > 0 and runs[ri - 1][2] == TURN_LABEL)
            or (ri + 1 < len(runs) and runs[ri + 1][2] == TURN_LABEL)
        )
        if (
            label == INLINE_LABEL
            and run_len < min_stable_inline_run
            and adjacent_turn
        ):
            for idx in range(start, end + 1):
                final[idx] = TURN_LABEL

    # Post-turn start: the first capture of an in-line run directly after
    # a turn is relabelled if its deviation still exceeds the stricter
    # _POST_TURN_START_THRESHOLD_DEG — avoids including the transitional frame.
    refined_runs = _group_runs(final)
    for ri, (start, _end, label) in enumerate(refined_runs):
        if label != INLINE_LABEL or ri == 0:
            continue
        if refined_runs[ri - 1][2] != TURN_LABEL:
            continue
        if deviations[start] >= _POST_TURN_START_THRESHOLD_DEG:
            final[start] = TURN_LABEL

    result = metadata_df.copy()
    result["line_heading_deg"] = line_heading_deg
    result["is_inline"] = [lbl == INLINE_LABEL for lbl in final]

    n_inline = int(result["is_inline"].sum())
    n_turn = len(result) - n_inline
    logger.info(
        "Flight classify complete: heading=%.1f°, "
        "%d in-line / %d turn-around "
        "(threshold=%.1f°, min_run=%d)",
        line_heading_deg,
        n_inline,
        n_turn,
        inline_threshold_deg,
        min_stable_inline_run,
    )
    return result
