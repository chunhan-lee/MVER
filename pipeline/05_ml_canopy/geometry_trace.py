"""Persist the per-plot geometry trace: where the plot was, before and after correction.

Stage 5 places each plot twice.  First from the drone's RTK/IMU record alone
(``GridNode.gps_cx/gps_cy``), then again after the ICP grid alignment and the
two-pass row/column regression have refined it (``PlotProjection.centroid_col/
centroid_row``).  Only the corrected position is used downstream, so neither was
written out and the size of the correction was invisible after a run.

It is worth having.  The correction is the answer to a specific question -- RTK
positions the camera as well as bundle adjustment does, but the gimbal/IMU
attitude is far looser, and this stage is what absorbs that -- and answering it
needs the before and after side by side.  It is also what lets a disagreement
with an SfM back-projection be attributed to geometry rather than radiometry.

Coordinates are in the **materialized composite frame** (the sensor with
``EDGE_CROP_RATIO`` trimmed from each edge, 2074x1556 for the M3M), which is the
frame Stage 5 works in throughout.  ``backward_projection/project_plots.py``
emits full-sensor coordinates, so subtract ``_crop_offsets(cfg)`` (259, 194)
from those before comparing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["build_geometry_trace", "write_geometry_trace"]

_COLUMNS = [
    "capture_idx", "plot_id", "ROW", "COL", "origin",
    "gps_cx", "gps_cy", "cor_cx", "cor_cy",
    "d_px", "d_x", "d_y",
    "visible_ratio", "edge_clearance_px",
]


def _rows_for_capture(res: Any) -> Iterable[dict[str, Any]]:
    """Yield one record per placed plot in a single capture's Stage-1 result."""
    capture_idx = str(getattr(res.cache, "capture_idx", ""))

    gps_by_plot = {
        str(node.plot_id): (float(node.gps_cx), float(node.gps_cy),
                            int(node.row), int(node.col))
        for node in res.cache.nodes
    }

    # `assignments` are detections matched to a plot; `predicted` are the
    # in-frame nodes with no detection, placed from the fitted lattice and
    # gap-filled. Both end up prompting SAM2, so both belong in the trace.
    placed: list[tuple[Any, str]] = []
    for entry in getattr(res, "assignments", []) or []:
        proj = entry[1] if isinstance(entry, (tuple, list)) else entry
        placed.append((proj, "matched"))
    for proj in getattr(res, "predicted", []) or []:
        placed.append((proj, "predicted"))

    for proj, origin in placed:
        plot_id = str(proj.plot_id)
        gps = gps_by_plot.get(plot_id)
        if gps is None:
            # A plot placed without a corresponding uncorrected node has no
            # "before" to compare against; keep it, but leave the gap explicit.
            gps_cx = gps_cy = np.nan
            row, col = int(proj.row), int(proj.col)
        else:
            gps_cx, gps_cy, row, col = gps

        cor_cx = float(proj.centroid_col)
        cor_cy = float(proj.centroid_row)
        d_x = cor_cx - gps_cx
        d_y = cor_cy - gps_cy

        yield {
            "capture_idx": capture_idx,
            "plot_id": plot_id,
            "ROW": row,
            "COL": col,
            "origin": origin,
            "gps_cx": gps_cx,
            "gps_cy": gps_cy,
            "cor_cx": cor_cx,
            "cor_cy": cor_cy,
            "d_px": float(np.hypot(d_x, d_y)),
            "d_x": d_x,
            "d_y": d_y,
            "visible_ratio": float(getattr(proj, "visible_ratio", np.nan)),
            "edge_clearance_px": float(getattr(proj, "edge_clearance_px", np.nan)),
        }


def build_geometry_trace(s1_results: Iterable[Any]) -> pd.DataFrame:
    """Assemble the before/after geometry trace across every capture.

    Parameters
    ----------
    s1_results
        The Stage-1 results of a run, each carrying ``cache.nodes`` (the
        uncorrected RTK placement) alongside ``assignments`` and ``predicted``
        (the corrected placement).

    Returns
    -------
    pandas.DataFrame
        One row per plot-capture pair, with the columns in ``_COLUMNS``.  Empty
        with those columns when nothing was placed.
    """
    rows: list[dict[str, Any]] = []
    for res in s1_results:
        try:
            rows.extend(_rows_for_capture(res))
        except AttributeError as exc:
            logger.warning(
                "Skipping a capture in the geometry trace (unexpected shape): %s", exc
            )

    if not rows:
        return pd.DataFrame(columns=_COLUMNS)

    df = pd.DataFrame(rows)[_COLUMNS]
    return df.sort_values(["capture_idx", "plot_id"]).reset_index(drop=True)


def write_geometry_trace(s1_results: Iterable[Any], out_csv: str | Path) -> Path:
    """Write the geometry trace and log how large the correction actually was."""
    out_csv = Path(out_csv)
    df = build_geometry_trace(s1_results)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    finite = df["d_px"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(finite):
        logger.info(
            "Geometry trace: %d plot-capture pairs; correction median %.1f px, "
            "p95 %.1f px, max %.1f px -> %s",
            len(df), finite.median(), finite.quantile(0.95), finite.max(), out_csv,
        )
    else:
        logger.info("Geometry trace: %d rows (no comparable pairs) -> %s",
                    len(df), out_csv)
    return out_csv


def demo() -> None:
    """Self-check on a synthetic capture: a known shift must be recovered."""
    from types import SimpleNamespace

    node = SimpleNamespace(plot_id="1001", row=1, col=1, gps_cx=100.0, gps_cy=200.0)
    proj = SimpleNamespace(plot_id="1001", row=1, col=1,
                           centroid_col=103.0, centroid_row=204.0,
                           visible_ratio=0.9, edge_clearance_px=50.0)
    orphan = SimpleNamespace(plot_id="9999", row=2, col=2,
                             centroid_col=10.0, centroid_row=20.0,
                             visible_ratio=0.5, edge_clearance_px=5.0)
    res = SimpleNamespace(
        cache=SimpleNamespace(capture_idx="0007", nodes=[node]),
        assignments=[(None, proj, 0.8)],
        predicted=[orphan],
    )

    df = build_geometry_trace([res])
    assert len(df) == 2, df
    matched = df[df["plot_id"] == "1001"].iloc[0]
    assert np.isclose(matched["d_x"], 3.0), matched["d_x"]
    assert np.isclose(matched["d_y"], 4.0), matched["d_y"]
    assert np.isclose(matched["d_px"], 5.0), matched["d_px"]   # 3-4-5
    assert matched["origin"] == "matched"

    # A plot with no uncorrected counterpart must survive with NaN, not vanish.
    stray = df[df["plot_id"] == "9999"].iloc[0]
    assert np.isnan(stray["d_px"]), stray["d_px"]
    assert stray["origin"] == "predicted"

    assert build_geometry_trace([]).empty
    print("geometry_trace demo OK")


if __name__ == "__main__":
    demo()
