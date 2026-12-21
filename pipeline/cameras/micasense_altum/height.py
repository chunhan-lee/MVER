"""Flight height without GCPs or a DEM: the barometer for a first guess, MVER's plot scale to refine it.

The spacing of the shapefile plots projected into an image goes with 1 / assumed AGL, the spacing of
the detected plots with 1 / true AGL, so ``true AGL = assumed AGL / scale``.  It measures to the plot
surface that the detector sees (the canopy), not to bare soil.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.cameras.micasense_altum.captures import read_band

__all__ = ["flight_medians", "mver_scale"]


def flight_medians(captures: dict[str, dict[str, Path]]) -> tuple[float, float]:
    """Camera GPS altitude in flight, and the barometric height above the ground frames [m].

    Frames without a position fix are the ones shot on the ground (reflectance panel).  The
    camera is held about a metre up there, which the first guess ignores and the scale corrects.
    """
    meta = [read_band(p["NIR"]) for p in captures.values()]
    flight = [m for m in meta if m["xy_acc"] > 0]
    ground = [m for m in meta if m["xy_acc"] <= 0]
    if not flight or not ground:
        raise RuntimeError("barometric height needs frames both in flight and on the ground")
    baro = np.median([m["pressure_alt"] for m in flight]) - np.median([m["pressure_alt"] for m in ground])
    if not baro > 5:
        raise RuntimeError(f"barometric height above the ground frames is {baro:.1f} m, not a flight height")
    return float(np.median([m["alt"] for m in flight])), float(baro)


def mver_scale(trace: pd.DataFrame, min_captures: int = 10) -> tuple[float, int]:
    """Median scale detected / projected over the captures, from ``v5_geometry_trace.csv``."""
    scales = []
    full = trace[(trace.origin == "matched") & (trace.visible_ratio >= 0.99)]
    for _, g in full.groupby("capture_idx"):
        if len(g) < 4 or g.COL.nunique() < 3:
            continue
        a = g.gps_cx.to_numpy() + 1j * g.gps_cy.to_numpy()
        b = g.cor_cx.to_numpy() + 1j * g.cor_cy.to_numpy()
        a, b = a - a.mean(), b - b.mean()
        scales.append(abs(np.vdot(a, b)) / np.vdot(a, a).real)
    if len(scales) < min_captures:
        raise RuntimeError(f"only {len(scales)} captures with enough matched plots to estimate the height")
    return float(np.median(scales)), len(scales)
