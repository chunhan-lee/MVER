"""Tests for the plot-polygon gap-fraction extraction."""
from __future__ import annotations

import numpy as np
import pytest

from pipeline.ml_canopy.gap_extract import CURVE_COLUMNS, GAP_COLUMNS, extract_gap_fractions

H, W = 100, 120
SQUARE = np.array([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=float)     # 40 x 40 px


def _scene():
    """Left half sunlit canopy / shaded canopy, right half sunlit soil / shaded soil."""
    # background is NaN so the polygon's boundary pixels (fillPoly includes the edge) leave the denominator
    bands = {b: np.full((H, W), np.nan) for b in ("Green", "Red", "RedEdge", "NIR")}
    def paint(ys, xs, g, r, re, n):
        for k, v in zip(("Green", "Red", "RedEdge", "NIR"), (g, r, re, n)):
            bands[k][ys, xs] = v
    paint(slice(20, 40), slice(20, 40), 0.06, 0.04, 0.2, 0.50)              # canopy, sunlit
    paint(slice(40, 60), slice(20, 40), 0.02, 0.015, 0.07, 0.15)            # canopy, shaded
    paint(slice(20, 40), slice(40, 60), 0.14, 0.16, 0.18, 0.20)             # soil, sunlit (NDVI 0.11)
    paint(slice(40, 60), slice(40, 60), 0.05, 0.06, 0.07, 0.08)             # soil, shaded
    return bands


def test_four_quadrants_are_split_exactly():
    r = extract_gap_fractions(SQUARE, _scene())
    assert set(r) == set(GAP_COLUMNS) | set(CURVE_COLUMNS)
    assert r["f_veg_hard"] == pytest.approx(0.5, abs=0.03)
    assert r["f_veg_sunlit"] == pytest.approx(0.25, abs=0.03)
    assert r["f_veg_shaded"] == pytest.approx(0.25, abs=0.03)
    assert r["f_soil_sunlit"] == pytest.approx(0.25, abs=0.03)
    assert r["f_soil_shaded"] == pytest.approx(0.25, abs=0.03)
    parts = r["f_veg_sunlit"] + r["f_veg_shaded"] + r["f_soil_sunlit"] + r["f_soil_shaded"]
    assert parts == pytest.approx(1.0)


def test_threshold_curves_and_percentiles():
    r = extract_gap_fractions(SQUARE, _scene())
    assert set(CURVE_COLUMNS) <= set(r)
    # NDVI of the four quadrants: sunlit canopy 0.85, shaded canopy 0.82, soil 0.11 and 0.14
    for t in ("020", "050", "080"):
        assert r[f"f_ndvi_lt_{t}"] == pytest.approx(0.5, abs=0.03)           # soil half below, canopy half above
    assert r["f_nir_lt_010"] == pytest.approx(0.25, abs=0.03)                # only the shaded soil (NIR 0.08)
    assert r["nir_p95"] == pytest.approx(0.50)
    assert r["ndvi_p05"] < r["ndvi_p50"] < r["ndvi_p95"]


def test_pixels_outside_the_polygon_do_not_count():
    r = extract_gap_fractions(SQUARE, _scene())
    assert 1500 <= r["n_poly_px"] <= 1700                                   # about 40 x 40
    assert r["f_valid"] == pytest.approx(0.95, abs=0.02)                    # only the 1-px boundary ring is NaN
    assert r["n_valid_px"] == 1600


def test_nan_pixels_leave_the_denominator():
    bands = _scene()
    bands["NIR"][20:40, 20:60] = np.nan                                     # upper half has no data
    r = extract_gap_fractions(SQUARE, bands)
    assert r["f_valid"] == pytest.approx(0.5, abs=0.05)
    assert r["f_veg_hard"] == pytest.approx(0.5, abs=0.05)                  # lower half: shaded canopy left, shaded soil right
    assert r["n_valid_px"] < r["n_poly_px"]


def test_polygon_partly_outside_the_frame_is_clipped():
    poly = SQUARE + [-40, 0]                                                # half of it left of x = 0
    r = extract_gap_fractions(poly, _scene())
    assert 0 < r["n_poly_px"] < 1600


def test_empty_or_degenerate_polygon_returns_nan():
    r = extract_gap_fractions(np.array([[500.0, 500.0], [510, 500], [510, 510]]), _scene())
    assert r["n_poly_px"] == 0 and np.isnan(r["f_veg_hard"])
    r = extract_gap_fractions(np.array([[1.0, 1.0], [2.0, 2.0]]), _scene())
    assert r["n_valid_px"] == 0


def test_soft_fraction_is_linear_in_ndvi():
    bands = {b: np.full((H, W), 0.1) for b in ("Green", "Red", "RedEdge", "NIR")}
    bands["Red"][:] = 0.10
    bands["NIR"][:] = 0.10 * (1 + 0.475) / (1 - 0.475)                       # NDVI 0.475 = halfway soil 0.15 -> veg 0.80
    r = extract_gap_fractions(SQUARE, bands)
    assert r["f_veg_soft"] == pytest.approx(0.5, abs=1e-6)
