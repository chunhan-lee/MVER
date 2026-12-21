"""
ui/tests/test_panel_position_outlier.py
=======================================
_fix_position_outlier: one band whose detected panel box lands far from the
others is a detection failure (2026-05-15 before-flight RedEdge), so it adopts
the majority's box. Two or more disagreeing bands leave everything untouched —
there is no majority to trust, and quietly moving boxes toward a position that
may itself be wrong is worse than showing the disagreement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from ui.state import PanelPolygon
from ui.services.pipeline_runner import _fix_position_outlier, _poly_centroid

SIDE = 320.0  # panel side in px; diagonal ~452, so the tolerance is ~226 px


def _box(band: str, cx: float, cy: float, side: float = SIDE) -> PanelPolygon:
    h = side / 2
    return PanelPolygon(band=band, vertices=((cx - h, cy - h), (cx + h, cy - h),
                                             (cx + h, cy + h), (cx - h, cy + h)))


def _agreeing() -> dict[str, PanelPolygon]:
    """Three bands with only inter-lens parallax between them (tens of px)."""
    return {"Green": _box("Green", 1000.0, 800.0),
            "Red": _box("Red", 1020.0, 790.0),
            "NIR": _box("NIR", 1010.0, 815.0)}


class TestFixPositionOutlier:
    def test_single_outlier_adopts_the_consensus_position(self):
        polys = _agreeing()
        polys["RedEdge"] = _box("RedEdge", 1800.0, 300.0)  # failed detection

        fixed = _fix_position_outlier(polys)

        cx, cy = _poly_centroid(fixed["RedEdge"])
        assert 990.0 < cx < 1030.0 and 780.0 < cy < 820.0
        for b in ("Green", "Red", "NIR"):  # the good bands are untouched
            assert fixed[b].vertices == polys[b].vertices

    def test_replacement_centre_ignores_the_outlier(self):
        """The all-band median is dragged by the outlier; the replacement must
        be placed using the agreeing bands only."""
        polys = _agreeing()
        polys["RedEdge"] = _box("RedEdge", 5000.0, 5000.0)

        cx, cy = _poly_centroid(_fix_position_outlier(polys)["RedEdge"])

        good_x = sorted(_poly_centroid(polys[b])[0] for b in ("Green", "Red", "NIR"))
        assert cx == pytest.approx(good_x[1], abs=1.0)  # median of the good bands

    def test_two_outliers_change_nothing(self):
        polys = _agreeing()
        polys["RedEdge"] = _box("RedEdge", 1800.0, 300.0)
        polys["NIR"] = _box("NIR", 200.0, 1600.0)

        fixed = _fix_position_outlier(polys)

        assert {b: p.vertices for b, p in fixed.items()} == {b: p.vertices for b, p in polys.items()}

    def test_parallax_alone_is_not_an_outlier(self):
        polys = _agreeing()
        polys["RedEdge"] = _box("RedEdge", 1080.0, 860.0)  # 80/60 px off — real parallax

        fixed = _fix_position_outlier(polys)

        assert fixed["RedEdge"].vertices == polys["RedEdge"].vertices

    def test_too_few_bands_to_have_a_majority(self):
        polys = {"Green": _box("Green", 1000.0, 800.0),
                 "Red": _box("Red", 1800.0, 300.0)}
        assert _fix_position_outlier(polys) == polys


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
