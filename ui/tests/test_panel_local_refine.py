"""
ui/tests/test_panel_local_refine.py
====================================
_refine_outlier_locally: the box _fix_position_outlier hands a replaced band
is borrowed geometry (another band's shape, shifted to the consensus centre)
— it has never looked at that band's own pixels, so it lands ~right but not
exactly on the real panel (the reported 2026-08-14 "~70% overlap" symptom).
This step re-detects near that borrowed box using the band's own image and
only falls back to the borrowed box when nothing plausible is found there.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from ui.state import PanelPolygon
from ui.services.pipeline_runner import (
    _fix_position_outlier,
    _poly_centroid,
    _refine_outlier_locally,
)

SIDE = 320.0


def _box(band: str, cx: float, cy: float, side: float = SIDE) -> PanelPolygon:
    h = side / 2
    return PanelPolygon(band=band, vertices=((cx - h, cy - h), (cx + h, cy - h),
                                             (cx + h, cy + h), (cx - h, cy + h)))


def _agreeing() -> dict[str, PanelPolygon]:
    return {"Green": _box("Green", 1000.0, 800.0),
            "Red": _box("Red", 1020.0, 790.0),
            "NIR": _box("NIR", 1010.0, 815.0)}


def _panel_image(height: int, width: int, cx: float, cy: float, side: float = SIDE,
                 panel_dn: int = 40000, bg_dn: int = 5000) -> np.ndarray:
    """Bright uniform square (the real panel) on a flat background."""
    img = np.full((height, width), bg_dn, dtype=np.uint16)
    h = side / 2
    r0, r1 = int(cy - h), int(cy + h)
    c0, c1 = int(cx - h), int(cx + h)
    img[r0:r1, c0:c1] = panel_dn
    return img


class TestRefineOutlierLocally:
    def test_untouched_bands_are_not_looked_at(self):
        polys = _agreeing()
        fixed = _fix_position_outlier(polys)  # no outlier here — nothing replaced
        images = {"Green": np.zeros((10, 10), dtype=np.uint16)}  # would raise if touched

        out = _refine_outlier_locally(fixed, polys, images)

        assert out == fixed

    def test_finds_the_real_panel_near_the_borrowed_box(self):
        polys = _agreeing()
        polys["RedEdge"] = _box("RedEdge", 1800.0, 300.0)  # failed detection
        fixed = _fix_position_outlier(polys)
        borrowed_cx, borrowed_cy = _poly_centroid(fixed["RedEdge"])

        # The real panel in RedEdge's own image sits 60px away from the
        # borrowed box — plausible inter-lens offset, within the search window.
        true_cx, true_cy = borrowed_cx + 60.0, borrowed_cy - 40.0
        images = {"RedEdge": _panel_image(1600, 1600, true_cx, true_cy)}

        out = _refine_outlier_locally(fixed, polys, images)

        out_cx, out_cy = _poly_centroid(out["RedEdge"])
        assert out_cx == pytest.approx(true_cx, abs=5.0)
        assert out_cy == pytest.approx(true_cy, abs=5.0)

    def test_falls_back_to_the_borrowed_box_when_nothing_is_found(self):
        polys = _agreeing()
        polys["RedEdge"] = _box("RedEdge", 1800.0, 300.0)
        fixed = _fix_position_outlier(polys)

        # Flat, featureless image: no panel signal anywhere nearby.
        images = {"RedEdge": np.full((1600, 1600), 5000, dtype=np.uint16)}

        out = _refine_outlier_locally(fixed, polys, images)

        assert out["RedEdge"].vertices == fixed["RedEdge"].vertices


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
