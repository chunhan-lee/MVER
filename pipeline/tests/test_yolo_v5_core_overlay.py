"""
tests/test_yolo_v5_core_overlay.py
===================================
Unit tests for the overlay label helpers in _yolo_v5_core.py.

Labels are horizontal by default and only rotate onto the plot's long axis
when horizontal text would fall under MIN_LABEL_PX tall. Rotation goes through
warpAffine, which resamples the glyphs and blurs them — on the 2026 flights
(264 plots, 40 m altitude) every label was being rotated to near-vertical and
came out unreadable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from shapely.geometry import Polygon, box

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

import pipeline.ml_canopy._yolo_v5_core as core
from pipeline.ml_canopy._yolo_v5_core import (
    MIN_LABEL_PX,
    _LBL_FS_FRAC,
    _cap_height_at_1,
    _fit_font_scale,
    _label_box,
    _polygon_orientation,
    _txt_block,
    draw_overlay_v2,
)
from pipeline.ml_canopy.canopy_segment.canopy_alignment.strategy4_image_lattice import (
    CanopyAnnotation,
    PlotProjection,
)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _rotated_rect(cx: float, cy: float, w: float, h: float, angle_deg: float) -> Polygon:
    return Polygon(cv2.boxPoints(((cx, cy), (w, h), angle_deg)))


def _fit_for(geom, text: str, thick: int, frac: float = _LBL_FS_FRAC) -> float:
    angle, along, across = _label_box(geom, text, thick)
    return _fit_font_scale(text, along * 0.9, across * frac, thick)


class TestPolygonOrientation:
    def test_axis_aligned_rect(self):
        angle, long_len, short_len = _polygon_orientation(box(0, 0, 100, 20))
        assert angle == pytest.approx(0.0, abs=1.0)
        assert long_len == pytest.approx(100.0, abs=1.0)
        assert short_len == pytest.approx(20.0, abs=1.0)

    def test_degenerate_geometry_falls_back(self):
        assert _polygon_orientation(Polygon()) == (0.0, 0.0, 0.0)


class TestFitFontScale:
    def test_smaller_box_yields_smaller_font(self):
        assert _fit_font_scale("R1C2", 60.0, 20.0, 2) < _fit_font_scale("R1C2", 240.0, 80.0, 2)

    def test_zero_size_returns_floor(self):
        assert _fit_font_scale("x", 0.0, 0.0, 2) == pytest.approx(0.05)

    def test_clamped_to_max(self):
        assert _fit_font_scale("x", 1e5, 1e5, 2) == pytest.approx(1.1)

    def test_text_actually_fits_the_box(self):
        w, h = 120.0, 40.0
        fs = _fit_font_scale("R10C24", w, h, 2)
        (tw, th), bl = cv2.getTextSize("R10C24", FONT, fs, 2)
        assert tw <= w + 1 and th + bl <= h + 1


class TestLabelBox:
    def test_roomy_plot_stays_horizontal(self):
        angle, along, across = _label_box(box(0, 0, 200, 60), "R1C2", 2)
        assert angle == 0.0
        assert (along, across) == (200.0, 60.0)

    def test_horizontal_choice_guarantees_the_minimum_height(self):
        """Whenever it declines to rotate, the resulting text really is >= 6 px."""
        geom = box(0, 0, 200, 60)
        assert _label_box(geom, "R1C2", 2)[0] == 0.0
        assert _fit_for(geom, "R1C2", 2) * _cap_height_at_1("R1C2", 2) >= MIN_LABEL_PX

    def test_narrow_tall_plot_rotates_onto_its_long_axis(self):
        """A 2026-style plot (very narrow, very tall) cannot hold readable
        horizontal text, so it falls back to the long axis — blurry beats
        invisible, but only in this case."""
        # 18 px wide, 330 px tall, tilted 5 deg like the real field rows.
        geom = _rotated_rect(100.0, 100.0, 18.0, 330.0, 5.0)
        angle, along, across = _label_box(geom, "R10C24", 2)
        assert abs(angle) > 45.0        # snapped onto the near-vertical long axis
        assert along == pytest.approx(330.0, abs=1.0)
        assert across == pytest.approx(18.0, abs=1.0)

    def test_degenerate_geometry_does_not_raise(self):
        assert _label_box(Polygon(), "x", 2) == (0.0, 0.0, 0.0)


class TestTxtBlock:
    def test_unrotated_block_centres_on_the_point(self):
        canvas = np.full((300, 500, 3), 60, dtype=np.uint8)
        _txt_block(canvas, [("TEST", 1.0, (0, 255, 0), 2)], center=(250.0, 150.0),
                   angle_deg=0.0)
        ys, xs = np.nonzero(canvas.sum(axis=2) != 180)  # any pixel the label touched
        assert xs.size > 0
        assert abs(xs.mean() - 250) < 12 and abs(ys.mean() - 150) < 12

    def test_rotated_label_stays_within_plot_outline(self):
        """The rotated path still has to keep its ink inside the plot it labels."""
        canvas = np.zeros((400, 400, 3), dtype=np.uint8)
        cx, cy = 200.0, 200.0
        poly = _rotated_rect(cx, cy, 200.0, 60.0, 30.0)
        angle, long_len, short_len = _polygon_orientation(poly)
        fs = _fit_font_scale("R1C2", long_len * 0.9, short_len * _LBL_FS_FRAC, 2)
        _txt_block(canvas, [("R1C2", fs, (0, 255, 0), 2)], center=(cx, cy), angle_deg=angle)

        assert canvas.sum() > 0
        rect_mask = np.zeros((400, 400), dtype=np.uint8)
        cv2.fillPoly(rect_mask, [np.round(np.array(poly.exterior.coords[:-1])).astype(np.int32)], 1)
        ink = canvas.sum(axis=2) > 0
        outside = ink & ~rect_mask.astype(bool)
        assert outside.sum() < 0.05 * ink.sum()  # margin for anti-aliasing

    def test_empty_canvas_stays_empty_when_center_far_off_canvas(self):
        for angle in (0.0, 30.0):
            canvas = np.zeros((50, 50, 3), dtype=np.uint8)
            _txt_block(canvas, [("R1C2", 0.5, (0, 255, 0), 2)],
                       center=(-10_000.0, -10_000.0), angle_deg=angle)
            assert canvas.sum() == 0


def _plot(plot_id, row, col, cx, cy, w, h):
    poly = box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return PlotProjection(
        plot_id=plot_id, row=row, col=col, polygon=poly,
        centroid_col=cx, centroid_row=cy,
        bbox=(int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)),
        visible_ratio=1.0, edge_clearance_px=1000.0,
    )


def _ann_for(index, poly):
    c = poly.centroid
    b = poly.bounds
    return CanopyAnnotation(index=index, polygon=poly, centroid_col=c.x, centroid_row=c.y,
                            bbox=(int(b[0]), int(b[1]), int(b[2]), int(b[3])))


class TestOverlayUniformFontSize:
    """A font scale fitted per-box made the same plot_id render large in a big
    plot and tiny in a small one on the same image — hard to scan across a
    field. draw_overlay_v2 must settle on one scale per text role, sized to
    the tightest box that role appears in, and apply it to every plot."""

    def test_label_font_scale_is_identical_across_very_different_plot_sizes(
        self, tmp_path, monkeypatch,
    ):
        big = _plot("R1C1", 1, 1, 100.0, 100.0, 400.0, 200.0)
        small = _plot("R1C2", 1, 2, 600.0, 100.0, 40.0, 20.0)
        ann_big = _ann_for(0, big.polygon)
        ann_small = _ann_for(1, small.polygon)

        seen_label_fs: list[float] = []
        real_txt_block = core._txt_block

        def _spy(canvas, lines, center, angle_deg, pad=core._PAD):
            seen_label_fs.append(lines[0][1])  # plot_id line's font scale
            real_txt_block(canvas, lines, center, angle_deg, pad)

        monkeypatch.setattr(core, "_txt_block", _spy)

        image = np.full((300, 800, 3), 60, dtype=np.uint8)
        draw_overlay_v2(
            image, [ann_big, ann_small],
            assignments=[(ann_big, big, 0.9), (ann_small, small, 0.9)],
            predicted_projs=[],
            n_iters=1, rot_deg=0.0, trans_px=0.0,
            out_path=tmp_path / "overlay.png",
        )

        assert len(seen_label_fs) == 2
        assert seen_label_fs[0] == pytest.approx(seen_label_fs[1])

    def test_a_degenerate_sliver_does_not_shrink_every_other_label(
        self, tmp_path, monkeypatch,
    ):
        """Reproduces 2025-04-25 capture 0003: a near-zero-area edge sliver
        floors _fit_font_scale at 0.05, and that used to become the global
        minimum, shrinking every normal plot_id on the frame to a dot."""
        normal_a = _plot("R1C1", 1, 1, 100.0, 100.0, 200.0, 60.0)
        normal_b = _plot("R1C2", 1, 2, 500.0, 100.0, 200.0, 60.0)
        sliver = _plot("R1C3", 1, 3, 900.0, 100.0, 0.5, 0.5)
        ann_a, ann_b, ann_c = (
            _ann_for(0, normal_a.polygon), _ann_for(1, normal_b.polygon),
            _ann_for(2, sliver.polygon),
        )

        seen_label_fs: list[float] = []
        real_txt_block = core._txt_block

        def _spy(canvas, lines, center, angle_deg, pad=core._PAD):
            seen_label_fs.append(lines[0][1])
            real_txt_block(canvas, lines, center, angle_deg, pad)

        monkeypatch.setattr(core, "_txt_block", _spy)

        image = np.full((300, 1000, 3), 60, dtype=np.uint8)
        draw_overlay_v2(
            image, [ann_a, ann_b, ann_c],
            assignments=[(ann_a, normal_a, 0.9), (ann_b, normal_b, 0.9),
                         (ann_c, sliver, 0.9)],
            predicted_projs=[],
            n_iters=1, rot_deg=0.0, trans_px=0.0,
            out_path=tmp_path / "overlay.png",
        )

        assert len(seen_label_fs) == 3
        # The two normal plots (and the sliver, drawn at the same settled
        # scale) must all end up well above the unreadable floor.
        assert all(fs > 0.2 for fs in seen_label_fs)

    def test_matched_label_includes_row_and_column(self, tmp_path, monkeypatch):
        proj = _plot("R3C7", 3, 7, 100.0, 100.0, 200.0, 80.0)
        ann = _ann_for(0, proj.polygon)

        seen_texts: list[str] = []
        real_txt_block = core._txt_block

        def _spy(canvas, lines, center, angle_deg, pad=core._PAD):
            seen_texts.extend(t for t, *_ in lines)
            real_txt_block(canvas, lines, center, angle_deg, pad)

        monkeypatch.setattr(core, "_txt_block", _spy)

        image = np.full((300, 300, 3), 60, dtype=np.uint8)
        draw_overlay_v2(
            image, [ann], assignments=[(ann, proj, 0.9)], predicted_projs=[],
            n_iters=1, rot_deg=0.0, trans_px=0.0,
            out_path=tmp_path / "overlay.png",
        )

        assert "R3 C7" in seen_texts


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
