"""
tests/test_yolo_v5_core_assignment.py
======================================
Unit tests for the grid fit and the final assignment gate.

Two things drove these: on the 2026 field (11x24 plots, 1.5 m column pitch vs
7.8 m row pitch, ~81 px vs ~424 px on a 40 m flight) the frame-edge plots were
getting the wrong row/col label.

  * The fit was rotation-only, so any residual scale error in the GPS->pixel
    projection showed up as a gradient across the frame, pushing edge plots
    onto the assignment gate. It is a similarity fit now.
  * The gate was isotropic at 0.5 x min(row_pitch, col_pitch), i.e. the row
    direction was held to a tolerance 5x tighter than its own pitch. It is an
    elliptical gate in grid coordinates now.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from pipeline.ml_canopy._yolo_v5_core import (
    MIN_EDGE_VISIBLE_RATIO,
    GridNode,
    _final_assignment,
    _fit_axis_line,
    _icp_grid_align,
    _max_grid_drift,
    _predict_node_centres,
    _svd_procrustes,
)
from pipeline.ml_canopy.canopy_segment.canopy_alignment.strategy4_image_lattice import (
    CanopyAnnotation,
)

WIDTH = HEIGHT = 2000


def _identity():
    return np.eye(2, dtype=float), np.zeros(2, dtype=float)


def _node(plot_id: str, row: int, col: int, cx: float, cy: float, half: float = 30.0):
    return GridNode(plot_id=plot_id, row=row, col=col, gps_cx=cx, gps_cy=cy,
                    gps_polygon=box(cx - half, cy - half, cx + half, cy + half))


def _ann(index: int, cx: float, cy: float, half: float = 20.0):
    return CanopyAnnotation(
        index=index, polygon=box(cx - half, cy - half, cx + half, cy + half),
        centroid_col=cx, centroid_row=cy,
        bbox=(cx - half, cy - half, cx + half, cy + half),
    )


class TestSimilarityFit:
    def test_recovers_a_known_scale_and_rotation(self):
        src = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]])
        theta, scale = np.radians(7.0), 1.03
        R = scale * np.array([[np.cos(theta), -np.sin(theta)],
                              [np.sin(theta), np.cos(theta)]])
        dst = (R @ src.T).T + np.array([25.0, -40.0])

        M, t = _svd_procrustes(src, dst)

        assert np.hypot(M[0, 0], M[1, 0]) == pytest.approx(scale, abs=1e-6)
        assert np.degrees(np.arctan2(M[1, 0], M[0, 0])) == pytest.approx(7.0, abs=1e-6)
        assert np.allclose((M @ src.T).T + t, dst, atol=1e-6)

    def test_scale_is_clamped_against_a_degenerate_correspondence(self):
        """A wildly wrong match set must not be allowed to collapse the grid."""
        src = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]])
        dst = src * 0.05
        M, _ = _svd_procrustes(src, dst)
        assert np.hypot(M[0, 0], M[1, 0]) >= 0.80 - 1e-9

    def test_scale_error_no_longer_grows_across_the_frame(self):
        """The failure this fix targets: with a 2% projection scale error, a
        rotation-only fit leaves the frame-edge nodes off by most of a column
        pitch, while a similarity fit absorbs it."""
        cols = np.arange(20)
        src = np.stack([100.0 + cols * 80.0, np.full(cols.size, 500.0)], axis=1)
        dst = src.copy()
        dst[:, 0] = (dst[:, 0] - dst[:, 0].mean()) * 1.02 + dst[:, 0].mean()

        M, t = _svd_procrustes(src, dst)
        residual = np.hypot(*((M @ src.T).T + t - dst).T)
        assert residual.max() < 1.0  # similarity absorbs it entirely

        # Same data, rotation forced to unit scale = the old behaviour.
        rigid_res = np.hypot(*(src - dst).T)
        assert rigid_res.max() > 15.0  # ~0.2 of the 80 px column pitch, at the edge


class TestPinnedOrigin:
    """A periodic lattice fits a whole-step-shifted solution just as well, so a
    freely-translating ICP has nothing to stop it walking there and relabelling
    the whole capture. The warm start is the only absolute information there is."""

    COL_PITCH = 80.0

    def _grid(self):
        return [_node(f"R{r}C{c}", r, c, 500.0 + c * self.COL_PITCH, 500.0 + r * 400.0)
                for r in range(1, 4) for c in range(1, 9)]

    def _detections_shifted_by_one_column(self, nodes):
        return [_ann(i, n.gps_cx + self.COL_PITCH, n.gps_cy)
                for i, n in enumerate(nodes)]

    def test_warm_started_icp_does_not_follow_a_whole_step_shift(self):
        nodes = self._grid()
        anns = self._detections_shifted_by_one_column(nodes)

        R, t, _ = _icp_grid_align(nodes, anns, WIDTH, HEIGHT,
                                  R_init=np.eye(2), t_init=np.zeros(2))

        moved = np.hypot(*((R @ np.array([500.0, 500.0])) + t - np.array([500.0, 500.0])))
        assert moved < self.COL_PITCH / 2

    def test_cold_start_still_follows_it(self):
        """Detections 0.6 pitch off: the nearest one belongs to the next column.
        Without a warm start the ICP follows it there; with one it stays. Proves
        the pin is what holds the labelling, not the gate.

        (A whole-pitch shift no longer works as the control: the identity then
        pairs 21 of 24 nodes at zero residual, and only the old forced-pairing
        Hungarian, which is gone, could push the grid off it.)"""
        nodes = self._grid()
        anns = [_ann(i, n.gps_cx + 0.6 * self.COL_PITCH, n.gps_cy) for i, n in enumerate(nodes)]

        def moved(**init):
            R, t, _ = _icp_grid_align(nodes, anns, WIDTH, HEIGHT, **init)
            return float(np.hypot(*((R @ np.array([500.0, 500.0])) + t - np.array([500.0, 500.0]))))

        assert moved() > self.COL_PITCH * 0.3
        assert moved(R_init=np.eye(2), t_init=np.zeros(2)) < 1.0

    def test_rotation_and_scale_are_still_refined(self):
        """Pinning must cost only the translation. A capture whose projection is
        3% too small still has to be corrected, or the fix trades one failure
        mode for the frame-edge gradient the similarity fit exists to remove."""
        nodes = self._grid()
        c = np.array([[n.gps_cx, n.gps_cy] for n in nodes]).mean(axis=0)
        anns = [_ann(i, *(c + (np.array([n.gps_cx, n.gps_cy]) - c) * 1.03))
                for i, n in enumerate(nodes)]

        R, t, _ = _icp_grid_align(nodes, anns, WIDTH, HEIGHT,
                                  R_init=np.eye(2), t_init=np.zeros(2))

        assert np.hypot(R[0, 0], R[1, 0]) == pytest.approx(1.03, abs=0.005)
        fitted = (R @ np.array([[n.gps_cx, n.gps_cy] for n in nodes]).T).T + t
        target = np.array([[a.centroid_col, a.centroid_row] for a in anns])
        assert np.hypot(*(fitted - target).T).max() < 1.0


    def test_missing_detection_does_not_shift_its_row(self):
        """SIL 2026-06-09 capture 0005: the interior filter dropped one plot's
        detection near the end of a row. Plain Hungarian then paired that node and
        the two after it with the next column over (each +1 pitch, inside the
        full-pitch ICP gate), and those three levered the pinned fit 2.3 deg."""
        nodes = self._grid()
        anns = [_ann(i, n.gps_cx - 10.0, n.gps_cy) for i, n in enumerate(nodes)
                if (n.row, n.col) != (1, 6)]
        anns.append(_ann(99, 500.0 + 9 * self.COL_PITCH - 10.0, 900.0))   # neighbour plot past C8

        R, t, _ = _icp_grid_align(nodes, anns, WIDTH, HEIGHT,
                                  R_init=np.eye(2), t_init=np.zeros(2))

        assert abs(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) < 0.2
        fitted = (R @ np.array([[n.gps_cx, n.gps_cy] for n in nodes]).T).T + t
        target = np.array([[n.gps_cx - 10.0, n.gps_cy] for n in nodes])
        assert np.hypot(*(fitted - target).T).max() < 15.0


class TestPartialBoxes:
    """BBG 2026-07-09 capture 0024: truncated boxes have their centroid pulled
    toward the rest of the grid, and the one isotropic scale absorbs it by
    shrinking the whole lattice (0.917), squeezing the column pitch."""

    _core = sys.modules[_icp_grid_align.__module__]

    def _grid(self):
        return [_node(f"R{r}C{c}", r, c, 500.0 + c * 80.0, 500.0 + r * 400.0)
                for r in range(1, 4) for c in range(1, 9)]

    @staticmethod
    def _truncated(i, cx, cy):
        """Half the area of a normal box, its centroid 40 px toward the grid centre."""
        bb = (cx - 20.0, cy + 30.0, cx + 20.0, cy + 50.0)
        return CanopyAnnotation(index=i, polygon=box(*bb), centroid_col=cx, centroid_row=cy + 40.0, bbox=bb)

    def _anns(self, nodes):
        cut = {(1, 2), (1, 3), (1, 4)}
        return [self._truncated(i, n.gps_cx, n.gps_cy) if (n.row, n.col) in cut
                else _ann(i, n.gps_cx, n.gps_cy) for i, n in enumerate(nodes)]

    def _scale(self, nodes, anns):
        R, _, _ = _icp_grid_align(nodes, anns, WIDTH, HEIGHT, R_init=np.eye(2), t_init=np.zeros(2))
        return float(np.hypot(R[0, 0], R[1, 0]))

    def test_truncated_boxes_do_not_shrink_the_grid(self, monkeypatch):
        nodes = self._grid()
        anns = self._anns(nodes)
        assert self._scale(nodes, anns) == pytest.approx(1.0, abs=0.002)

        monkeypatch.setattr(self._core, "PARTIAL_BOX_FRAC", 0.0)  # filter off
        assert self._scale(nodes, anns) < 0.99

    def test_too_few_boxes_are_not_filtered(self, monkeypatch):
        """Filtering would leave fewer than MIN_MATCHES boxes: keep them all."""
        nodes = self._grid()
        anns = [a for a in self._anns(nodes) if a.index in (1, 2, 3, 9, 10)]  # 3 cut + 2 whole
        on = self._scale(nodes, anns)
        monkeypatch.setattr(self._core, "PARTIAL_BOX_FRAC", 0.0)
        assert on == self._scale(nodes, anns)


class TestNodeCentrePrediction:
    """A global similarity leaves ~0.25 cell of non-affine warp (lens residual,
    terrain, perspective). Rows and columns are still straight lines, so fitting
    them to the matched detections recovers the part the affine cannot."""

    def _grid(self, n_rows=4, n_cols=8):
        return [(r, c) for r in range(n_rows) for c in range(n_cols)]

    def _affine_pos(self, rc):
        return np.array([[100.0 + c * 80.0, 100.0 + r * 400.0] for r, c in rc])

    def test_recovers_a_smooth_warp_the_affine_cannot(self):
        rc = self._grid()
        affine = self._affine_pos(rc)
        # Truth: each row is shifted progressively sideways — a shear the global
        # fit has already used up its one linear term on.
        truth = affine + np.stack([np.array([r * 9.0 for r, _ in rc]),
                                   np.zeros(len(rc))], axis=1)
        occupied = {k: truth[i] for i, k in enumerate(rc) if i % 3}  # 2/3 matched

        out = _predict_node_centres(rc, affine, occupied, max_shift=40.0)

        before = np.hypot(*(affine - truth).T).max()
        after = np.hypot(*(out - truth).T).max()
        assert before > 20.0
        assert after < 1.0

    def test_a_single_bad_match_cannot_drag_a_node_past_the_clamp(self):
        rc = self._grid()
        affine = self._affine_pos(rc)
        occupied = {k: affine[i] for i, k in enumerate(rc)}
        occupied[(0, 0)] = affine[0] + np.array([5000.0, 5000.0])  # absurd match

        out = _predict_node_centres(rc, affine, occupied, max_shift=40.0)

        assert np.hypot(*(out - affine).T).max() <= 40.0 + 1e-9

    def test_two_points_are_not_enough_to_define_a_line(self):
        assert _fit_axis_line(np.array([0.0, 1.0]),
                              np.array([[0.0, 0.0], [1.0, 1.0]])) is None
        assert _fit_axis_line(np.array([0.0, 1.0, 2.0]),
                              np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])) is not None

    def test_unmatched_nodes_are_carried_along_by_their_row_and_column(self):
        """The point of the exercise: a plot YOLO missed still gets a better
        centre, because its neighbours in the same row and column moved."""
        rc = self._grid()
        affine = self._affine_pos(rc)
        truth = affine + np.array([25.0, 0.0])
        missing = rc.index((1, 4))
        occupied = {k: truth[i] for i, k in enumerate(rc) if i != missing}

        out = _predict_node_centres(rc, affine, occupied, max_shift=40.0)

        assert np.hypot(*(out[missing] - truth[missing])) < 1.0


class TestGridDrift:
    """Pinning the origin leaves the linear part free, and a bad scale fit still
    walks the FRAME EDGE onto the neighbouring column even though the anchor
    never moves. Drift is measured where it is worst, not at the anchor."""

    def _grid(self):
        return [_node(f"R{r}C{c}", r, c, 500.0 + c * 80.0, 500.0 + r * 400.0)
                for r in range(1, 4) for c in range(1, 9)]

    def test_a_perfect_fit_has_no_drift(self):
        nodes = self._grid()
        eye, zero = _identity()
        assert _max_grid_drift(nodes, eye, zero, eye, zero, WIDTH, HEIGHT) == 0.0

    def test_scale_error_shows_up_as_drift_of_half_a_cell(self):
        nodes = self._grid()
        eye, zero = _identity()
        centre = np.array([[n.gps_cx, n.gps_cy] for n in nodes]).mean(axis=0)
        # 5% shrink about the grid centre: the furthest column is ~440 px out,
        # so it moves ~22 px against an 80 px pitch.
        R = 0.95 * np.eye(2)
        t = centre - R @ centre

        drift = _max_grid_drift(nodes, R, t, eye, zero, WIDTH, HEIGHT)

        assert 0.2 < drift < 0.4

    def test_out_of_frame_nodes_do_not_inflate_it(self):
        """Nodes the camera never saw have unbounded lever arm; counting them
        would trip the guard on every capture."""
        nodes = self._grid() + [_node("R9C99", 9, 99, 50_000.0, 50_000.0)]
        eye, zero = _identity()
        R = 0.95 * np.eye(2)
        t = np.zeros(2)
        assert _max_grid_drift(nodes, R, t, eye, zero, WIDTH, HEIGHT) < 2.0


class TestEllipticalGate:
    def test_row_direction_gets_its_own_larger_tolerance(self):
        """Row pitch is 5x the column pitch here. An offset along the row axis
        that is small relative to the row pitch must still match, even though
        it exceeds half a column pitch — the isotropic gate rejected it."""
        nodes = [_node(f"R{r}C{c}", r, c, 500.0 + c * 80.0, 500.0 + r * 400.0)
                 for r in (1, 2) for c in (1, 2, 3)]
        target = nodes[1]  # R1C2
        ann = _ann(0, target.gps_cx, target.gps_cy + 150.0)  # 150 px along row axis
        R, t = _identity()

        assignments, _ = _final_assignment(nodes, [ann], R, t, WIDTH, HEIGHT)

        assert len(assignments) == 1
        assert assignments[0][1].plot_id == "R1C2"

    def test_column_direction_stays_tight(self):
        """The same 150 px, but across columns, is nearly two column pitches
        and must be rejected rather than snapped onto a neighbour."""
        nodes = [_node(f"R{r}C{c}", r, c, 500.0 + c * 80.0, 500.0 + r * 400.0)
                 for r in (1, 2) for c in (1, 2, 3)]
        ann = _ann(0, nodes[1].gps_cx + 150.0, nodes[1].gps_cy)
        R, t = _identity()

        assignments, _ = _final_assignment(nodes, [ann], R, t, WIDTH, HEIGHT)

        assert assignments == []

    def test_score_is_one_at_the_node_and_zero_on_the_gate(self):
        nodes = [_node(f"R{r}C{c}", r, c, 500.0 + c * 80.0, 500.0 + r * 400.0)
                 for r in (1, 2) for c in (1, 2, 3)]
        target = nodes[1]
        R, t = _identity()

        exact, _ = _final_assignment(nodes, [_ann(0, target.gps_cx, target.gps_cy)],
                                     R, t, WIDTH, HEIGHT)
        assert exact[0][2] == pytest.approx(1.0, abs=1e-6)

        # 0.5 x 80 px column pitch = exactly on the gate
        edge, _ = _final_assignment(nodes, [_ann(0, target.gps_cx + 40.0, target.gps_cy)],
                                    R, t, WIDTH, HEIGHT)
        assert edge[0][2] == pytest.approx(0.0, abs=1e-6)


class TestSingleRowFallbackAxis:
    """A capture that only sees one field ROW (edge-of-field pass) has no
    row_vecs to fit the row axis from. The hardcoded fallback direction is
    not guaranteed to be perpendicular to whatever col_ax got fit from real
    data — and when the field's column direction runs vertically in-frame
    (as on 2025-04-25), the fallback coincided with it, leaving the gate with
    no constraint at all on the axis that separates two unrelated canopy
    strips. Reproduces captures 0001-0006 of that date, where neighbouring
    plots along a single visible ROW jumped between two side-by-side strips."""

    def _single_row(self):
        # ROW=1 only, COL direction runs vertically in-frame (gps_cy grows
        # with col, gps_cx constant) — the geometry seen on 2025-04-25.
        return [_node(f"R1C{c}", 1, c, 500.0, 100.0 + c * 80.0) for c in range(1, 6)]

    def test_a_detection_offset_across_the_column_axis_is_rejected(self):
        nodes = self._single_row()
        target = nodes[2]
        # 300 px sideways at the same in-row position: a different, unrelated
        # canopy strip, not this plot mislabelled by a fraction of a pitch.
        ann = _ann(0, target.gps_cx + 300.0, target.gps_cy)
        R, t = _identity()

        assignments, _ = _final_assignment(nodes, [ann], R, t, WIDTH, HEIGHT)

        assert assignments == []

    def test_a_detection_along_the_column_axis_still_matches(self):
        """The fix must not tighten the (already-correct) column tolerance."""
        nodes = self._single_row()
        target = nodes[2]
        ann = _ann(0, target.gps_cx, target.gps_cy + 20.0)
        R, t = _identity()

        assignments, _ = _final_assignment(nodes, [ann], R, t, WIDTH, HEIGHT)

        assert len(assignments) == 1
        assert assignments[0][1].plot_id == "R1C3"


class TestEdgeVisibility:
    def test_sliver_stays_a_candidate_and_reports_low_visibility(self):
        """Edge slivers are kept and flagged, not dropped. Dropping them left
        their detections with no correct partner; visible_ratio lets the
        downstream aggregation down-rank them instead."""
        visible = _node("P1", 1, 1, 100.0, 100.0, half=40.0)
        sliver = GridNode(plot_id="P2", row=1, col=2, gps_cx=10.0, gps_cy=100.0,
                          gps_polygon=box(-90, 60, 10, 140))
        R, t = _identity()

        assignments, predicted = _final_assignment([visible, sliver], [], R, t, 200, 200)

        by_id = {p.plot_id: p for p in predicted}
        assert set(by_id) == {"P1", "P2"}
        assert by_id["P2"].visible_ratio < MIN_EDGE_VISIBLE_RATIO
        assert by_id["P1"].visible_ratio == pytest.approx(1.0)

    def test_fully_visible_node_keeps_normal_behaviour(self):
        visible = _node("P1", 1, 1, 100.0, 100.0, half=20.0)
        R, t = _identity()

        assignments, predicted = _final_assignment([visible], [], R, t, 200, 200)

        assert assignments == []
        assert len(predicted) == 1
        assert predicted[0].plot_id == "P1"
        assert predicted[0].visible_ratio == pytest.approx(1.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
