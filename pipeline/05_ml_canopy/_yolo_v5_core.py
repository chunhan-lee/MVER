"""Internal geometry, ICP, data-structures, and drawing for v5 YOLO-rotation.

Consolidates code from run_yolo_rotation_v2/v3/v4 so that v5 (and canopy_seg_check)
have no dependency on those versioned modules.

Public API consumed by _yolo_v5_pipeline.py, run_yolo_rotation_v5.py, canopy_seg_check.py,
and ml_step56.py:
    GridNode, _CaptureCache, _S1Result
    _project_all_plots, _is_interior, _icp_grid_align, _final_assignment
    _svd_procrustes, _compute_mean_residual, _max_grid_drift
    draw_overlay_v2
    MIN_EDGE_PX, MIN_MATCHES, CONV_THRESH_PX, ICP_DIST_FRAC, ASSIGN_DIST_FRAC
    CONSENSUS_THRESH_DEG, MIN_CONSENSUS_ANCHORS, POST_FALLBACK_THRESH_DEG
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.canopy_segment.canopy_alignment import strategy4_image_lattice as strategy4
from pipeline.plot_extraction.image_geo import project_polygon_to_pixels
from pipeline.plot_extraction.extractor import scale_polygon_by_centroid

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
MIN_EDGE_PX              = 50     # anchor: bbox edge >= this from image border (px)
MIN_EDGE_VISIBLE_RATIO   = 0.30   # below this an assignment is reported low-quality (not dropped)
MIN_MATCHES              = 4      # min matched pairs for ICP / Procrustes
PARTIAL_BOX_FRAC         = 0.75   # ICP ignores boxes below this × the capture's median box area
MAX_ICP_ITER             = 8      # maximum ICP iterations
CONV_THRESH_PX           = 0.5    # convergence: max position shift < this (px)
ICP_DIST_FRAC            = 1.0    # ICP match gate = ICP_DIST_FRAC × avg_spacing
ASSIGN_DIST_FRAC         = 0.5    # final assign gate = ASSIGN_DIST_FRAC × min_spacing
CONSENSUS_THRESH_DEG     = 2.0    # |rot_i - median_rot| < this → consensus candidate
MIN_CONSENSUS_ANCHORS    = 8      # n_interior anchors >= this → quality capture
POST_FALLBACK_THRESH_DEG = 3.0    # Safety A: |rot_s1 - global_rot| > this → fallback
# Safety A, drift limb. With the origin pinned, the linear part is the only way
# left for the grid to walk off the consensus labelling, and it does so as a
# gradient: zero at the anchor, worst at the frame corner. Measure that directly
# rather than through a scale threshold — half a cell is the exact point where a
# node starts landing on its neighbour, and it needs no tuned constant.
MAX_GRID_DRIFT_FRAC = 0.5
RESIDUAL_IQR_FACTOR      = 1.5    # Safety B: residual > median + k×IQR → re-assign
PRED_ASSIGN_RATIO_GATE   = 0.75   # Safety B: n_predicted/n_assigned > this (compound)
MIN_FIT_SCALE            = 0.80   # similarity fit: clamp scale to a sane band
MAX_FIT_SCALE            = 1.25

_ROW_COLORS_HEX = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]
_LBL_TH, _PAD = 2, 4
# Label/meta line height as a fraction of the plot's own short-side length in
# pixels, replacing the old fixed 0.70/0.52 font scales that only looked
# right at the plot pixel sizes of the original (lower-altitude) flights.
_LBL_FS_FRAC, _META_FS_FRAC = 0.30, 0.22
MIN_LABEL_PX = 6.0   # horizontal text below this glyph height rotates instead


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class GridNode:
    """Shapefile plot projected to cropped image coordinates (GPS, uncorrected)."""
    plot_id: str
    row: int
    col: int
    gps_cx: float
    gps_cy: float
    gps_polygon: Polygon


@dataclass
class _CaptureCache:
    capture_idx: str
    stem: str
    mat_png: Path
    meta_row: pd.Series
    nodes: list[GridNode]
    all_anns: list[strategy4.CanopyAnnotation]
    interior_anns: list[strategy4.CanopyAnnotation]
    width: int
    height: int


@dataclass
class _S1Result:
    cache:          _CaptureCache
    R:              np.ndarray
    t:              np.ndarray
    rot_s1:         float
    trans_px:       float
    n_icp_iters_s1: int
    fallback_a:     bool
    assignments:    list
    predicted:      list
    mean_residual:  float
    s0_rot_deg:     float


# --------------------------------------------------------------------------- #
# GPS projection
# --------------------------------------------------------------------------- #
def _project_all_plots(
    plots_gdf: Any,
    meta_row: pd.Series,
    cfg: dict[str, Any],
) -> list[GridNode]:
    """Project all shapefile plots to pixel coords without in-frame filter."""
    crop_x, crop_y = strategy4._crop_offsets(cfg)
    cam = strategy4._build_camera_params(meta_row, cfg)
    nodes: list[GridNode] = []
    for _, row in plots_gdf.iterrows():
        scaled = scale_polygon_by_centroid(row.geometry, 0.90)
        if scaled.is_empty:
            continue
        px = project_polygon_to_pixels(scaled, cam)
        valid = px[~np.isnan(px).any(axis=1)]
        if len(valid) < 3:
            continue
        cropped = valid.copy()
        cropped[:, 0] -= crop_x
        cropped[:, 1] -= crop_y
        poly = strategy4._largest_polygon(Polygon(cropped).buffer(0))
        if poly is None:
            continue
        nodes.append(GridNode(
            plot_id=str(row["plot_id"]),
            row=int(row["ROW"]),
            col=int(row["COL"]),
            gps_cx=float(poly.centroid.x),
            gps_cy=float(poly.centroid.y),
            gps_polygon=poly,
        ))
    return nodes


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _is_interior(ann: strategy4.CanopyAnnotation, w: int, h: int) -> bool:
    x1, y1, x2, y2 = ann.bbox
    return (x1 >= MIN_EDGE_PX and y1 >= MIN_EDGE_PX
            and x2 <= w - MIN_EDGE_PX and y2 <= h - MIN_EDGE_PX)


def _svd_procrustes(
    src: np.ndarray, dst: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a 2-D similarity M (rotation + uniform scale) and translation t
    such that dst ≈ M @ src + t.  Umeyama (1991).

    Scale is part of the fit, not an extra: the GPS→pixel projection carries a
    residual scale error (altitude, terrain, intrinsics), and a rotation-only
    fit leaves it as a gradient across the frame. On the 2026 grid (1.5 m plot
    pitch = 81 px, assignment gate 40 px) that gradient put the frame-edge
    plots right on the gate, which is where the off-by-one mislabels appeared.
    """
    sm, dm = src.mean(0), dst.mean(0)
    src_c, dst_c = src - sm, dst - dm
    U, S, Vt = np.linalg.svd(src_c.T @ dst_c)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) > 0 else -1.0
    if d < 0:
        Vt[-1, :] *= -1
    R = Vt.T @ U.T
    var = float((src_c ** 2).sum())
    scale = float((S[:-1].sum() + d * S[-1]) / var) if var > 0 else 1.0
    # A projection this good never needs more than a few percent; anything
    # beyond that is a bad correspondence set, not a real scale error, and
    # letting ICP chase it would collapse or explode the grid.
    scale = float(np.clip(scale, MIN_FIT_SCALE, MAX_FIT_SCALE))
    M = scale * R
    return M, dm - M @ sm


def _transform_poly(poly: Polygon, R: np.ndarray, t: np.ndarray) -> Polygon:
    pts = np.array(poly.exterior.coords, dtype=np.float64)
    return Polygon((R @ pts.T).T + t)


def _make_proj(
    node: GridNode, poly: Polygon, cx: float, cy: float, w: int, h: int,
) -> strategy4.PlotProjection:
    b = poly.bounds
    bbox = (max(0, int(b[0])), max(0, int(b[1])),
            min(w, int(b[2]) + 1), min(h, int(b[3]) + 1))
    return strategy4.PlotProjection(
        plot_id=node.plot_id, row=node.row, col=node.col,
        polygon=poly, centroid_col=cx, centroid_row=cy,
        bbox=bbox,
        visible_ratio=strategy4._polygon_visible_ratio(poly, w, h),
        edge_clearance_px=strategy4._polygon_edge_clearance(poly, w, h),
    )


def _grid_axis(
    vecs: list[np.ndarray], default: tuple[float, float],
) -> tuple[np.ndarray, float]:
    """Unit direction and median length of a set of neighbour-offset vectors.

    The row and column axes of the plot lattice are measured separately because
    their pitches differ by 5x on this field (7.8 m between rows, 1.5 m between
    columns), so a single isotropic tolerance is either too tight one way or
    too loose the other.
    """
    if not vecs:
        return np.array(default, dtype=float), 80.0
    arr = np.asarray(vecs, dtype=float)
    med = float(np.median(np.hypot(arr[:, 0], arr[:, 1])))
    mean_dir = arr.mean(axis=0)
    n = float(np.hypot(*mean_dir))
    axis = mean_dir / n if n > 0 else np.array(default, dtype=float)
    return axis, (med if med > 0 else 80.0)


def _spacing(gps: np.ndarray) -> float:
    """Median nearest-neighbour distance among GPS point set."""
    if gps.shape[0] < 2:
        return 80.0
    nn: list[float] = []
    for i in range(gps.shape[0]):
        d = np.hypot(gps[:, 0] - gps[i, 0], gps[:, 1] - gps[i, 1])
        d[i] = np.inf
        nn.append(float(d.min()))
    return float(np.median(nn))


# --------------------------------------------------------------------------- #
# ICP grid alignment (supports optional global-init warm start)
# --------------------------------------------------------------------------- #
def _icp_grid_align(
    nodes: list[GridNode],
    interior_anns: list[strategy4.CanopyAnnotation],
    width: int,
    height: int,
    R_init: np.ndarray | None = None,
    t_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """ICP alignment.  R_init/t_init supply warm start (prevents false minima).

    A warm start carries an *absolute labelling*: it places plot (row, col) at a
    specific pixel. Refining the translation freely destroys that, because the
    plot lattice is periodic — sliding the whole grid one column pitch lands
    every node on its neighbour's detection and the residual is just as good (or
    better) there, so nothing pulls it back and the entire capture comes out off
    by one column. That is exactly the failure seen on 0012 / 0019 / 0033.

    So when warm-started, only the linear part (rotation + scale) is refined and
    the grid is held at the origin the warm start gave it. A whole-step slip
    then requires a translation that this code can no longer produce.

    Truncated boxes are left out of the fit (they stay assignable afterwards). A
    box cut short by a plot gap or the frame has its centroid pulled toward its
    surviving half, and the one isotropic scale absorbs that by shrinking the
    whole lattice: BBG 2026-07-09 capture 0024 had three half-width boxes in
    row 1 (85 px off along the row), scale 0.917 against 0.971 next door, and
    the squeezed column pitch put row 1's last plots one column off. Safety A's
    drift stayed at 0.41 < 0.5, and a scale gate cannot help, because HAL
    captures 0063-0073 genuinely sit at 0.90-0.93.
    """
    if len(interior_anns) > MIN_MATCHES:
        area = np.array([(a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]) for a in interior_anns])
        keep = area >= PARTIAL_BOX_FRAC * np.median(area)
        if keep.sum() >= MIN_MATCHES:
            interior_anns = [a for a, k in zip(interior_anns, keep) if k]
    R_default = R_init.copy() if R_init is not None else np.eye(2, dtype=float)
    t_default = t_init.copy() if t_init is not None else np.zeros(2, dtype=float)
    pin_origin = t_init is not None

    if len(nodes) < MIN_MATCHES or len(interior_anns) < MIN_MATCHES:
        return R_default, t_default, 0

    gps = np.array([[n.gps_cx, n.gps_cy] for n in nodes], dtype=np.float64)
    anc = np.array([[a.centroid_col, a.centroid_row] for a in interior_anns],
                   dtype=np.float64)
    avg_sp = _spacing(gps)

    # Anchor = centroid of the initially in-frame nodes, fixed once. Pinning the
    # raw translation `t` instead would not work: the linear part multiplies GPS
    # pixel coordinates up to ~2000 px from the origin, so a 5 % scale change
    # alone would walk the frame edge a whole pitch even with `t` untouched.
    anchor = anchor_dst = None
    if pin_origin:
        cur0 = (R_default @ gps.T).T + t_default
        m0 = ((cur0[:, 0] >= 0) & (cur0[:, 0] <= width) &
              (cur0[:, 1] >= 0) & (cur0[:, 1] <= height))
        anchor = gps[m0].mean(axis=0) if m0.any() else gps.mean(axis=0)
        anchor_dst = R_default @ anchor + t_default

    R, t = R_default.copy(), t_default.copy()
    it = 0
    for it in range(MAX_ICP_ITER):
        cur = (R @ gps.T).T + t
        mask = ((cur[:, 0] >= 0) & (cur[:, 0] <= width) &
                (cur[:, 1] >= 0) & (cur[:, 1] <= height))
        ifidx = np.where(mask)[0]
        if len(ifidx) < MIN_MATCHES:
            break
        ifpts = cur[ifidx]

        dist = np.full((len(ifpts), len(anc)), 1e6, dtype=np.float64)
        gate = avg_sp * ICP_DIST_FRAC
        for i in range(len(ifpts)):
            d = np.hypot(ifpts[i, 0] - anc[:, 0], ifpts[i, 1] - anc[:, 1])
            dist[i] = np.where(d <= gate, d, 1e6)
        ri, ci = _assign_or_skip(dist, gate)
        pairs = [(int(ri[k]), int(ci[k])) for k in range(len(ri))]
        if len(pairs) < MIN_MATCHES:
            break

        src = np.array([gps[ifidx[pi]] for pi, _ in pairs])
        dst = np.array([anc[ai] for _, ai in pairs])
        nR, nt = _svd_procrustes(src, dst)
        if pin_origin:
            nt = anchor_dst - nR @ anchor

        new_cur = (nR @ gps.T).T + nt
        max_delta = float(np.max(np.hypot(*(new_cur - cur).T)))
        R, t = nR, nt
        if max_delta < CONV_THRESH_PX:
            break

    return R, t, it + 1


def _assign_or_skip(cost: np.ndarray, skip_cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Hungarian match of every row (node) to a column, or to nothing at `skip_cost`.

    `cost` holds 1e6 where a pair is outside the gate. Plain Hungarian must give every
    node a partner, so a node whose own detection is missing (cut by the interior
    filter, or not detected) takes its neighbour's, that one takes the next, and the
    whole row shifts a column (SIL 2026-06-09 capture 0005: R17 C3-C1 one column off,
    which then tilted the pinned-origin ICP by 2.3 deg). Letting a node go unmatched
    for the price of the gate makes that chain cost more than the one missing pair.
    Returns (row, col) index arrays of the real, in-gate pairs only.
    """
    n, m = cost.shape
    if m == 0:
        return np.empty(0, int), np.empty(0, int)
    skip = np.full((n, n), 1e6)
    # A hair above the gate, so a lone in-gate pair always beats skipping, even on the gate.
    np.fill_diagonal(skip, np.nextafter(skip_cost, np.inf))
    ri, ci = linear_sum_assignment(np.hstack([cost, skip]))
    keep = (ci < m) & (cost[ri, np.minimum(ci, m - 1)] < 1e6)
    return ri[keep], ci[keep]


def _max_grid_drift(
    nodes: list[GridNode],
    R: np.ndarray, t: np.ndarray,
    R_init: np.ndarray, t_init: np.ndarray,
    width: int, height: int,
) -> float:
    """Furthest an in-frame node moves from its warm-start position, in cell widths.

    This is the quantity that decides whether a capture can be mislabelled: below
    0.5 no node has reached its neighbour's cell, so whatever the fit did, every
    plot still carries the label the warm start gave it.
    """
    if not nodes:
        return 0.0
    gps = np.array([[n.gps_cx, n.gps_cy] for n in nodes], dtype=np.float64)
    base = (R_init @ gps.T).T + t_init
    cur = (R @ gps.T).T + t
    m = ((base[:, 0] >= 0) & (base[:, 0] <= width) &
         (base[:, 1] >= 0) & (base[:, 1] <= height))
    if not m.any():
        return 0.0
    return float(np.max(np.hypot(*(cur[m] - base[m]).T)) / _spacing(gps))


def _fit_axis_line(idx: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    """Least-squares line of node centre vs grid index along one axis.

    Needs three distinct indices, not two: a two-point fit is exact, so a single
    bad match would define the whole line instead of being averaged out by it.
    """
    if np.unique(idx).size < 3:
        return None
    return np.polyfit(idx, pts, 1)   # (2, 2): [slope_xy, intercept_xy]


def _predict_node_centres(
    rc_list: list[tuple[int, int]],
    affine_pos: np.ndarray,
    occupied: dict[tuple[int, int], np.ndarray],
    max_shift: float,
) -> np.ndarray:
    """Refine every node centre by per-row and per-column line regression.

    One global similarity cannot describe the node positions better than about
    0.25 cell (measured p90 over 2356 assignments on 2026-05-15, and that is for
    fully-visible plots): lens-distortion residual, terrain relief and
    perspective are simply not affine. Each grid row and each grid column is
    still a straight, evenly-spaced line in the image, so fitting those lines to
    the detections that already matched absorbs the smooth part of the warp and
    carries the unmatched nodes along with it.

    A prediction may not move a node more than `max_shift` px from its affine
    position; beyond that the regression is being driven by a bad match, and
    letting it through is how a local fit turns into a relabelling.
    """
    rows: dict[int, list[tuple[int, np.ndarray]]] = {}
    cols: dict[int, list[tuple[int, np.ndarray]]] = {}
    for (r, c), p in occupied.items():
        rows.setdefault(r, []).append((c, p))
        cols.setdefault(c, []).append((r, p))

    def _line(samples: list[tuple[int, np.ndarray]]) -> np.ndarray | None:
        return _fit_axis_line(np.array([s[0] for s in samples], dtype=float),
                              np.array([s[1] for s in samples], dtype=float))

    row_ln = {r: _line(s) for r, s in rows.items()}
    col_ln = {c: _line(s) for c, s in cols.items()}

    out = affine_pos.copy()
    for i, (r, c) in enumerate(rc_list):
        preds = []
        if row_ln.get(r) is not None:
            preds.append(row_ln[r][0] * c + row_ln[r][1])
        if col_ln.get(c) is not None:
            preds.append(col_ln[c][0] * r + col_ln[c][1])
        if not preds:
            continue
        d = np.mean(preds, axis=0) - affine_pos[i]
        n = float(np.hypot(*d))
        out[i] = affine_pos[i] + (d if n <= max_shift else d / n * max_shift)
    return out


def _gated_match(
    ann_pts: np.ndarray, node_pts: np.ndarray,
    row_ax: np.ndarray, col_ax: np.ndarray, tol_row: float, tol_col: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hungarian match on the elliptical grid radius.

    Cost is the grid radius, not pixel distance: 1.0 sits exactly on the gate in
    both directions, so Hungarian trades the two axes fairly even though their
    pitches differ 5x on this field.
    """
    dist = np.full((len(ann_pts), len(node_pts)), 1e6, dtype=np.float64)
    for ai in range(len(ann_pts)):
        delta = ann_pts[ai] - node_pts
        radius = np.hypot(np.abs(delta @ row_ax) / tol_row,
                          np.abs(delta @ col_ax) / tol_col)
        dist[ai] = np.where(radius <= 1.0, radius, 1e6)
    # ponytail: plain Hungarian here; _assign_or_skip changed nothing on 5 flights
    # (valid/icp_cascade_fix/). Switch if a final-match cascade ever shows up.
    ri, ci = linear_sum_assignment(dist)
    return dist, ri, ci


# --------------------------------------------------------------------------- #
# Final assignment (grid-constrained, all detections)
# --------------------------------------------------------------------------- #
def _final_assignment(
    nodes: list[GridNode],
    all_anns: list[strategy4.CanopyAnnotation],
    R: np.ndarray,
    t: np.ndarray,
    width: int,
    height: int,
) -> tuple[
    list[tuple[strategy4.CanopyAnnotation, strategy4.PlotProjection, float]],
    list[strategy4.PlotProjection],
]:
    gps = np.array([[n.gps_cx, n.gps_cy] for n in nodes], dtype=np.float64)
    corr = (R @ gps.T).T + t

    in_mask = ((corr[:, 0] >= 0) & (corr[:, 0] <= width) &
               (corr[:, 1] >= 0) & (corr[:, 1] <= height))
    ifidx = np.where(in_mask)[0]
    if len(ifidx) == 0:
        return [], []

    node_pos = {(nodes[gi].row, nodes[gi].col): corr[gi] for gi in ifidx}
    row_vecs, col_vecs = [], []
    for (r, c), cp in node_pos.items():
        if (r + 1, c) in node_pos:
            row_vecs.append(node_pos[(r + 1, c)] - cp)
        if (r, c + 1) in node_pos:
            col_vecs.append(node_pos[(r, c + 1)] - cp)
    # Rows run roughly down the frame, columns roughly across it — only used
    # when a capture sees no neighbouring pair in that direction at all.
    row_ax, row_sp = _grid_axis(row_vecs, (0.0, 1.0))
    col_ax, col_sp = _grid_axis(col_vecs, (1.0, 0.0))
    # A capture that sees only a single ROW (edge-of-field pass) has no
    # row_vecs to fit, and the hardcoded fallback direction above is not
    # guaranteed to be perpendicular to whatever col_ax was actually fit
    # from real data. When it isn't, the elliptical gate loses its
    # constraint on the axis that actually separates unrelated canopy
    # strips, and Hungarian is free to swap neighbouring plots between them
    # (seen on 2025-04-25 captures 0001-0006: ROW=1 only in frame, row_ax
    # defaulted to (0,1), which coincided with the real col_ax).
    if not row_vecs and col_vecs:
        row_ax = np.array([-col_ax[1], col_ax[0]])
    elif not col_vecs and row_vecs:
        col_ax = np.array([-row_ax[1], row_ax[0]])
    tol_row = max(row_sp * ASSIGN_DIST_FRAC, 1e-6)
    tol_col = max(col_sp * ASSIGN_DIST_FRAC, 1e-6)

    # Every in-frame node stays a candidate, including the slivers at the image
    # border. Dropping them pre-match (an earlier attempt) left their detections
    # with no correct partner, and Hungarian — being a global optimum — then
    # cascaded them onto the neighbouring row/col. Low visibility is reported
    # downstream via PlotProjection.visible_ratio instead: missing a half-visible
    # plot is recoverable, crediting its canopy to the wrong plot is not.
    ann_pts = np.array([[a.centroid_col, a.centroid_row] for a in all_anns],
                       dtype=np.float64)
    if_pts = corr[ifidx]

    # Pass 1 places enough detections to measure where each row and column
    # actually runs; pass 2 re-matches against those measured lines. Pass 1's
    # labelling is what the regression is built on, so this refines positions
    # only — it cannot renumber the grid.
    dist, ri, ci = _gated_match(ann_pts, if_pts, row_ax, col_ax, tol_row, tol_col)
    occupied = {(nodes[int(ifidx[b])].row, nodes[int(ifidx[b])].col): ann_pts[a]
                for a, b in zip(ri, ci) if dist[a, b] < 1e6}
    if occupied:
        rc_list = [(nodes[gi].row, nodes[gi].col) for gi in ifidx]
        if_pts = _predict_node_centres(rc_list, if_pts, occupied,
                                       max_shift=min(tol_row, tol_col))
        dist, ri, ci = _gated_match(ann_pts, if_pts, row_ax, col_ax,
                                    tol_row, tol_col)

    proj_by_gi: dict[int, strategy4.PlotProjection] = {}
    for k, gi in enumerate(ifidx):
        # The refined centre moves the plot outline with it — downstream SAM2
        # prompting and VI extraction use this polygon, not just the centroid.
        shift = if_pts[k] - corr[gi]
        new_poly = _transform_poly(nodes[gi].gps_polygon, R, t + shift)
        proj_by_gi[int(gi)] = _make_proj(nodes[gi], new_poly, float(if_pts[k, 0]),
                                         float(if_pts[k, 1]), width, height)

    assignments: list[tuple[strategy4.CanopyAnnotation, strategy4.PlotProjection, float]] = []
    matched_gi: set[int] = set()
    for a, b in zip(ri, ci):
        if dist[a, b] >= 1e6:
            continue
        gi = int(ifidx[b])
        score = float(1.0 - dist[a, b])  # 1.0 = dead centre, 0.0 = on the gate
        assignments.append((all_anns[a], proj_by_gi[gi], score))
        matched_gi.add(gi)

    predicted = [proj_by_gi[int(gi)] for gi in ifidx if int(gi) not in matched_gi]
    return assignments, predicted


# --------------------------------------------------------------------------- #
# Residual
# --------------------------------------------------------------------------- #
def _compute_mean_residual(
    assignments: list[tuple[strategy4.CanopyAnnotation, strategy4.PlotProjection, float]],
) -> float:
    """Mean detection-to-node distance AFTER the per-row/col refinement.

    Note for anyone reading `mean_residual_px` in assignment_quality.csv: since
    the two-pass fit, this is the residual left over once the row/column lines
    have been fitted, not the raw projection error — it is smaller across the
    board and no longer comparable with runs before that change. Safety B still
    works on it because that test is relative (median + 1.5xIQR across the
    flight) and because `_predict_node_centres` clamps at half a cell, so a
    capture whose transform is genuinely wrong cannot be refined into looking
    healthy.
    """
    if not assignments:
        return 0.0
    return float(np.mean([
        np.hypot(ann.centroid_col - proj.centroid_col,
                 ann.centroid_row - proj.centroid_row)
        for ann, proj, _ in assignments
    ]))


# --------------------------------------------------------------------------- #
# Overlay drawing
# --------------------------------------------------------------------------- #
def _hex_bgr(h: str) -> tuple[int, int, int]:
    v = h.lstrip("#")
    return int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16)


def _row_color(row: int) -> tuple[int, int, int]:
    return _hex_bgr(_ROW_COLORS_HEX[(row - 1) % len(_ROW_COLORS_HEX)])


def _txt(
    canvas: np.ndarray,
    text: str,
    pos: tuple[int, int],
    fs: float,
    color: tuple[int, int, int],
    thick: int = 1,
    pad: int = _PAD,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, fs, thick)
    x, y = max(0, pos[0]), max(th + bl + pad, pos[1])
    cv2.rectangle(canvas, (x - pad, y - th - pad), (x + tw + pad, y + bl + pad), (0, 0, 0), -1)
    cv2.putText(canvas, text, (x, y), font, fs, color, thick, cv2.LINE_AA)


def _polygon_orientation(geom) -> tuple[float, float, float]:
    """Long-axis angle (deg, atan2 convention in raw x-right/y-down pixel
    space) and (long, short) side lengths of a polygon's minimum rotated
    bounding rectangle — used to size and rotate its label to the plot.

    ponytail: same angle math as pipeline/visualization.py::
    _polygon_long_axis_angle, duplicated rather than imported — that module
    drags in matplotlib/geopandas and this runs per-plot in the ML canopy
    hot path.
    """
    try:
        mrr = geom.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords[:4])
        edges = [
            (coords[(i + 1) % 4][0] - coords[i][0],
             coords[(i + 1) % 4][1] - coords[i][1])
            for i in range(4)
        ]
        lengths = [float(np.hypot(dx, dy)) for dx, dy in edges]
        long_i = int(np.argmax(lengths))
        long_len = lengths[long_i]
        short_len = lengths[(long_i + 1) % 4]
        dx, dy = edges[long_i]
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if angle > 90.0:
            angle -= 180.0
        elif angle <= -90.0:
            angle += 180.0
        return angle, long_len, short_len
    except Exception:
        return 0.0, 0.0, 0.0


def _fit_font_scale(
    text: str, width_px: float, height_px: float, thick: int,
    min_fs: float = 0.05, max_fs: float = 1.1,
) -> float:
    """Largest OpenCV font scale that fits `text` in a width_px x height_px box.
    Font scale is linear in glyph size, so this measures once at scale=1.0 and
    scales directly rather than guessing/iterating.

    min_fs is deliberately far below anything readable: _label_box needs to see
    the true fitted size to decide whether horizontal text is viable, and a
    clamp near the readability floor would hide exactly that signal.
    """
    if width_px <= 0 or height_px <= 0:
        return min_fs
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, thick)
    return float(np.clip(min(height_px / max(th + bl, 1.0), width_px / max(tw, 1.0)),
                         min_fs, max_fs))


def _cap_height_at_1(text: str, thick: int) -> float:
    """Glyph height of `text` at font scale 1.0, so px targets can be inverted."""
    return float(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, thick)[0][1])


def _label_box(
    geom, probe_text: str, thick: int,
) -> tuple[float, float, float]:
    """(angle_deg, along_px, across_px) — the space a label may use on `geom`.

    Horizontal wins by default: `_txt_block` can only rotate via warpAffine,
    which resamples the glyphs and visibly blurs them, and near-vertical text
    is harder to scan across a 264-plot frame anyway. The plot's long axis is
    used only when horizontal text would come out under MIN_LABEL_PX tall —
    the case that appears on narrow plots shot from higher altitude, where
    unreadably small beats blurry.
    """
    try:
        if geom.is_empty:  # centroid of an empty geometry raises in GEOS
            return 0.0, 0.0, 0.0
        minx, miny, maxx, maxy = geom.bounds
        # Horizontal text must span the plot along a horizontal line through its
        # centroid. The axis-aligned bounding box overstates that badly for a
        # narrow plot tilted a few degrees — an 18 px wide row tilted 5 deg has
        # a 47 px wide bbox, and text sized to that spills onto its neighbours.
        cy = float(geom.centroid.y)
        span = float(geom.intersection(
            LineString([(minx - 1.0, cy), (maxx + 1.0, cy)])).length)
    except (ValueError, TypeError, AttributeError):
        return 0.0, 0.0, 0.0
    flat_h = maxy - miny
    fs = _fit_font_scale(probe_text, span * 0.9, flat_h * _LBL_FS_FRAC, thick)
    if fs * _cap_height_at_1(probe_text, thick) >= MIN_LABEL_PX:
        return 0.0, span, flat_h
    angle, long_len, short_len = _polygon_orientation(geom)
    return angle, long_len, short_len


def _paste_masked(canvas: np.ndarray, src: np.ndarray, mask: np.ndarray, x0: int, y0: int) -> None:
    """Copy `src` onto `canvas` at (x0, y0) wherever `mask` is set, clipped to bounds."""
    H, W = canvas.shape[:2]
    h, w = src.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, W - x0), min(h, H - y0)
    dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    region = canvas[dy0:dy1, dx0:dx1]
    m = mask[sy0:sy1, sx0:sx1].astype(bool)
    region[m] = src[sy0:sy1, sx0:sx1][m]


def _txt_block(
    canvas: np.ndarray,
    lines: list[tuple[str, float, tuple[int, int, int], int]],
    center: tuple[float, float],
    angle_deg: float,
    pad: int = _PAD,
) -> None:
    """Draw stacked ``(text, fontScale, color, thickness)`` lines centered at
    `center`, rotated to align with `angle_deg` (from _polygon_orientation),
    each on its own black background bar for contrast against the photo.

    cv2.putText has no native rotation: this renders unrotated onto a scratch
    buffer sized to its own diagonal (so a rotated corner never clips),
    rotates the buffer with warpAffine, then pastes the non-black pixels.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(t, font, fs, th) for t, fs, _, th in lines]
    line_h = [th_px + bl + 2 * pad for (_, th_px), bl in sizes]
    block_w = max(tw for (tw, _), _ in sizes) + 2 * pad
    block_h = sum(line_h)

    if abs(angle_deg) < 0.5:
        # Unrotated: draw straight onto the canvas. Going through warpAffine
        # anyway would resample every glyph for nothing — that blur is what
        # made the labels hard to read, and the scratch buffer is also the
        # expensive half of overlay drawing.
        x0 = int(round(center[0] - block_w / 2))
        y = int(round(center[1] - block_h / 2))
        for (text, fs, color, th), ((_, th_px), bl) in zip(lines, sizes):
            h = th_px + bl + 2 * pad
            cv2.rectangle(canvas, (x0, y), (x0 + block_w, y + h), (0, 0, 0), -1)
            cv2.putText(canvas, text, (x0 + pad, y + pad + th_px),
                        font, fs, color, th, cv2.LINE_AA)
            y += h
        return

    diag = int(np.hypot(block_w, block_h)) + 4
    sub = np.zeros((diag, diag, 3), dtype=np.uint8)
    mask = np.zeros((diag, diag), dtype=np.uint8)
    ox, oy = (diag - block_w) // 2, (diag - block_h) // 2
    y = oy
    for (text, fs, color, th), ((tw, th_px), bl) in zip(lines, sizes):
        h = th_px + bl + 2 * pad
        cv2.rectangle(sub, (ox, y), (ox + block_w, y + h), (0, 0, 0), -1)
        cv2.rectangle(mask, (ox, y), (ox + block_w, y + h), 255, -1)
        cv2.putText(sub, text, (ox + pad, y + pad + th_px), font, fs, color, th, cv2.LINE_AA)
        y += h

    # cv2.getRotationMatrix2D's positive angle is CCW as displayed on screen;
    # our angle is atan2(dy, dx) in raw (x-right, y-down) pixel space, so it
    # must be negated to land the horizontal baseline on the long axis.
    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), -angle_deg, 1.0)
    rot_sub = cv2.warpAffine(sub, M, (diag, diag), flags=cv2.INTER_LINEAR)
    rot_mask = cv2.warpAffine(mask, M, (diag, diag), flags=cv2.INTER_NEAREST)

    x0, y0 = int(round(center[0] - diag / 2)), int(round(center[1] - diag / 2))
    _paste_masked(canvas, rot_sub, rot_mask, x0, y0)


def draw_overlay_v2(
    image: np.ndarray,
    all_anns: list[strategy4.CanopyAnnotation],
    assignments: list[tuple[strategy4.CanopyAnnotation, strategy4.PlotProjection, float]],
    predicted_projs: list[strategy4.PlotProjection],
    n_iters: int,
    rot_deg: float,
    trans_px: float,
    out_path: Path,
) -> None:
    canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ann_to_proj: dict[int, tuple[strategy4.PlotProjection, float]] = {
        ann.index: (proj, score) for ann, proj, score in assignments
    }

    # Pass 1: work out how much room every label has, but don't draw yet.
    # A font scale fitted per-box makes the same plot_id render at wildly
    # different sizes across one image depending on that plot's own pixel
    # footprint — the fix is one scale per text role (label vs meta), sized
    # to the tightest box that role appears in across the whole capture.
    #
    # A handful of near-zero-area edge slivers (or degenerate annotations)
    # fit at the absolute floor (_fit_font_scale's min_fs) regardless of the
    # image; letting one of those set the global scale shrank every plot_id
    # on the frame to an unreadable dot for the sake of a single sliver. Such
    # candidates are excluded from the global-minimum vote — they still get
    # drawn, at whatever scale the readable majority settles on, same as any
    # other edge sliver the pipeline already keeps-but-flags rather than
    # dropping.
    _FS_FLOOR = 0.05

    def _fold(best: float, candidate: float) -> float:
        return min(best, candidate) if candidate > _FS_FLOOR + 1e-9 else best

    matched_items: list[tuple[Any, Any, float, float, float, float]] = []
    unmatched_items: list[tuple[Any, float, float, float]] = []
    predicted_items: list[tuple[Any, float, float, float]] = []
    global_lbl_fs = 1.1
    global_meta_fs = 1.1

    for ann in all_anns:
        if ann.index in ann_to_proj:
            proj, score = ann_to_proj[ann.index]
            angle, along, across = _label_box(proj.polygon, proj.plot_id, _LBL_TH)
            candidate = _fit_font_scale(proj.plot_id, along * 0.9, across * _LBL_FS_FRAC, _LBL_TH)
            global_lbl_fs = _fold(global_lbl_fs, candidate)
            rowcol_text = f"R{proj.row} C{proj.col}"
            meta_text = f"s={score:.2f}"
            for t in (rowcol_text, meta_text):
                global_meta_fs = _fold(
                    global_meta_fs, _fit_font_scale(t, along * 0.9, across * _META_FS_FRAC, 1))
            matched_items.append((ann, proj, score, angle, along, across))
        else:
            angle, along, across = _label_box(ann.polygon, "?", _LBL_TH)
            global_lbl_fs = _fold(
                global_lbl_fs, _fit_font_scale("?", along * 0.9, across * _LBL_FS_FRAC, _LBL_TH))
            unmatched_items.append((ann, angle, along, across))

    for proj in predicted_projs:
        angle, along, across = _label_box(proj.polygon, proj.plot_id, 1)
        global_meta_fs = _fold(
            global_meta_fs, _fit_font_scale(proj.plot_id, along * 0.9, across * _META_FS_FRAC, 1))
        predicted_items.append((proj, angle, along, across))

    # Every candidate was degenerate (pathological capture) — fall back to
    # the shared readability floor rather than leaving the 1.1 cap.
    if global_lbl_fs > 1.0:
        global_lbl_fs = _FS_FLOOR
    if global_meta_fs > 1.0:
        global_meta_fs = _FS_FLOOR

    lbl_th = 2 if global_lbl_fs >= 0.55 else 1

    # Pass 2: draw everything at the two image-wide scales settled above.
    for ann, proj, score, angle, along, across in matched_items:
        color = _row_color(proj.row)
        ppts = np.round(
            np.array(proj.polygon.exterior.coords[:-1], dtype=np.float32)
        ).astype(np.int32)
        pts = np.round(
            np.array(ann.polygon.exterior.coords[:-1], dtype=np.float32)
        ).astype(np.int32)
        cv2.polylines(canvas, [ppts], True, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [pts],  True, color,           3, cv2.LINE_AA)
        _txt_block(
            canvas,
            [(proj.plot_id, global_lbl_fs, color, lbl_th),
             (f"R{proj.row} C{proj.col}", global_meta_fs, (255, 255, 255), 1),
             (f"s={score:.2f}", global_meta_fs, (255, 255, 255), 1)],
            center=(float(ann.centroid_col), float(ann.centroid_row)),
            angle_deg=angle,
        )

    for ann, angle, along, across in unmatched_items:
        pts = np.round(
            np.array(ann.polygon.exterior.coords[:-1], dtype=np.float32)
        ).astype(np.int32)
        cv2.polylines(canvas, [pts], True, (110, 110, 110), 1, cv2.LINE_AA)
        _txt_block(
            canvas, [("?", global_lbl_fs, (220, 220, 220), lbl_th)],
            center=(float(ann.centroid_col), float(ann.centroid_row)),
            angle_deg=angle,
        )

    for proj, angle, along, across in predicted_items:
        ppts = np.round(
            np.array(proj.polygon.exterior.coords[:-1], dtype=np.float32)
        ).astype(np.int32)
        cv2.polylines(canvas, [ppts], True, (55, 55, 55), 1, cv2.LINE_AA)
        _txt_block(
            canvas, [(proj.plot_id, global_meta_fs, (90, 90, 90), 1)],
            center=(float(proj.centroid_col), float(proj.centroid_row)),
            angle_deg=angle,
        )

    # ASCII only: FONT_HERSHEY_SIMPLEX has no degree sign and rendered it as "??".
    if n_iters == 0:
        status = "ICP skipped (too few anchors) - GPS only"
    else:
        status = f"ICP iters={n_iters}  rot={rot_deg:+.1f}deg  |t|={trans_px:.0f}px"
    _txt(canvas, status, (10, 38), 0.65, (255, 255, 255), thick=2)

    cv2.imwrite(str(out_path), canvas)
