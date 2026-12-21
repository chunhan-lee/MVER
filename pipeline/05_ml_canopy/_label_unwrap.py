"""Repair label slips by unwrapping each capture's column-axis offset over the flight.

Why this exists
---------------
The plot lattice is periodic along the column axis, so one capture cannot tell
"offset +0.5 pitch" from "offset -0.5 pitch": both fit the detections equally well and
differ only by a whole column label. On BBG 2026 the offset between the global-consensus
lattice and the detections drifts smoothly along the flight (+0.5 pitch at the strip
ends, about 0 in the middle), so the capture where it crosses +-0.5 gets a partial slip:
the per-capture ICP compresses the lattice scale (0.885 against 0.98), the nodes beyond
the half-way column land on their neighbour's detection, and every label from there on
is one too high (2026-06-08 capture 0002: C5 labelled C6, up to C10).

The offset is a *phase* in units of one column pitch. Two consecutive captures see the
same columns and their offsets differ by far less than half a pitch, so the integer part
is recovered by chaining the phase over the capture sequence, as in interferometric phase
unwrapping. No ortho or SfM is needed: the neighbouring captures are the anchor. On
2026-06-08 the unwrapped offsets reproduce the ones measured against back-projection.

The lattice pitch of the global consensus is also a few percent short (the RTK altitude is
not the camera's), which smears the phase across a capture's columns; one flight-wide
pitch correction `delta` (fraction of a pitch per column) removes that.

Ambiguous steps
---------------
The chaining assumes the offset moves by far less than half a pitch between two captures. On a
flight with two directions (Altum HAL 2026-06-25) it steps by 0.4-0.7 pitch at every turn, so a
whole block of captures got one column added to its labels (46 % of plot-captures in a
neighbouring cell). A chain is now cut, and the next capture starts a new one, when the headings
differ by more than `MAX_HEADING_DEG`, when the two captures share no column, or when the step
is closer than `AMBIGUITY` to a half integer. On the 19 M3M flight dates checked, the plot
assignments are identical with and without the cuts.

A capture is only replaced when its current labels disagree with the unwrapped lattice
on at least `MIN_DISAGREE` detections, so captures the ICP fitted well keep their result.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pipeline.ml_canopy._yolo_v5_core import (
    _S1Result, _compute_mean_residual, _final_assignment,
)

logger = logging.getLogger(__name__)

MIN_PHASE_DETECTIONS = 4     # detections needed for a phase estimate
MIN_PHASE_COHERENCE = 0.6    # resultant length of the circular mean (1 = all agree)
MIN_DISAGREE = 2             # detections that must change label before a capture is replaced
ROW_GATE_FRAC = 0.25         # a detection joins a node's row within this share of a row spacing
DELTA_RANGE = 0.12           # search range of the pitch correction, fraction of a pitch per column
AMBIGUITY = 0.30             # |step - round(step)| above this: the integer part of a chain step is a guess
MAX_HEADING_DEG = 90         # never chain across a larger change of heading


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _heading(res: _S1Result) -> float:
    """Flight heading of a capture (airframe yaw when the metadata has it, else the gimbal yaw)."""
    row = res.cache.meta_row
    for key in ("xmp_yaw", "GimbalYawDegree"):
        if key in row and np.isfinite(float(row[key])):
            return float(row[key])
    return 0.0


def _axes(nodes: list[Any], R: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Unit vector of increasing column in the image, column pitch (px), row spacing (px)."""
    by_rc = {(n.row, n.col): np.array([n.gps_cx, n.gps_cy], dtype=float) for n in nodes}
    col_v = [by_rc[(r, c + 1)] - p for (r, c), p in by_rc.items() if (r, c + 1) in by_rc]
    if not col_v:
        return None
    v = R @ np.median(np.asarray(col_v), axis=0)
    pitch = float(np.hypot(*v))
    row_v = [by_rc[(r + 1, c)] - p for (r, c), p in by_rc.items() if (r + 1, c) in by_rc]
    row_sp = float(np.hypot(*(R @ np.median(np.asarray(row_v), axis=0)))) if row_v else 3.0 * pitch
    return v / pitch, pitch, row_sp


def _detection_offsets(res: _S1Result, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Per detection: offset to the nearest lattice node along the column axis (pitches) and
    that node's column index. None when the capture has too few usable detections."""
    cache = res.cache
    axes = _axes(cache.nodes, R)
    if axes is None:
        return None
    col_ax, pitch, row_sp = axes
    perp = np.array([-col_ax[1], col_ax[0]])
    pos = np.array([R @ np.array([n.gps_cx, n.gps_cy]) + t for n in cache.nodes])
    cols = np.array([n.col for n in cache.nodes], dtype=float)
    inside = ((pos[:, 0] >= 0) & (pos[:, 0] <= cache.width) &
              (pos[:, 1] >= 0) & (pos[:, 1] <= cache.height))
    pos, cols = pos[inside], cols[inside]
    e_out, c_out = [], []
    for a in cache.all_anns:
        d = np.array([a.centroid_col, a.centroid_row], dtype=float) - pos
        row = np.abs(d @ perp) < ROW_GATE_FRAC * row_sp
        if not row.any():
            continue
        e = (d[row] @ col_ax) / pitch
        j = int(np.argmin(np.abs(e)))
        if abs(e[j]) <= 1.5:
            e_out.append(e[j])
            c_out.append(cols[row][j])
    if len(e_out) < MIN_PHASE_DETECTIONS:
        return None
    return np.asarray(e_out), np.asarray(c_out)


def _phase(e: np.ndarray, x: np.ndarray, delta: float, at: float) -> tuple[float, float]:
    """Circular-mean offset (pitches, in [-0.5, 0.5)) referred to column `at`, and its coherence."""
    z = np.exp(2j * np.pi * (e - delta * (x - at))).mean()
    return float(np.angle(z) / (2 * np.pi)), float(abs(z))


def fit_flight_offsets(
    s1_results: list[_S1Result], R: np.ndarray, t: np.ndarray,
) -> tuple[float, dict[str, tuple[float, float]]]:
    """Flight-wide pitch correction and, per capture, (column of reference, unwrapped offset).

    Offsets are in column pitches along the column axis, measured at the capture's own mean
    detection column, then chained across consecutive captures that share columns.
    """
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    res_of: dict[str, _S1Result] = {}
    for res in sorted(s1_results, key=lambda r: r.cache.capture_idx):
        d = _detection_offsets(res, R, t)
        if d is not None:
            data[res.cache.capture_idx] = d
            res_of[res.cache.capture_idx] = res
    if not data:
        return 0.0, {}
    grid = np.arange(-DELTA_RANGE, DELTA_RANGE, 0.002)
    score = [sum(len(e) * _phase(e, x, g, 0.0)[1] for e, x in data.values()) for g in grid]
    delta = float(grid[int(np.argmax(score))])

    ids = [i for i, (e, x) in data.items() if _phase(e, x, delta, float(x.mean()))[1] >= MIN_PHASE_COHERENCE]
    centre = {i: float(data[i][1].mean()) for i in ids}
    phi = {i: _phase(*data[i], delta, centre[i])[0] for i in ids}

    # A chain is cut wherever its integer step would be a guess (see "Ambiguous steps" above).
    segments: list[list[str]] = []
    k: dict[str, int] = {}
    breaks = {"heading": 0, "no shared column": 0, "ambiguous": 0}
    for i in ids:
        if segments:
            a = segments[-1][-1]
            xa, xb = data[a][1], data[i][1]
            lo, hi = max(xa.min(), xb.min()), min(xa.max(), xb.max())
            if abs(_wrap_deg(_heading(res_of[i]) - _heading(res_of[a]))) > MAX_HEADING_DEG:
                breaks["heading"] += 1
            elif lo > hi:
                breaks["no shared column"] += 1
            else:
                mid = (lo + hi) / 2
                # unwrapped phase of each capture at the shared column: linear in the column by construction
                step = (phi[a] + k[a] + delta * (mid - centre[a])) - (phi[i] + delta * (mid - centre[i]))
                if abs(step - round(step)) <= AMBIGUITY:
                    segments[-1].append(i)
                    k[i] = int(round(step))
                    continue
                breaks["ambiguous"] += 1
        segments.append([i])
        k[i] = 0
    logger.info("Label unwrap: %d captures in %d chains (breaks: %s)", len(ids), len(segments), breaks)

    out: dict[str, tuple[float, float]] = {}
    for seg in segments:
        tau = {i: phi[i] + k[i] for i in seg}
        shift = round(float(np.median(list(tau.values()))))   # the bulk of each chain keeps its labels
        for i in seg:
            out[i] = (centre[i], tau[i] - shift)
    return delta, out


def repair_label_slips(
    s1_results: list[_S1Result], R_init: np.ndarray, t_init: np.ndarray,
) -> tuple[list[_S1Result], list[str]]:
    """Replace captures whose labels disagree with the unwrapped lattice.

    Returns the new result list and the ids of the repaired captures.
    """
    delta, offsets = fit_flight_offsets(s1_results, R_init, t_init)
    out: list[_S1Result] = []
    repaired: list[str] = []
    for res in s1_results:
        cap = res.cache.capture_idx
        if cap not in offsets:
            out.append(res)
            continue
        x_ref, tau = offsets[cap]
        col_ax, pitch, _ = _axes(res.cache.nodes, R_init)
        # lattice: stretch along the column axis by (1 + delta) about column x_ref, then slide by tau
        cols = np.array([n.col for n in res.cache.nodes], dtype=float)
        pos = np.array([R_init @ np.array([n.gps_cx, n.gps_cy]) + t_init for n in res.cache.nodes])
        near = np.abs(cols - x_ref) <= 0.5
        a = float((pos[near] @ col_ax).mean()) if near.any() else float((pos @ col_ax).mean())
        stretch = np.eye(2) + delta * np.outer(col_ax, col_ax)
        A = a * col_ax
        R_new = stretch @ R_init
        t_new = stretch @ (t_init - A) + A + tau * pitch * col_ax
        asg, pred = _final_assignment(res.cache.nodes, res.cache.all_anns, R_new, t_new,
                                      res.cache.width, res.cache.height)
        # Per plot, not per detection: a plot moved onto a detection the old result left
        # unused is a relabelling too (SIL 2026-06-09 capture 0005 changed two plots, but
        # only one of their detections had an old label, so a per-detection count saw 1).
        old = {p.plot_id: (round(an.centroid_col), round(an.centroid_row)) for an, p, _ in res.assignments}
        n_diff = sum(old.get(p.plot_id, (round(an.centroid_col), round(an.centroid_row)))
                     != (round(an.centroid_col), round(an.centroid_row)) for an, p, _ in asg)
        if n_diff < MIN_DISAGREE:
            out.append(res)
            continue
        logger.info("Label unwrap: %s offset %+.2f pitch -> %d labels changed", cap, tau, n_diff)
        repaired.append(cap)
        out.append(_S1Result(
            cache=res.cache, R=R_new, t=t_new,
            rot_s1=float(np.degrees(np.arctan2(R_new[1, 0], R_new[0, 0]))),
            trans_px=float(np.hypot(*t_new)), n_icp_iters_s1=0, fallback_a=res.fallback_a,
            assignments=asg, predicted=pred, mean_residual=_compute_mean_residual(asg),
            s0_rot_deg=res.s0_rot_deg))
    return out, repaired
