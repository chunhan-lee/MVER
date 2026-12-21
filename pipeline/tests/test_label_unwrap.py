"""Tests for the column-offset phase unwrapping that repairs partial label slips."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from pipeline.ml_canopy import _label_unwrap as lu
from pipeline.ml_canopy._label_unwrap import fit_flight_offsets

INIT_PITCH = 76.8     # lattice pitch of the global consensus (px)
TRUE_PITCH = 80.0     # real pitch: the consensus is 4 % short
ADVANCE = 4           # columns the camera moves between captures


def _capture(i: int, tau: float, yaw: float = 0.0) -> SimpleNamespace:
    """One capture of a single plot row; the detections sit `tau` pitches off the lattice."""
    first = ADVANCE * i
    cols = range(first + 1, first + 14)
    nodes = [SimpleNamespace(row=1, col=c, gps_cx=500.0, gps_cy=INIT_PITCH * (c - first - 1) + 40.0)
             for c in cols]
    dets = [SimpleNamespace(centroid_col=500.0,
                            centroid_row=TRUE_PITCH * (c - first - 1) + 40.0 + tau * INIT_PITCH)
            for c in cols]
    return SimpleNamespace(cache=SimpleNamespace(capture_idx=f"{i + 2:04d}", nodes=nodes, all_anns=dets,
                                                 width=1000, height=1000,
                                                 meta_row={"GimbalYawDegree": yaw}))


def test_offset_crossing_half_a_pitch_is_unwrapped():
    # offset falls from +0.55 to 0 and climbs back to +0.5: it passes +-0.5 at both ends
    tau = np.concatenate([np.linspace(0.55, 0.0, 8), np.linspace(0.05, 0.5, 6)])
    results = [_capture(i, t) for i, t in enumerate(tau)]
    delta, offsets = fit_flight_offsets(results, np.eye(2), np.zeros(2))
    assert abs(delta - (TRUE_PITCH / INIT_PITCH - 1)) < 0.01
    got = np.array([offsets[f"{i + 2:04d}"][1] for i in range(len(tau))])
    # offsets are referred to each capture's mean detection column, where the pitch error adds a
    # constant; what must hold is that the series follows tau with no whole-pitch jump
    assert np.ptp(got - tau) < 0.1
    assert abs(round(float(np.median(got)))) == 0


def _flight(monkeypatch, phases, yaws):
    """Captures 0001.. whose detections sit `phase` pitches off the lattice, on columns 1-10."""
    cols = np.arange(1.0, 11.0)
    table = {f"{i + 1:04d}": (np.full(10, p), cols) for i, p in enumerate(phases)}
    monkeypatch.setattr(lu, "_detection_offsets", lambda res, R, t: table[res.cache.capture_idx])
    return [SimpleNamespace(cache=SimpleNamespace(capture_idx=k, meta_row={"xmp_yaw": y}))
            for k, y in zip(table, yaws)]


def test_chain_is_cut_at_a_turn_with_a_half_pitch_step(monkeypatch):
    """Two directions, offset steps 0.65 pitch at the turn: the old chaining added a column after it."""
    res = _flight(monkeypatch, [0.30] * 3 + [-0.35] * 3, [0.0] * 3 + [180.0] * 3)
    _, out = fit_flight_offsets(res, np.eye(2), np.zeros(2))
    assert all(abs(v[1]) <= 0.5 for v in out.values())
    assert abs(out["0004"][1] + 0.35) < 0.02


def test_relabel_onto_an_unused_detection_counts(monkeypatch):
    """SIL 2026-06-09 capture 0005: plots C2, C1 sat on detections b, c and the true
    C2 detection a was unused. The unwrapped lattice puts C2 on a and C1 on b; only b
    had an old label, so a per-detection count saw 1 change and kept the wrong result."""
    det = {k: SimpleNamespace(centroid_col=x, centroid_row=0.0) for k, x in (("a", 0.0), ("b", 80.0), ("c", 160.0))}
    plot = {k: SimpleNamespace(plot_id=k, centroid_col=0.0, centroid_row=0.0) for k in ("C1", "C2")}
    res = SimpleNamespace(
        cache=SimpleNamespace(capture_idx="0005", nodes=[SimpleNamespace(col=1, gps_cx=0.0, gps_cy=0.0)],
                              all_anns=list(det.values()), width=1000, height=1000),
        assignments=[(det["b"], plot["C2"], 0.3), (det["c"], plot["C1"], 0.3)],
        fallback_a=False, s0_rot_deg=0.0)
    unwrapped = [(det["a"], plot["C2"], 0.9), (det["b"], plot["C1"], 0.9)]
    monkeypatch.setattr(lu, "fit_flight_offsets", lambda *a: (0.0, {"0005": (1.0, 0.0)}))
    monkeypatch.setattr(lu, "_axes", lambda *a: (np.array([1.0, 0.0]), 80.0, 400.0))
    monkeypatch.setattr(lu, "_final_assignment", lambda *a: (unwrapped, []))

    out, repaired = lu.repair_label_slips([res], np.eye(2), np.zeros(2))

    assert repaired == ["0005"]
    assert out[0].assignments == unwrapped


def test_smooth_drift_is_still_unwrapped(monkeypatch):
    res = _flight(monkeypatch, [0.0, 0.2, 0.4, -0.4, -0.2, 0.0], [0.0] * 6)   # true offset 0 -> 1.0
    _, out = fit_flight_offsets(res, np.eye(2), np.zeros(2))
    assert out["0006"][1] - out["0001"][1] > 0.9
