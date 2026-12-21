"""Panel candidate discovery, labelling and default selection."""
import math
from datetime import datetime
from pathlib import Path

import pytest

from pipeline.calibration import panel_selection as ps

_BANDS = ("G", "R", "RE", "NIR")


def _make(root: Path, panel: dict[str, list[str]], flight: list[str]) -> Path:
    """Build a raw_dir: {capture_key: [band suffixes]} panel files + flight TIFs."""
    raw = root / "2026-04-16"
    (raw / "refl_panel").mkdir(parents=True)
    for key, bands in panel.items():
        for b in bands:
            (raw / "refl_panel" / f"{key}_MS_{b}.TIF").write_bytes(b"")
    for key in flight:
        for b in _BANDS:
            (raw / f"{key}_MS_{b}.TIF").write_bytes(b"")
    return raw


_FLIGHT = ["DJI_20260416145831_0001", "DJI_20260416145950_0024"]


def test_sequence_number_collision_is_two_captures(tmp_path):
    """2026-04-16 really has an 0003 in each ground mission — grouping on the
    sequence number alone would fuse them into one bogus 8-file capture."""
    raw = _make(tmp_path, {
        "DJI_20260416143418_0003": list(_BANDS),
        "DJI_20260416150338_0003": list(_BANDS),
    }, _FLIGHT)
    cands, rejected = ps.discover_candidates(raw)
    assert rejected == []
    assert [c.key for c in cands] == [
        "DJI_20260416143418_0003", "DJI_20260416150338_0003"]
    assert [c.label for c in cands] == ["before_1", "after_1"]


def test_capture_missing_a_band_is_dropped_with_a_reason(tmp_path):
    raw = _make(tmp_path, {
        "DJI_20260416143418_0003": ["G", "R", "RE"],
        "DJI_20260416150338_0004": list(_BANDS),
    }, _FLIGHT)
    cands, rejected = ps.discover_candidates(raw)
    assert [c.key for c in cands] == ["DJI_20260416150338_0004"]
    assert len(rejected) == 1 and "NIR" in rejected[0]


def test_buckets_and_numbering_follow_time_not_folders(tmp_path):
    raw = _make(tmp_path, {
        "DJI_20260416150338_0001": list(_BANDS),   # after, later
        "DJI_20260416143407_0002": list(_BANDS),   # before, earliest
        "DJI_20260416145900_0003": list(_BANDS),   # inside the flight window
        "DJI_20260416143411_0004": list(_BANDS),   # before, second
    }, _FLIGHT)
    cands, _ = ps.discover_candidates(raw)
    assert [(c.label, c.key[4:18]) for c in cands] == [
        ("before_1", "20260416143407"),
        ("before_2", "20260416143411"),
        ("between_1", "20260416145900"),
        ("after_1", "20260416150338"),
    ]


def test_subdirectories_are_scanned_and_their_names_ignored(tmp_path):
    """The legacy before/after layout still loads — and 2026-05-26's panel,
    filed under after/ but timestamped before the flight, is relabelled."""
    raw = tmp_path / "2026-04-16"
    (raw / "refl_panel" / "after").mkdir(parents=True)
    for b in _BANDS:
        (raw / "refl_panel" / "after" / f"DJI_20260416143407_0001_MS_{b}.TIF").write_bytes(b"")
        for key in _FLIGHT:
            (raw / f"{key}_MS_{b}.TIF").write_bytes(b"")
    cands, _ = ps.discover_candidates(raw)
    assert [c.label for c in cands] == ["before_1"]


def _scored(*specs):
    """specs: (label, score) -> candidates with that score at 1-minute spacing."""
    out = []
    for i, (label, score) in enumerate(specs):
        out.append(ps.PanelCapture(
            key=f"K{i}", label=label, timestamp=datetime(2026, 4, 16, 15, i),
            band_paths={b: Path(f"{b}.TIF") for b in _BANDS},
            irradiance={}, ratio={}, score=score,
        ))
    return out


def test_worst_band_drives_the_score(tmp_path):
    """Three good bands must not average away one ruined one - with no
    averaging downstream, the worst band is the whole band's reflectance."""
    raw = _make(tmp_path, {"DJI_20260416150338_0001": list(_BANDS)}, _FLIGHT)
    cands, _ = ps.discover_candidates(raw)
    for band, val in (("Green", 7000.0), ("Red", 6000.0),
                      ("RedEdge", 5300.0), ("NIR", 1000.0)):
        cands[0].band_paths[band].write_bytes(
            f'<x drone-dji:Irradiance="{val}"/>'.encode())
    flight = {"Green": 7370.0, "Red": 6107.0, "RedEdge": 5340.0, "NIR": 5378.0}
    out = ps.score_candidates(cands, flight)[0]
    assert out.score == pytest.approx(abs(math.log(5378.0 / 1000.0)), rel=1e-9)
    assert not out.usable  # NIR is 5.4x off, past the 3x gate


def test_default_prefers_lowest_score(tmp_path):
    cands = _scored(("before_1", 0.90), ("after_1", 0.12), ("after_2", 0.35))
    assert ps.pick_default(cands).label == "after_1"


def test_ties_break_toward_the_flight(tmp_path):
    """2026-04-16's five after captures span 0.104-0.127 - noise. The one
    nearest the flight wins, which is the earliest of them."""
    cands = _scored(("after_1", 0.127), ("after_2", 0.104), ("after_3", 0.114))
    flight = [datetime(2026, 4, 16, 14, 58, 31), datetime(2026, 4, 16, 14, 59, 50)]
    assert ps.pick_default(cands, flight).label == "after_1"


def test_between_is_never_the_default(tmp_path):
    cands = _scored(("between_1", 0.01), ("after_1", 0.50))
    assert ps.pick_default(cands).label == "after_1"


def test_no_panel_folder_is_not_an_error(tmp_path):
    raw = tmp_path / "empty"
    raw.mkdir()
    assert ps.discover_candidates(raw) == ([], [])
    assert ps.pick_default([]) is None
