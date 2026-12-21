"""T009 [US1] — panel-override persistence round-trip + rasterization.

TDD red until ui/services/panel_override.py lands (T012).
"""
from __future__ import annotations

import json
from pathlib import Path


from ui.services.panel_override import (
    clear_override,
    load_override,
    polygons_to_mask,
    save_override,
)
from ui.state import DateReviewItem, PanelOverride, PanelPolygon
from ui.views.run_monitor import _save_batch_panel_overrides


_CAPTURE = "DJI_20250618120000_0003"


def _override() -> PanelOverride:
    square = [[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]]
    return PanelOverride(
        date="2025-06-18",
        capture_key=_CAPTURE,
        linked=True,
        polygons={"Green": square, "Red": square, "RedEdge": square, "NIR": square},
    )


def test_save_load_round_trip(results_root: Path) -> None:
    ov = _override()
    path = save_override(ov, results_root)
    assert path.exists()
    loaded = load_override("2025-06-18", results_root)
    assert loaded == ov


def test_save_load_uses_exact_output_dir(results_root: Path, tmp_path: Path) -> None:
    ov = _override()
    output_dir = tmp_path / "custom_run"
    path = save_override(ov, results_root, output_dir=output_dir)
    assert path == output_dir / "panel_override.json"
    assert load_override("2025-06-18", results_root, output_dir=output_dir) == ov
    assert load_override("2025-06-18", results_root) is None


def test_batch_save_uses_item_output_and_link_mode(
    results_root: Path, tmp_path: Path,
) -> None:
    output_dir = tmp_path / "custom_batch" / "2025-06-18"
    item = DateReviewItem(
        date="2025-06-18",
        raw_dir=tmp_path / "20250618",
        output_dir=output_dir,
        panel_capture_key=_CAPTURE,
        panel_positions={
            "Green": PanelPolygon(
                band="Green",
                vertices=((10.0, 10.0), (30.0, 10.0),
                          (30.0, 30.0), (10.0, 30.0)),
            ),
        },
        panel_linked=False,
    )

    _save_batch_panel_overrides([item], results_root)

    assert load_override(item.date, results_root, output_dir=output_dir) == PanelOverride(
        date=item.date,
        capture_key=_CAPTURE,
        linked=False,
        polygons={"Green": [[10.0, 10.0], [30.0, 10.0],
                            [30.0, 30.0], [10.0, 30.0]]},
    )
    assert load_override(item.date, results_root) is None


def test_clear_override(results_root: Path) -> None:
    save_override(_override(), results_root)
    clear_override("2025-06-18", results_root)
    assert load_override("2025-06-18", results_root) is None


def test_load_missing_returns_none(results_root: Path) -> None:
    assert load_override("1999-01-01", results_root) is None


def test_polygons_to_mask(results_root: Path) -> None:
    poly = PanelPolygon(
        band="Green",
        vertices=((10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)),
    )
    mask = polygons_to_mask(poly, shape=(48, 48))
    assert mask.dtype == bool
    assert mask.shape == (48, 48)
    assert mask[20, 20]        # inside the square (row, col)
    assert not mask[0, 0]      # outside
    assert not mask[45, 45]    # outside


def test_pre_capture_selection_file_is_discarded(results_root: Path) -> None:
    """An override with no capture_key cannot say which photo its boxes were
    drawn on. A date can hold eight panel captures, so guessing would
    calibrate against a box from a different image - drop it and re-detect."""
    square = [[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]]
    path = results_root / "2025-05-06" / "panel_override.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "date": "2025-05-06", "linked": True,
        "polygons_before": {"Green": square}, "polygons_after": {},
    }), encoding="utf-8")

    assert load_override("2025-05-06", results_root) is None
