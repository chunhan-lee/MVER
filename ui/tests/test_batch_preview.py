"""US2 — parallel preview preload isolates a failing date."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import ui.views.metadata_review as mr
from ui.state import DateReviewItem


def test_preload_captures_per_date_errors(monkeypatch) -> None:
    items = [DateReviewItem("2025-06-18", Path("a")),
             DateReviewItem("2025-07-01", Path("b"))]

    def fake(cfg, di, cb=None):
        if di.date == "2025-07-01":
            raise RuntimeError("boom")
        return {"metadata": "ok"}

    monkeypatch.setattr(mr, "build_preview_cache", fake)
    counter = {"done": 0}
    out = mr._preload_previews({}, items, counter)

    assert counter["done"] == 2                       # both counted despite one failing
    assert out["2025-06-18"] == {"metadata": "ok"}
    assert out["2025-07-01"]["error"] == "boom"       # failure captured, not raised


def _cache(**over):
    from ui.tests._panel_fakes import panel_info
    base = {
        "metadata": "metadata", "metadata_df": "metadata_df",
        "panel_info": panel_info("DJI_20260608120000_0001"),
        "panel_data": {"images": {"Green": "img"}, "urls": {"Green": "u"},
                       "polys": {"Green": "p"}, "detected": {"Green": "d"}},
        "panel_linked": True, "flight_times": [],
    }
    base.update(over)
    return base


def test_apply_cache_preserves_confirmed_link_mode() -> None:
    item = DateReviewItem(
        "2025-06-18", Path("20250618"), panel_linked=False, status="confirmed",
    )
    ctx = SimpleNamespace()

    mr._apply_cache(ctx, item, _cache())

    assert ctx.panel_linked is False


def test_apply_cache_mirrors_the_selected_capture() -> None:
    item = DateReviewItem("2025-06-18", Path("20250618"))
    ctx = SimpleNamespace()

    mr._apply_cache(ctx, item, _cache())

    assert ctx.panel_capture_key == "DJI_20260608120000_0001"
    assert ctx.panel_images == {"Green": "img"}
    assert ctx.panel_urls == {"Green": "u"}
    assert ctx.panel_polys == {"Green": "p"}


def test_apply_cache_drops_edits_made_on_a_different_capture() -> None:
    """Edited boxes are keyed to a photo; a switch must fall back to this
    capture's own detection instead of moving the old box onto it."""
    item = DateReviewItem(
        "2025-06-18", Path("20250618"),
        panel_capture_key="AN_OLDER_CAPTURE",
        panel_positions={"Green": "stale"}, panel_confirmed=True,
    )
    ctx = SimpleNamespace()

    mr._apply_cache(ctx, item, _cache())

    assert ctx.panel_polys == {"Green": "p"}
    assert ctx.panel_confirmed is False
