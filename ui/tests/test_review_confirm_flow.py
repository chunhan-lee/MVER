"""Review page: one capture, one confirm — and switching capture un-confirms."""
from __future__ import annotations

import asyncio
from pathlib import Path

import nicegui.ui as nicegui_ui
from nicegui import ui

import ui.views.metadata_review as mr
from ui.state import DateReviewItem, MetadataSummary
from ui.tests._panel_fakes import panel_info

_K1, _K2 = "DJI_20260608120000_0001", "DJI_20260608120400_0002"


class _Ctx:
    """Only the attributes render_review actually reads."""

    def __init__(self, *keys: str) -> None:
        self.cfg = {}
        self.date_item = DateReviewItem("2026-06-08", Path("raw"))
        self.preview_cache = {"2026-06-08": {
            "metadata": MetadataSummary(camera="M3M", location="x", altitude_m=25.0,
                                        bands=["Green"], n_captures=1, flight_path=[]),
            "metadata_df": None, "albedo_csv": None, "panel_linked": False,
            "panel_info": panel_info(*keys), "flight_times": [],
            "panel_data": {"images": {}, "urls": {},
                           "polys": {"Green": "box"}, "detected": {}},
        }}
        self.shapefile = None
        self.next_hint = None


def _buttons(root, text: str) -> list:
    return [e for e in root.descendants()
            if isinstance(e, ui.button) and text in (e.text or "")]


async def _click(btn) -> None:
    """Fire a button's click listener and let its background task finish.

    NiceGUI schedules async handlers on `core.loop`, which is normally set when
    the server starts; point it at this test's loop or the click is deferred to
    a startup that never happens.
    """
    from nicegui import core
    from nicegui.events import ClickEventArguments, handle_event

    core.loop = asyncio.get_running_loop()
    for listener in btn._event_listeners.values():
        if listener.type == "click":
            handle_event(listener.handler, ClickEventArguments(sender=btn, client=None))
    await asyncio.sleep(0.3)


def _patch(monkeypatch) -> None:
    monkeypatch.setattr(mr, "render_review_map", lambda *a, **k: None)
    monkeypatch.setattr(mr, "render_panel_editor", lambda ctx: ui.label("editor"))
    monkeypatch.setattr(mr, "render_dls_chart", lambda *a, **k: None)
    monkeypatch.setattr(mr, "candidate_caption", lambda info: "caption")
    monkeypatch.setattr(mr, "_albedo_line", lambda cfg, csv: "albedo")

    async def _no_js(*a, **k):  # no browser attached in a unit test
        return True
    monkeypatch.setattr(nicegui_ui, "run_javascript", _no_js)


def test_confirm_records_the_capture_its_boxes_belong_to(monkeypatch) -> None:
    _patch(monkeypatch)
    ctx, nexts = _Ctx(_K1), []
    root = ui.column()
    with root:
        mr.render_review(ctx, on_next=lambda: nexts.append(1), next_label="Confirm date")

    async def run() -> None:
        await _click(_buttons(root, "Confirm date")[0])
        assert ctx.date_item.status == "confirmed"
        assert ctx.date_item.panel_capture_key == _K1
        assert ctx.date_item.panel_positions == {"Green": "box"}
        assert nexts == [1]

    asyncio.run(run())


def test_switching_capture_clears_the_confirmation(monkeypatch) -> None:
    """Boxes are drawn on one photo. Switching must re-detect and re-confirm,
    never carry the old box onto a different image."""
    _patch(monkeypatch)
    monkeypatch.setattr(
        mr.pipeline_runner, "load_panel_capture",
        lambda cap: {"images": {}, "urls": {},
                     "polys": {"Green": "fresh"}, "detected": {}},
    )
    ctx = _Ctx(_K1, _K2)
    root = ui.column()
    with root:
        mr.render_review(ctx, on_next=lambda: None, next_label="Confirm date")

    async def run() -> None:
        await _click(_buttons(root, "Confirm date")[0])
        assert ctx.date_item.panel_confirmed is True

        await ctx.select_panel_capture(_K2)
        assert ctx.panel_capture_key == _K2
        assert ctx.panel_confirmed is False
        assert ctx.date_item.panel_confirmed is False
        assert ctx.panel_polys == {"Green": "fresh"}

    asyncio.run(run())
