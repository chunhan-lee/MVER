"""Metadata + panel review step: show summary, pick panel capture, confirm."""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from nicegui import run, ui

from ui.services.metadata_summary import build_metadata_summary, panel_status
from ui.services.panel_override import load_override
from ui.services import pipeline_runner
from ui.services.config import results_root
from ui.state import PanelPolygon
from ui.views.dls_chart import candidate_caption, render_dls_chart
from ui.views.panel_overlay import render_panel_editor
from ui.views.plot_map import render_review_map

logger = logging.getLogger(__name__)


def build_preview_cache(cfg, di, cb=None) -> dict:
    """Run Step-1 preview for one date, packaged for ctx.preview_cache.

    Pure file I/O — safe to call from a worker thread (used by the batch
    parallel preload). Mutates `di` (panel_available, has_saved_override).

    Only the selected panel capture is decoded and detected; every candidate
    is scored from its XMP header alone (see pipeline_runner.load_preview).
    """
    from pipeline.calibration.panel_selection import _capture_times

    metadata_df, panel_info, panel_data, albedo_csv = pipeline_runner.load_preview(
        cfg, di, cb)
    metadata = build_metadata_summary(metadata_df, cfg)

    # Re-apply a saved override, but only to the capture it was drawn on —
    # boxes from one photo are meaningless on another.
    saved = load_override(di.date, results_root(cfg), output_dir=di.output_dir)
    linked = False
    if saved is not None and panel_info.selected is not None             and saved.capture_key == panel_info.selected.key and panel_data:
        di.has_saved_override = True
        linked = saved.linked
        panel_data["polys"] = {
            b: PanelPolygon(b, tuple(map(tuple, v)))
            for b, v in saved.polygons.items()
        }
    return {"metadata": metadata, "metadata_df": metadata_df,
            "albedo_csv": albedo_csv, "panel_info": panel_info,
            "panel_data": panel_data, "panel_linked": linked,
            "flight_times": _capture_times(di.raw_dir)}


def _albedo_line(cfg, csv_path) -> str:
    """One line naming the albedo CSV in force and its four band values - the
    numbers Step 2 will calibrate with, shown before the user commits to the box."""
    if not csv_path:
        return "Panel albedo: no CSV resolved for this date."
    try:
        vals = pipeline_runner.band_albedo(csv_path, cfg)
    except Exception as exc:  # noqa: BLE001 - an unusable CSV must not kill review
        return f"Panel albedo: {csv_path} (unusable: {exc})"
    bands = "  ".join(f"{b} {a:.4f}" for b, a in vals.items())
    return f"Panel albedo: {csv_path}  ->  {bands}"


def _default_key(panel_info, flight_times) -> str:
    """Key of the capture the scoring would pick on its own (marked ★).

    Must pass flight_times, or the tiebreak differs from the one
    _resolve_panel_for_date ran and the star lands on the wrong button.
    """
    from pipeline.calibration.panel_selection import pick_default

    best = pick_default(list(getattr(panel_info, "candidates", ()) or ()),
                        flight_times)
    return best.key if best else ""


def _reselect(panel_info, key: str):
    """Same PanelInfo with a different capture selected."""
    from dataclasses import replace

    return replace(panel_info,
                   selected=next(c for c in panel_info.candidates if c.key == key))


def _apply_cache(ctx, di, cache: dict) -> None:
    ctx.metadata = cache["metadata"]
    ctx.albedo_csv = cache.get("albedo_csv")
    ctx.metadata_df = cache["metadata_df"]
    ctx.panel_info = cache["panel_info"]
    ctx.flight_times = cache.get("flight_times", [])
    ctx.panel_linked = di.panel_linked if di.status == "confirmed" else cache["panel_linked"]
    data = cache["panel_data"]
    ctx.panel_images = data.get("images", {})
    ctx.panel_urls = data.get("urls", {})
    ctx.panel_detected = data.get("detected", {})
    sel = ctx.panel_info.selected
    ctx.panel_capture_key = sel.key if sel else ""
    # Prefer this date's latest edited boxes, but only for the same capture.
    ctx.panel_polys = (di.panel_positions
                       if di.panel_positions and di.panel_capture_key == ctx.panel_capture_key
                       else data.get("polys", {}))
    ctx.panel_confirmed = di.panel_confirmed and di.panel_capture_key == ctx.panel_capture_key


def render_review(ctx, on_next, on_back=None, next_label="Next") -> None:
    """Render metadata + DLS chart + panel editor, wire the confirm button.

    Cache hit (preloaded or re-visited) renders synchronously — no spinner
    flash. Only a cold date shows the EXIF-parse progress bar.
    """
    di = ctx.date_item

    def _confirm() -> None:
        di.status = "confirmed"
        di.panel_capture_key = ctx.panel_capture_key
        di.panel_positions = ctx.panel_polys
        di.panel_confirmed = True
        di.panel_linked = ctx.panel_linked
        on_next()

    async def _select_capture(key: str) -> None:
        """Switch to another panel capture: re-detect and re-confirm.

        The panel sits in a different place in every photo, so a box confirmed
        on one capture cannot carry over — dropping the confirmation is the
        point, not an inconvenience.
        """
        if key == ctx.panel_capture_key:
            return
        if ctx.panel_confirmed and not await ui.run_javascript(
            'confirm("Switching panel capture clears the box you adjusted. Continue?")',
            timeout=30.0,
        ):
            return
        cap = next(c for c in ctx.panel_info.candidates if c.key == key)
        body.clear()
        with body:
            ui.spinner(size="lg").props("color=primary")
            ui.label(f"Loading panel capture {cap.label} …").classes("text-muted")
        data = await run.io_bound(pipeline_runner.load_panel_capture, cap)

        cache = ctx.preview_cache[di.date]
        cache["panel_info"] = ctx.panel_info = _reselect(ctx.panel_info, key)
        cache["panel_data"] = data
        di.panel_capture_key, di.panel_confirmed, di.panel_positions = key, False, {}
        _apply_cache(ctx, di, cache)
        body.clear()
        with body:
            _render_body()

    def _render_capture_buttons() -> None:
        """One button per panel capture; the selected one is filled.

        Eight captures taken seconds apart overlap into an unclickable blob on
        the chart, so switching lives here where each option is labelled.
        """
        cands = getattr(ctx.panel_info, "candidates", ()) or ()
        if len(cands) < 2:
            return
        default_key = _default_key(ctx.panel_info, ctx.flight_times)
        with ui.row().classes("gap-1 flex-wrap items-center"):
            ui.label("Panel capture:").classes("text-sm text-muted self-center")
            for c in cands:
                star = " ★" if c.key == default_key else ""
                btn = ui.button(
                    f"{c.label}  {c.timestamp:%H:%M:%S}{star}",
                    on_click=lambda e, k=c.key: asyncio.ensure_future(
                        _select_capture(k)),
                ).props("dense no-caps size=sm").tooltip(c.describe())
                if c.key == ctx.panel_capture_key:
                    btn.props(add="unelevated color=primary", remove="outline")
                else:
                    btn.props(add="outline color=primary", remove="unelevated")
                    if not c.usable:
                        btn.props(add="color=negative")

    def _render_body() -> None:
        m = ctx.metadata
        with ui.column().classes("w-full gap-3"):
            with ui.column().classes("app-panel w-full p-3 gap-2"):
                ui.label("Flight metadata").classes("text-base font-bold")
                with ui.row().classes("w-full flex-wrap gap-x-8 gap-y-1"):
                    for k, v in {
                        "Camera": m.camera, "Location": m.location,
                        "Altitude (m)": f"{m.altitude_m:.1f}",
                        "Bands": ", ".join(m.bands), "Captures": m.n_captures,
                        "Panel available": panel_status(m, di),
                    }.items():
                        ui.label(f"{k}: {v}").classes("text-sm")
                # Map and DLS chart side by side; stacked on a narrow window.
                with ui.row().classes("w-full gap-3 flex-wrap items-stretch"):
                    with ui.column().classes("flex-1 min-w-[420px] gap-1"):
                        render_review_map(m.flight_path, ctx.shapefile)
                    with ui.column().classes("flex-1 min-w-[420px] gap-1"):
                        render_dls_chart(ctx.metadata_df, ctx.panel_info)
                        if m.camera_id == "dji_m3m":   # other cameras pick their panel in Step 2
                            _render_capture_buttons()
                            ui.label(candidate_caption(ctx.panel_info))                                 .classes("text-sm text-muted")
            if ctx.panel_info.rejected:
                ui.label("Panel files skipped: "
                         + "; ".join(ctx.panel_info.rejected))                     .classes("text-sm text-orange-700")
            if ctx.panel_info.has_panel:
                ui.label("Calibration panel — drag the four corners to fit the panel")                     .classes("font-bold")
                ui.label(_albedo_line(ctx.cfg, ctx.albedo_csv)).classes("text-sm text-muted")
                render_panel_editor(ctx)
            elif m.camera_id != "dji_m3m":
                ui.label("Calibration panel: " + panel_status(m, di) + ". No box to adjust.") \
                    .classes("text-sm text-muted")
            with ui.row().classes("gap-2 mt-2"):
                if on_back is not None:
                    ui.button("Back", on_click=lambda: on_back()).props("outline color=primary")
                ui.button(next_label, on_click=_confirm).props("color=primary")
                # Filled in by the batch view once the last date is confirmed.
                ctx.next_hint = ui.label().classes("text-sm text-primary self-center")

    body = ui.column().classes("w-full")
    ctx.select_panel_capture = _select_capture  # reachable without a chart click

    cached = ctx.preview_cache.get(di.date)
    if cached is not None:
        _apply_cache(ctx, di, cached)
        with body:
            _render_body()
        return

    # Cold load: Step 1 (EXIF parse of ~350 TIFs) is heavy — off the UI loop.
    prog = {"done": 0, "total": 0}
    with body, ui.column().classes("items-center gap-3 p-6") as loading:
        ui.spinner(size="lg").props("color=primary")
        lbl = ui.label(f"Loading metadata for {di.date} …").classes("text-muted")
        bar = ui.linear_progress(value=0, show_value=False) \
            .props("color=primary").classes("w-64")

    def _tick() -> None:
        if prog["total"]:
            bar.value = prog["done"] / prog["total"]
            lbl.text = f"Parsing EXIF {prog['done']}/{prog['total']} …"

    ticker = ui.timer(0.15, _tick)

    def _cb(done: int, total: int) -> None:  # worker thread
        prog["done"], prog["total"] = done, total

    async def _load() -> None:
        cache = await run.io_bound(build_preview_cache, ctx.cfg, di, _cb)
        ticker.cancel()
        ctx.preview_cache[di.date] = cache
        _apply_cache(ctx, di, cache)
        loading.delete()
        with body:
            _render_body()

    ui.timer(0.1, _load, once=True)


def _preload_previews(cfg, items, counter: dict) -> dict:
    """Parallel Step-1 preview for all dates (worker thread). Per-date failure is
    captured as {"error": msg} rather than sinking the whole batch.

    ponytail: 4-way pool over file-I/O-bound loads; drop to 1 worker if
    run_step_1/cv2 turn out not to be thread-safe on some host.
    """
    def one(it):
        try:
            return it.date, build_preview_cache(cfg, it)
        except Exception as exc:  # noqa: BLE001 — one bad date shouldn't kill the batch
            logger.warning("preview failed for %s: %s", it.date, exc)
            return it.date, {"error": str(exc)}

    out: dict = {}
    with ThreadPoolExecutor(max_workers=min(4, len(items))) as ex:
        for fut in as_completed([ex.submit(one, it) for it in items]):
            date, cache = fut.result()
            out[date] = cache
            counter["done"] += 1
    return out


def render_batch_review(ctx, on_next, on_back=None) -> None:
    """US2: review every date via a left date-rail (each with a skip toggle).

    All dates' metadata are preloaded in parallel up front (users process the
    whole batch anyway), so selecting any date is instant. Clicking a date opens
    its metadata + panel editor on the right. "Run all dates" unlocks once every
    non-skipped date is confirmed.
    """
    items = ctx.items
    active = {"date": items[0].date}

    root = ui.column().classes("w-full gap-3")
    with root:
        ui.label("Review all dates — confirm each, then run").classes("text-lg font-bold")
        with ui.row().classes("items-center gap-3") as prog_box:
            ui.spinner(size="lg").props("color=primary")
            plabel = ui.label(f"Loading {len(items)} dates in parallel …").classes("text-muted")

    counter = {"done": 0}
    tick = ui.timer(0.2, lambda: plabel.set_text(
        f"Loaded {counter['done']}/{len(items)} dates …"))

    async def _preload_then_build() -> None:
        caches = await run.io_bound(_preload_previews, ctx.cfg, items, counter)
        ctx.preview_cache.update(caches)
        tick.cancel()
        prog_box.delete()
        _build_ui()

    def _build_ui() -> None:
        with root:
            with ui.row().classes("w-full gap-4 no-wrap"):
                rail = ui.column().classes("gap-2 min-w-[140px]")
                content = ui.column().classes("grow")
            with ui.row().classes("gap-2 mt-2 items-center"):
                if on_back is not None:
                    ui.button("Back", on_click=lambda: on_back()).props("outline color=primary")
                run_btn = ui.button("Run all dates", on_click=lambda: on_next()) \
                    .props("color=primary")
                status_lbl = ui.label().classes("text-sm text-muted")

        def _item(d):
            return next(it for it in items if it.date == d)

        def _err(it):
            return ctx.preview_cache.get(it.date, {}).get("error")

        def _refresh_rail() -> None:
            rail.clear()
            with rail:
                for it in items:
                    sel = it.date == active["date"]
                    err = _err(it)
                    mark = "✓ " if it.status == "confirmed" else ""
                    colour = "negative" if err else \
                        ("positive" if it.status == "confirmed" else "grey-6")
                    with ui.column().classes("gap-0 items-stretch"):
                        ui.button(f"{mark}{it.date}", on_click=lambda e, d=it.date: _activate(d)) \
                            .props(f'{"unelevated" if sel else "outline"} color={colour} no-caps')
                        ui.checkbox("skip", value=it.skip,
                                    on_change=lambda e, i=it: _set_skip(i, e.value)) \
                            .props("dense").classes("text-xs")
            active_items = [it for it in items if not it.skip]
            n_ok = sum(1 for it in active_items if it.status == "confirmed")
            status_lbl.text = f"{n_ok}/{len(active_items)} dates confirmed"
            run_btn.set_enabled(bool(active_items) and n_ok == len(active_items))

        def _set_skip(it, val: bool) -> None:
            it.skip = val
            _refresh_rail()

        def _activate(d: str) -> None:
            active["date"] = d
            it = _item(d)
            ctx.date_item = it
            content.clear()
            with content:
                err = _err(it)
                if err:
                    ui.label(f"Failed to load {d}: {err}").classes("text-red-600")
                    ui.label("Tick “skip” to exclude this date from the run.") \
                        .classes("text-sm text-muted")
                else:
                    render_review(ctx, on_next=_confirm_active, on_back=None,
                                  next_label="Confirm date")
            _refresh_rail()

        def _confirm_active() -> None:
            # render_review already set status="confirmed" + panel_positions.
            _refresh_rail()
            nxt = next((it for it in items
                        if not it.skip and it.status != "confirmed" and not _err(it)), None)
            if nxt is not None:
                _activate(nxt.date)
            elif ctx.next_hint is not None:
                # Nothing left to open, so the rail stops moving — say why, next
                # to the button the user just pressed.
                ctx.next_hint.text = "All dates confirmed — “Run all dates” below."

        # Auto-skip un-loadable dates so they don't block the run.
        for it in items:
            if _err(it):
                it.skip = True
        _activate(items[0].date)

    ui.timer(0.05, _preload_then_build, once=True)
