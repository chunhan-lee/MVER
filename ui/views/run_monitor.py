"""Run monitor: preview metadata + target, then launch the pipeline and stream progress."""
from __future__ import annotations

import time
import webbrowser
from pathlib import Path

from nicegui import run, ui

from ui.services import pipeline_runner
from ui.services.metadata_summary import panel_status
from ui.services.config import results_root
from ui.services.panel_override import save_override
from ui.state import DateReviewItem, PanelOverride, RunConfiguration
from ui.views.panel_overlay import panel_crop_data_url

# Ordered pipeline log markers → coarse-but-real progress fraction + step name.
_MARKERS = [
    ("[Step 1]", "Metadata"), ("[Step 2]", "Calibration"), ("[Step 3]", "Geolocation"),
    ("[Step 4]", "Plot selection"), ("[Step 5+6]", "Extraction + VI"),
    ("[Step 7]", "Quality control"), ("[Step 8]", "Output assembly"),
    ("[Visualize]", "Figures"), ("[Report]", "Report"),
]


def _polys_to_json(positions: dict) -> dict:
    return {band: [list(vertex) for vertex in polygon.vertices]
            for band, polygon in positions.items()}


def _save_batch_panel_overrides(
    items: list[DateReviewItem], results_dir: Path,
) -> None:
    """Persist each confirmed batch date's panel correction before execution."""
    for item in items:
        if item.skip or not item.panel_positions or not item.panel_capture_key:
            continue
        save_override(
            PanelOverride(
                date=item.date,
                capture_key=item.panel_capture_key,
                linked=item.panel_linked,
                polygons=_polys_to_json(item.panel_positions),
            ),
            results_dir,
            output_dir=item.output_dir,
        )


def _to_run_config(ctx) -> RunConfiguration:
    return RunConfiguration(
        raw_source=ctx.date_item.raw_dir,
        source_mode="single",
        shapefile=ctx.shapefile,
        generate_report=ctx.generate_report,
        diagnostic_vi=ctx.diagnostic_vi,
        export_plot_crops=ctx.export_plot_crops,
        crop_selections=ctx.crop_selections,
    )


def render_run_monitor(ctx, on_back=None) -> None:
    """Preview (metadata + target), an open-report toggle, then Run + live terminal."""
    di = ctx.date_item
    ui.label(f"Run — {di.date}").classes("text-lg font-bold")

    m = ctx.metadata
    if m is not None:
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

    if ctx.panel_polys:
        ui.label("Reflectance target (confirmed selection)").classes("font-bold mt-2")
        with ui.column().classes("gap-2"):
            ui.label(ctx.panel_capture_key).classes("text-sm font-bold")
            with ui.row().classes("gap-3 flex-wrap"):
                for b, poly in ctx.panel_polys.items():
                    if b in ctx.panel_images:
                        with ui.column().classes("gap-0 items-center"):
                            ui.label(b).classes("text-xs font-bold")
                            ui.image(panel_crop_data_url(ctx.panel_images[b], poly))                                 .style("width:150px").classes("border")

    open_report = ui.checkbox("Open report when finished", value=True).classes("mt-2")
    with ui.row().classes("gap-2 mt-2"):
        back_btn = None
        if on_back is not None:
            back_btn = ui.button("Back", on_click=lambda: on_back()).props("outline color=primary")
        run_btn = ui.button("Run pipeline", on_click=lambda: _run()).props("color=primary")
    terminal = ui.column().classes("w-full")

    async def _run() -> None:
        run_btn.disable()
        if back_btn is not None:
            back_btn.disable()  # no navigating away mid-run
        terminal.clear()
        buffer: list[str] = []
        prog = {"frac": 0.0, "step": ""}
        with terminal:
            step_lbl = ui.label("Running …").classes("text-sm text-muted")
            bar = ui.linear_progress(value=0, show_value=False).props("color=primary").classes("w-full")
            log = ui.log(max_lines=200).classes("w-full h-64") \
                .style("user-select:text; -webkit-user-select:text; cursor:text")
            result_lbl = ui.label().classes("font-bold mt-2")

        def sink(msg: str) -> None:  # worker-thread logging handler
            for i, (mark, name) in enumerate(_MARKERS):
                if mark in msg:
                    prog["frac"] = (i + 1) / (len(_MARKERS) + 1)
                    prog["step"] = name
                    break
            if "Pipeline completed" in msg:
                prog["frac"], prog["step"] = 1.0, "Done"
            buffer.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

        def _tick() -> None:
            while buffer:
                log.push(buffer.pop(0))
            bar.value = prog["frac"]
            step_lbl.text = prog["step"] or "Running …"

        ticker = ui.timer(0.3, _tick)

        # Persist the (possibly edited) panel correction for this date.
        if ctx.panel_polys and ctx.panel_capture_key:
            save_override(
                PanelOverride(
                    date=di.date, capture_key=ctx.panel_capture_key,
                    linked=ctx.panel_linked,
                    polygons=_polys_to_json(ctx.panel_polys),
                ),
                results_root(ctx.cfg),
                output_dir=di.output_dir,
            )
        result = await run.io_bound(
            pipeline_runner.run_date, ctx.cfg, di, _to_run_config(ctx), sink,
            ctx.metadata_df,
        )
        ticker.cancel()
        _tick()

        if di.status == "succeeded":
            out_folder = di.output_dir or (results_root(ctx.cfg) / di.date)
            result_lbl.text = f"✓ Output folder: {out_folder}"
            report = (result or {}).get("report_path")
            if open_report.value and report:
                try:
                    webbrowser.open(Path(report).resolve().as_uri())
                except Exception:
                    pass
        else:
            result_lbl.text = f"✗ Failed: {di.failure_reason}"
            result_lbl.classes("text-red-600")
            run_btn.enable()
            if back_btn is not None:
                back_btn.enable()


def render_batch_run_monitor(ctx, on_back=None) -> None:
    """US2: run every confirmed date, stream per-date logs, list combined CSVs."""
    items = ctx.items
    ui.label(f"Batch run — {len(items)} dates").classes("text-lg font-bold")
    with ui.row().classes("gap-2 mt-2"):
        back_btn = ui.button("Back", on_click=lambda: on_back()).props("outline color=primary") \
            if on_back is not None else None
        run_btn = ui.button("Run all dates", on_click=lambda: _run()).props("color=primary")
    terminal = ui.column().classes("w-full")

    async def _run() -> None:
        run_btn.disable()
        if back_btn is not None:
            back_btn.disable()
        terminal.clear()
        buffer: list[str] = []
        with terminal:
            step_lbl = ui.label("Running batch …").classes("text-sm text-muted")
            log = ui.log(max_lines=400).classes("w-full h-64") \
                .style("user-select:text; -webkit-user-select:text; cursor:text")
            summary = ui.column().classes("w-full mt-2 gap-1")

        def sink(date: str, msg: str) -> None:  # worker thread
            tag = f"[{date}] " if date else ""
            buffer.append(f"[{time.strftime('%H:%M:%S')}] {tag}{msg}")
            if msg.startswith("=== "):
                step_lbl.text = f"Running {date} …"

        ticker = ui.timer(0.3, lambda: [log.push(buffer.pop(0)) for _ in range(len(buffer))])
        _save_batch_panel_overrides(items, results_root(ctx.cfg))
        result = await run.io_bound(
            pipeline_runner.run_batch, ctx.cfg, items, _to_run_config(ctx), sink)
        ticker.cancel()
        while buffer:
            log.push(buffer.pop(0))

        step_lbl.text = "Batch complete"
        with summary:
            for row in (result or {}).get("dates", []):
                ok = row["status"] == "succeeded"
                ui.label(f"{'✓' if ok else '✗'} {row['date']}: {row['status']}"
                         + ("" if ok else f" — {row.get('error')}")) \
                    .classes("text-sm " + ("" if ok else "text-red-600"))
            combined = (result or {}).get("combined", [])
            if combined:
                ui.label("Combined CSVs:").classes("font-bold mt-1")
                for p in combined:
                    ui.link(str(p), Path(p).resolve().as_uri()).classes("text-sm")
        run_btn.enable()
        if back_btn is not None:
            back_btn.enable()
