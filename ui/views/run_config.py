"""Run-configuration step: report / diagnostic-VI / plot-crop toggles."""
from __future__ import annotations

from typing import Callable

from nicegui import ui

from ui.services.vi_catalog_service import load_catalog

_BANDS = ["Green", "Red", "RedEdge", "NIR"]


def _repeater(options: list[str], first: str) -> Callable[[], list[str]]:
    """A +/- list of selects: row 1 has '+', later rows have '-'. Returns a getter.

    ponytail: one helper reused for both the diagnostic and crop pickers.
    """
    rows: list = []  # ui.select elements, in display order
    box = ui.column().classes("gap-1")

    def add(value: str | None = None) -> None:
        with box, ui.row().classes("items-center gap-1") as row:
            sel = ui.select(options, value=value or options[0]).classes("w-64")
            if not rows:
                ui.button(icon="add", on_click=lambda: add()).props("flat dense round")
            else:
                ui.button(icon="remove",
                          on_click=lambda: (_remove(row, sel))).props("flat dense round")
        rows.append(sel)

    def _remove(row, sel) -> None:
        if sel in rows:
            rows.remove(sel)
        row.delete()

    add(first)
    return lambda: [s.value for s in rows if s.value]


def render_run_config(ctx, on_next, on_back=None) -> None:
    """Render run-option controls; store choices on ctx."""
    # Read the catalog fresh on every render (not cached) so edits made on the
    # VI Catalog page show up here without restarting the app (FR-023).
    vis = [e.name for e in load_catalog() if e.valid] \
        or list(ctx.cfg["output"].get("vegetation_indices", ["NDVI"]))
    diag_first = ctx.diagnostic_vi if ctx.diagnostic_vi in vis else vis[0]

    ui.label("Run options").classes("text-lg font-bold")
    report = ui.switch("Generate quality report", value=ctx.generate_report)

    ui.label("Diagnostic VI (report figure uses the first)").classes("text-sm font-medium mt-2")
    diag_get = _repeater(vis, diag_first)

    crops = ui.switch("Export per-plot crop images", value=ctx.export_plot_crops).classes("mt-2")
    with ui.column().classes("gap-1").bind_visibility_from(crops, "value"):
        ui.label("Crop bands / VIs").classes("text-sm font-medium")
        crop_get = _repeater(_BANDS + vis, (_BANDS + vis)[0])

    def _next() -> None:
        ctx.generate_report = report.value
        diag = diag_get() or [diag_first]
        ctx.diagnostic_vi = diag[0]
        ctx.export_plot_crops = crops.value
        ctx.crop_selections = tuple(dict.fromkeys(crop_get())) if crops.value else ()
        on_next()

    with ui.row().classes("gap-2 mt-4"):
        if on_back is not None:
            ui.button("Back", on_click=lambda: on_back()).props("outline color=primary")
        ui.button("Next", on_click=_next).props("color=primary")
