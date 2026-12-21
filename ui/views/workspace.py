"""Single-date workspace flow: source → review → configure → run (US1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nicegui import ui

from ui.services.config import load_cfg
from ui.state import DateReviewItem, MetadataSummary, PanelPolygon
from ui.views.metadata_review import render_batch_review, render_review
from ui.views.run_config import render_run_config
from ui.views.run_monitor import render_batch_run_monitor, render_run_monitor
from ui.views.source_select import render_source_select


@dataclass
class Ctx:
    """Per-session workspace state threaded through the flow."""

    cfg: dict[str, Any]
    date_item: DateReviewItem | None = None
    items: list[DateReviewItem] = field(default_factory=list)  # batch: all dates
    source_mode: str = "single"  # actual mode of the loaded run ("single" | "batch")
    mode_pref: str = "single"  # header switch: "single" | "batch" (chosen before Load)
    on_mode_change: Any = None  # source_select registers a re-sync callback here
    preview_cache: dict[str, dict] = field(default_factory=dict)  # per-date loaded preview
    metadata: MetadataSummary | None = None
    metadata_df: Any = None  # raw Step-1 DataFrame, reused by the run (no re-parse)
    # Panel state for the ONE selected capture (see panel_selection): boxes
    # belong to the photo they were drawn on, so switching capture reloads
    # all of this rather than carrying anything across.
    panel_info: Any = None
    panel_capture_key: str = ""
    flight_times: list = field(default_factory=list)
    panel_confirmed: bool = False
    panel_images: dict[str, Any] = field(default_factory=dict)
    panel_urls: dict[str, str] = field(default_factory=dict)  # preloaded band previews
    panel_polys: dict[str, PanelPolygon] = field(default_factory=dict)
    panel_detected: dict[str, PanelPolygon] = field(default_factory=dict)  # detection baseline
    panel_linked: bool = False  # default: adjust each band independently
    next_hint: Any = None  # label beside Review's Next button (batch progress)
    shapefile: Any = None
    albedo_csv: Any = None  # panel albedo CSV in force for the reviewed date
    generate_report: bool = True
    diagnostic_vi: str = "NDVI"
    export_plot_crops: bool = False
    crop_selections: tuple[str, ...] = ()


def render_workspace(ctx: Ctx | None = None) -> None:
    """Build the 4-step workspace.

    Later steps need state produced by earlier ones, so each step's body is
    (re)built when the stepper enters it, via on_value_change. `ctx` is created
    by the page (shared with the header mode switch) so state survives section
    switches; a standalone call still works.
    """
    if ctx is None:
        ctx = Ctx(cfg=load_cfg())

    with ui.column().classes("w-full p-4 gap-4"):
        with ui.stepper().props("flat").classes("w-full") as stepper:
            with ui.step("Source"):
                render_source_select(ctx, on_next=stepper.next)
            with ui.step("Review"):
                review_slot = ui.column().classes("w-full")
            with ui.step("Configure"):
                config_slot = ui.column().classes("w-full")
            with ui.step("Run"):
                run_slot = ui.column().classes("w-full")

    def _on_step(step: str) -> None:
        if step == "Review":
            review_slot.clear()
            with review_slot:
                if ctx.source_mode == "batch":
                    render_batch_review(ctx, on_next=stepper.next, on_back=stepper.previous)
                else:
                    render_review(ctx, on_next=stepper.next, on_back=stepper.previous)
        elif step == "Configure":
            config_slot.clear()
            with config_slot:
                render_run_config(ctx, on_next=stepper.next, on_back=stepper.previous)
        elif step == "Run":
            run_slot.clear()
            with run_slot:
                if ctx.source_mode == "batch":
                    render_batch_run_monitor(ctx, on_back=stepper.previous)
                else:
                    render_run_monitor(ctx, on_back=stepper.previous)

    stepper.on_value_change(lambda e: _on_step(e.value))
