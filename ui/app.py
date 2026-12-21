"""NiceGUI app assembly and page routing for the Pipeline Control UI.

Runs as a native desktop window by default (top menu bar + full-width landscape work area). 
Three sections: Workspace, VI Catalog and Settings.

How to run (from the repo root; entry point is run_ui.py, not this module):
    .conda/python.exe -m pip install -e ".[ui]"   # once: NiceGUI + pywebview
    .conda/python.exe run_ui.py                   # native desktop window
    .conda/python.exe run_ui.py --web             # browser tab, http://localhost:8080
    .conda/python.exe run_ui.py --web --port 8090 --log-level DEBUG
"""
from __future__ import annotations

import logging

from nicegui import ui

logger = logging.getLogger(__name__)

_TITLE = "MVER Control"

# Warm coral/pink palette on a white ground. Flat, square-edged, no drop
# shadows — deliberately un-"AI-card". Quasar brand colours are set via
# ui.colors() (below) so color=primary buttons/steppers actually turn coral,
# not Quasar's default blue.
_PRIMARY, _SECONDARY, _ACCENT = "#E0592B", "#D64D86", "#2F6DB0"

_STYLE = """
<style>
:root {
  --ink: #2A2320; --muted: #8C8077; --line: #E9DFD5; --surface: #FFFFFF;
}
body {
  color: var(--ink);
  background:
    radial-gradient(680px 460px at 10% 4%,  rgba(214,77,134,.05), transparent 60%),
    radial-gradient(720px 520px at 92% 8%,  rgba(224,89,43,.05),  transparent 60%),
    #FFFFFF;
  background-attachment: fixed;
}
/* Flat + square everywhere; drop the AI-card rounding & shadows */
.q-card, .q-field__control, .q-btn, .q-stepper, .q-menu, .q-field__control:before {
  border-radius: 2px !important;
}
.q-card, .q-stepper { box-shadow: none !important; border: 1px solid var(--line); background: var(--surface); }
.q-btn { box-shadow: none !important; text-transform: none; font-weight: 600; letter-spacing: .01em; }
.app-panel { background: var(--surface); border: 1px solid var(--line); }
.app-hairline { border-bottom: 1px solid var(--line); }
.text-muted { color: var(--muted); }
</style>
"""


@ui.page("/")
def _workspace_page() -> None:
    """Single page: switching sections toggles visibility (no route change), so
    the workspace never unmounts and its in-progress state survives navigation.
    """
    from ui.views.workspace import Ctx, render_workspace
    from ui.services.config import load_cfg

    ui.add_head_html(_STYLE)
    ui.colors(primary=_PRIMARY, secondary=_SECONDARY, accent=_ACCENT)
    ui.query(".nicegui-content").classes(replace="w-full max-w-full p-0 gap-0")

    ctx = Ctx(cfg=load_cfg())
    sections: dict[str, ui.column] = {}

    # Registered once per client. render_panel_editor() (panel_overlay.py) reruns
    # on every band/timing switch and would otherwise call ui.on("panel_vertices",
    # ...) again each time — re-registering a page-level custom event listener
    # makes the client drop and "re-render affected elements" (see NiceGUI's own
    # warning), which can silently break the click wiring of sibling elements
    # created in that same update batch (e.g. a freshly rendered Confirm button).
    # A single stable dispatcher sidesteps that: render_panel_editor just points
    # ctx._panel_vertices_handler at its current handler instead of re-registering.
    ctx._panel_vertices_handler = None
    ui.on("panel_vertices",
          lambda e: ctx._panel_vertices_handler(e) if ctx._panel_vertices_handler else None)

    def _show(name: str) -> None:
        for key, col in sections.items():
            col.set_visibility(key == name)

    with ui.header().props("flat").classes(
        "app-hairline bg-white text-[var(--ink)] py-5 px-6 items-center gap-8"
    ):
        with ui.row().classes("items-center gap-3"):
            ui.icon("agriculture").classes("text-4xl text-primary")
            ui.label(_TITLE).classes("text-2xl font-bold tracking-wide")
        for text, key in (("Workspace", "workspace"), ("VI Catalog", "catalog"), ("Settings", "settings")):
            ui.button(text, on_click=lambda k=key: _show(k)).props("flat no-caps") \
                .classes("text-base text-muted px-1 hover:text-primary")
        ui.space()
        # #1: explicit single/multiple-date mode (default single). Batch review
        # + combined CSVs turn on when this is set.
        def _on_mode(e) -> None:
            ctx.mode_pref = "batch" if e.value else "single"
            if ctx.on_mode_change:
                ctx.on_mode_change()
        ui.switch("Multiple-date mode", on_change=_on_mode).props("color=primary")

    sections["workspace"] = ui.column().classes("w-full p-0 gap-0")
    sections["catalog"] = ui.column().classes("w-full p-8")
    sections["settings"] = ui.column().classes("w-full p-8")
    with sections["workspace"]:
        render_workspace(ctx)
    with sections["catalog"]:
        from ui.views.vi_catalog import render_vi_catalog

        render_vi_catalog(ctx)
    with sections["settings"]:
        from ui.views.settings import render_settings

        render_settings()
    _show("workspace")


def start(native: bool = True, port: int = 8080) -> None:
    """Launch the NiceGUI server (blocking)."""
    from ui.services.vi_catalog_service import register_custom_vis

    register_custom_vis()  # pipeline runs pick up any previously-authored custom VIs
    logger.info("Starting Pipeline Control UI on port %d (native=%s)", port, native)
    ui.run(
        title=_TITLE, native=native, port=port, reload=False,
        show=not native, window_size=(1280, 720) if native else None,
    )
