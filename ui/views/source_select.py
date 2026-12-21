"""Source selection: editable path fields + native Browse for raw images + shapefile."""
from __future__ import annotations

from pathlib import Path

from nicegui import ui

from ui.services.config import raw_images_root, results_root
from ui.services.date_discovery import discover_dates, is_single_date_folder
from ui.views.file_picker import pick_folder, pick_shapefile

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _outside_project(p: Path) -> bool:
    """True when `p` is a real directory living outside the RawProcessor tree.

    A stale network drive makes resolve()/is_dir() raise instead of returning
    False, so both are guarded (see file_picker._accessible_drives).
    """
    try:
        return p.is_dir() and not p.resolve().is_relative_to(_PROJECT_ROOT)
    except (OSError, ValueError):
        return False


def render_source_select(ctx, on_next) -> None:
    """Two path fields (pre-filled defaults) each with a native Browse button.

    The field is the source of truth — the user may type/paste any path, or use
    Browse to fill it. Load reads the fields directly.
    """
    raw_default = str(raw_images_root(ctx.cfg))
    shp_default = str(Path(ctx.cfg["paths"]["shapefile"]).resolve())
    out_default = str(results_root(ctx.cfg))

    ui.label("Select Raw Images And Plot Boundaries").classes("text-xl font-bold mb-2")

    with ui.column().classes("gap-4 w-full max-w-4xl"):
        with ui.row().classes("items-center gap-3 w-full no-wrap"):
            raw_in = ui.input("Raw Image Folder", value=raw_default).classes("grow")
            ui.button("Browse Raw Image", on_click=lambda: _browse_raw()).props("color=primary")
        with ui.row().classes("items-center gap-3 w-full no-wrap"):
            shp_in = ui.input("Shapefile (.shp)", value=shp_default).classes("grow")
            ui.button("Browse Shapefile", on_click=lambda: _browse_shp()).props("color=primary")
        with ui.row().classes("items-center gap-3 w-full no-wrap"):
            out_in = ui.input("Output Folder", value="").classes("grow")
            ui.button("Browse Output", on_click=lambda: _browse_out()) \
                .props("color=primary")

    msg = ui.label("").classes("text-secondary mt-2")
    output_state = {"setting_default": False, "custom": False}

    def _set_default_output(value: str) -> None:
        output_state["setting_default"] = True
        out_in.value = value
        output_state["setting_default"] = False

    def _sync_out(raw: str) -> None:
        """Fill the output field: batch root in multiple-date mode, else the
        single date's folder. Shown (and editable) in both modes."""
        if output_state["custom"]:
            return
        p = Path(raw) if raw else None
        if not p or not p.is_dir():
            _set_default_output("")
            return
        if ctx.mode_pref == "batch":
            _set_default_output(str(results_root(ctx.cfg)))
        elif is_single_date_folder(p):
            _set_default_output(str(results_root(ctx.cfg) / p.name))
        else:
            _set_default_output("")  # single mode needs a dated folder; _load explains

    def _work_base() -> str | None:
        """Where Browse should open once the data lives outside the project: the
        folder holding the raw-images root, since shp/ and output/ sit beside it.
        None while the raw field still points inside RawProcessor (keep defaults).
        """
        raw = Path(raw_in.value.strip()) if raw_in.value else None
        if raw is None or not _outside_project(raw):
            return None
        root = raw.parent if is_single_date_folder(raw) else raw
        return str(root.parent)

    async def _browse_raw() -> None:
        p = await pick_folder(raw_in.value or raw_default)
        if p:
            raw_in.value = str(p)
            _sync_out(str(p))

    raw_in.on_value_change(lambda e: _sync_out(e.value))  # typed path re-syncs output
    out_in.on_value_change(
        lambda _e: output_state.update(custom=not output_state["setting_default"])
    )
    ctx.on_mode_change = lambda: _sync_out(raw_in.value)  # header switch re-syncs
    _sync_out(raw_in.value)  # prefilled default may already be a single date

    async def _browse_shp() -> None:
        p = await pick_shapefile(_work_base() or shp_in.value or shp_default)
        if p:
            shp_in.value = str(p)

    async def _browse_out() -> None:
        start = out_in.value if output_state["custom"] and out_in.value else None
        p = await pick_folder(start or _work_base() or out_in.value or out_default)
        if p:
            output_state["custom"] = True
            out_in.value = str(p)

    def _load() -> None:
        raw = Path(raw_in.value.strip()) if raw_in.value else None
        shp = Path(shp_in.value.strip()) if shp_in.value else None
        if not raw or not raw.is_dir():
            msg.text = "Raw Image Folder is not a valid directory."
            return
        if not shp or shp.suffix.lower() != ".shp" or not shp.exists():
            msg.text = "Shapefile must be an existing .shp file."
            return
        items = discover_dates(raw)
        if not items:
            msg.text = "No recognizable flight date in that folder (expected e.g. 2025-06-18)."
            return
        if ctx.mode_pref == "single" and len(items) > 1:
            msg.text = "That folder holds multiple dates — turn on Multiple-date mode " \
                       "(top right), or browse into a single date folder."
            return
        ctx.shapefile = shp
        ctx.cfg["paths"]["shapefile"] = str(ctx.shapefile)
        raw_root = raw.parent if is_single_date_folder(raw) else raw
        ctx.cfg["paths"]["raw_images_dir"] = str(raw_root)
        ctx.preview_cache.clear()  # fresh run — drop any prior date previews
        ctx.items = items
        ctx.date_item = items[0]
        if ctx.mode_pref == "batch":
            # Output field IS the batch root; each date lands in <root>/<date>.
            root = Path(out_in.value.strip()) if out_in.value else results_root(ctx.cfg)
            ctx.cfg["paths"]["output_dir"] = str(root)
            for it in items:
                it.output_dir = root / it.date
                it.output_dir.mkdir(parents=True, exist_ok=True)
            ctx.source_mode = "batch"
        else:
            # Output field IS the exact run folder — everything lands directly in it,
            # no <date> subfolder appended (default already ends in the date).
            field = Path(out_in.value.strip()) if out_in.value else (Path(out_default) / items[0].date)
            field.mkdir(parents=True, exist_ok=True)
            ctx.cfg["paths"]["output_dir"] = str(field.parent)  # results_root fallback
            items[0].output_dir = field
            ctx.source_mode = "single"
        on_next()

    ui.button("Load", on_click=_load).props("color=primary").classes("mt-4")
