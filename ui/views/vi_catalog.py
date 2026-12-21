"""VI catalog page: list built-in + custom VIs; advanced formula editor to add/remove."""
from __future__ import annotations

import json

from nicegui import ui

from ui.services.formula_eval import FormulaError
from ui.services.vi_catalog_service import add_custom_vi, load_catalog, remove_vi, update_vi
from ui.state.models import VICatalogEntry

_BANDS = ["Green", "Red", "RedEdge", "NIR"]
_OPS = ["+", "-", "*", "/", "^", "(", ")", "sqrt(", "abs(", "min(", "max("]


def render_vi_catalog(ctx) -> None:
    """List every VI (builtin + custom); advanced editor to add/remove.

    `ctx` (the workspace Ctx) is used only to warn before removing a VI
    referenced by the current run configuration.
    """
    container = ui.column().classes("w-full gap-4")

    def _refresh() -> None:
        container.clear()
        with container:
            _build()

    def _referenced(name: str) -> bool:
        return name == getattr(ctx, "diagnostic_vi", None) or name in getattr(
            ctx, "crop_selections", (),
        )

    def _do_remove(name: str) -> None:
        remove_vi(name)
        _refresh()

    def _remove(name: str) -> None:
        if not _referenced(name):
            _do_remove(name)
            return
        with ui.dialog() as dlg, ui.card():
            ui.label(f"'{name}' is used by the current run configuration.")
            with ui.row().classes("gap-2 justify-end w-full"):
                ui.button("Cancel", on_click=dlg.close).props("flat")
                ui.button(
                    "Remove anyway",
                    on_click=lambda: (dlg.close(), _do_remove(name)),
                ).props("color=negative")
        dlg.open()

    def _build() -> None:
        ui.label("Vegetation Index Catalog").classes("text-xl font-bold")
        for e in load_catalog():
            with ui.row().classes("items-center gap-3 w-full no-wrap"):
                ui.label(e.name).classes("font-bold w-32")
                ui.label(e.source).classes(
                    "text-xs w-16 " + ("text-primary" if e.source == "custom" else "text-muted")
                )
                ui.label(e.formula).classes(
                    "grow text-sm font-mono" + ("" if e.valid else " text-negative")
                )
                ui.label(e.description).classes("text-sm text-muted w-64 truncate")
                edit_btn = ui.button(icon="edit", on_click=lambda en=e: _edit(en)) \
                    .props("flat dense round color=primary")
                if e.source == "builtin":
                    edit_btn.disable()
                    edit_btn.tooltip("Built-in VIs can't be edited")
                ui.button(icon="delete", on_click=lambda n=e.name: _remove(n)) \
                    .props("flat dense round color=negative")

        ui.separator()
        title = ui.label("Add custom vegetation index").classes("text-lg font-bold mt-2")
        with ui.column().classes("gap-2 w-full max-w-2xl"):
            name_in = ui.input("Name").classes("w-full")
            desc_in = ui.input("Description").classes("w-full")
            formula_in = ui.input("Formula (e.g. (NIR - Red) / (NIR + Red))") \
                .classes("w-full font-mono")

            def _insert_token(token: str) -> None:
                # Insert at the caret instead of always appending, so the
                # cursor can be repositioned between clicks to place operators
                # precisely. Quasar's QInput puts the `id` prop directly on the
                # native <input> (not a wrapper), so getHtmlElement() may
                # already *be* the input — only descend with querySelector if
                # it isn't. Sets the DOM value + fires a real `input` event so
                # NiceGUI's own value-binding (which also just listens for
                # `input`) stays in sync — no server round-trip needed before
                # the caret can be restored.
                ui.run_javascript(f"""
                    const root = getHtmlElement({formula_in.id});
                    const el = root && root.tagName === "INPUT" ? root : root?.querySelector("input");
                    if (!el) return;
                    const start = el.selectionStart ?? el.value.length;
                    const end = el.selectionEnd ?? start;
                    const tok = {json.dumps(token)};
                    el.value = el.value.slice(0, start) + tok + el.value.slice(end);
                    el.dispatchEvent(new Event("input", {{ bubbles: true }}));
                    const pos = start + tok.length;
                    el.focus();
                    el.setSelectionRange(pos, pos);
                """)

            ref_in = ui.input("Reference").classes("w-full")
            with ui.row().classes("gap-2 flex-wrap"):
                for tok in _BANDS + _OPS:
                    ui.button(tok, on_click=lambda t=tok: _insert_token(t)) \
                        .props("outline size=md").classes("text-base font-mono px-3")
            err = ui.label("").classes("text-negative")

            editing = {"original": None}  # None = adding new; else original name being edited

            def _edit(entry: VICatalogEntry) -> None:
                if entry.source == "builtin":
                    return
                editing["original"] = entry.name
                name_in.value = entry.name
                desc_in.value = entry.description
                formula_in.value = entry.formula
                ref_in.value = entry.reference
                err.text = ""
                title.text = f"Edit '{entry.name}'"
                save_btn.text = "Update"
                cancel_btn.set_visibility(True)

            def _cancel_edit() -> None:
                editing["original"] = None
                name_in.value = desc_in.value = formula_in.value = ref_in.value = ""
                err.text = ""
                title.text = "Add custom vegetation index"
                save_btn.text = "Save"
                cancel_btn.set_visibility(False)

            def _save() -> None:
                name, formula = name_in.value.strip(), formula_in.value.strip()
                if not name or not formula:
                    err.text = "Name and formula are required."
                    return
                entry = VICatalogEntry(
                    name=name, description=desc_in.value.strip(),
                    formula=formula, reference=ref_in.value.strip(),
                    source="custom", valid=True,
                )
                try:
                    if editing["original"] is not None:
                        update_vi(editing["original"], entry)
                    else:
                        add_custom_vi(entry)
                except FormulaError as exc:
                    err.text = str(exc)
                    return
                _refresh()

            with ui.row().classes("gap-2 items-center"):
                save_btn = ui.button("Save", on_click=_save).props("color=primary")
                cancel_btn = ui.button("Cancel edit", on_click=_cancel_edit).props("flat")
                cancel_btn.set_visibility(False)

    _refresh()
