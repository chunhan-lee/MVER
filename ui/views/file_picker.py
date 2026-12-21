"""Local folder / shapefile picker — native OS dialog, custom browser fallback.

The app runs on the user's own machine, so "the server filesystem" is the local
filesystem. Native (pywebview) mode uses the real Windows dialog; web mode falls
back to a lightweight in-page browser that can still reach any local path.
"""
from __future__ import annotations

import string
from pathlib import Path

from nicegui import app, ui


def _start_dir(start: str) -> str:
    p = Path(start) if start else Path.home()
    return str(p if p.is_dir() else p.parent)


def _accessible_drives() -> list[str]:
    """Drive letters that actually respond. A stale/unauthorized network-drive
    mapping (e.g. a disconnected `Z:`) makes `Path.exists()` raise OSError
    instead of returning False, so each letter is probed individually.
    """
    drives = []
    for c in string.ascii_uppercase:
        d = f"{c}:\\"
        try:
            if Path(d).exists():
                drives.append(d)
        except OSError:
            pass
    return drives


async def _native_dialog(folder: bool, start: str, exts: tuple[str, ...]) -> Path | None:
    import webview

    win = app.native.main_window
    if hasattr(webview, "FileDialog"):  # pywebview >= 5.4 enum
        kind = webview.FileDialog.FOLDER if folder else webview.FileDialog.OPEN
    else:
        kind = webview.FOLDER_DIALOG if folder else webview.OPEN_DIALOG
    file_types = () if folder else (f"Supported ({';'.join('*' + e for e in exts)})",)
    # NiceGUI's WindowProxy.create_file_dialog is already async (marshals to the
    # webview GUI thread) — await it directly; wrapping in run.io_bound hangs it.
    result = await win.create_file_dialog(
        dialog_type=kind, directory=_start_dir(start), file_types=file_types,
    )
    if not result:
        return None
    return Path(result[0])


async def _browser_dialog(folder: bool, start: str, exts: tuple[str, ...]) -> Path | None:
    cur = {"dir": Path(_start_dir(start))}
    with ui.dialog() as dialog, ui.column().classes("app-panel p-4 w-[640px] h-[520px] gap-2"):
        crumb = ui.label().classes("text-sm text-muted truncate")
        listing = ui.column().classes("w-full grow overflow-auto gap-0")

        def go(d: Path) -> None:
            try:
                list(d.iterdir())
            except (PermissionError, OSError):
                return
            cur["dir"] = d
            render()

        def render() -> None:
            crumb.text = str(cur["dir"])
            listing.clear()
            with listing:
                with ui.row().classes("gap-1 mb-1 flex-wrap"):
                    for d in _accessible_drives():
                        ui.button(d, on_click=lambda d=d: go(Path(d))).props("flat dense")
                ui.button(".. up", on_click=lambda: go(cur["dir"].parent)).props("flat dense")
                try:
                    entries = sorted(cur["dir"].iterdir(),
                                     key=lambda p: (p.is_file(), p.name.lower()))
                except (PermissionError, OSError):
                    entries = []
                for p in entries:
                    if p.is_dir():
                        ui.button(f"📁 {p.name}", on_click=lambda p=p: go(p)) \
                            .props("flat dense align=left").classes("w-full")
                    elif not folder and p.suffix.lower() in exts:
                        ui.button(f"📄 {p.name}", on_click=lambda p=p: dialog.submit(p)) \
                            .props("flat dense align=left").classes("w-full")

        with ui.row().classes("w-full justify-end gap-2"):
            if folder:
                ui.button("Select this folder",
                          on_click=lambda: dialog.submit(cur["dir"])).props("color=primary")
            ui.button("Cancel", on_click=lambda: dialog.submit(None)).props("flat")
        render()
    return await dialog


async def _pick(folder: bool, start: str, exts: tuple[str, ...]) -> Path | None:
    if app.native.main_window is not None:
        try:
            return await _native_dialog(folder, start, exts)
        except Exception as exc:  # native dialog unavailable → don't fail silently
            ui.notify(f"Native picker unavailable ({exc}); using in-app browser.",
                      type="warning")
    return await _browser_dialog(folder, start, exts)


async def pick_folder(start: str) -> Path | None:
    return await _pick(True, start, ())


async def pick_shapefile(start: str) -> Path | None:
    return await _pick(False, start, (".shp",))


async def pick_file(start: str, exts: tuple[str, ...]) -> Path | None:
    return await _pick(False, start, exts)
