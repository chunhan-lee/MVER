"""Panel-mask editor: draggable rotated quad(s) over the calibration-panel image.

Client-side dragging (SVG + pointer events) — no per-mousemove server round-trip
(that flooded the websocket and reset the stepper). Python only receives the final
vertices on pointer-release. A corner drags one vertex; grabbing inside the quad
moves the whole box. Zoom is a pure SVG viewBox change centred on the mask.

One band shown large (draggable) at a time; the rest as a strip of small,
non-interactive preview thumbnails below it — click a thumbnail to make that
band the big one. Independent mode (default) edits only the selected band;
linked mode propagates the active band's edit to the others at each band's
own detected panel centroid.
"""
from __future__ import annotations

import asyncio
import base64

import cv2
import numpy as np
from nicegui import ui

from ui.state import PanelPolygon

# Installed once per page (window guard). Document-level delegation survives DOM
# swaps; every editable SVG carries class pnl-svg + data-band. Corner handles have
# class pnl-h; the polygon has class pnl-move (grab-to-move). Emits {band, verts}
# only on pointer release.
_DRAG_JS = """
if (!window._pnlDrag) {
  window._pnlDrag = true;
  let cur = null;
  function xy(svg, e){
    const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    const q = p.matrixTransform(svg.getScreenCTM().inverse());
    return [q.x, q.y];
  }
  function handles(svg){
    return [...svg.querySelectorAll('.pnl-h')].sort((a,b)=>a.dataset.i-b.dataset.i);
  }
  function repoly(svg){
    const hs = handles(svg); const poly = svg.querySelector('.pnl-move');
    if(poly) poly.setAttribute('points', hs.map(h=>h.getAttribute('cx')+','+h.getAttribute('cy')).join(' '));
  }
  document.addEventListener('pointerdown', e=>{
    const t = e.target; if(!t.classList) return;
    const svg = t.closest('svg.pnl-svg'); if(!svg) return;
    if(t.classList.contains('pnl-h')){
      cur = {svg, mode:'corner', el:t}; e.preventDefault();
    } else if(t.classList.contains('pnl-move')){
      const [x,y] = xy(svg,e);
      cur = {svg, mode:'move', x, y,
             base: handles(svg).map(h=>[+h.getAttribute('cx'), +h.getAttribute('cy')])};
      e.preventDefault();
    }
  });
  document.addEventListener('pointermove', e=>{
    if(!cur) return; const [x,y] = xy(cur.svg, e);
    if(cur.mode==='corner'){ cur.el.setAttribute('cx',x); cur.el.setAttribute('cy',y); }
    else { const dx=x-cur.x, dy=y-cur.y; handles(cur.svg).forEach((h,i)=>{
             h.setAttribute('cx', cur.base[i][0]+dx); h.setAttribute('cy', cur.base[i][1]+dy); }); }
    repoly(cur.svg);
  });
  function end(){
    if(!cur) return; const svg = cur.svg;
    const verts = handles(svg).map(h=>[+h.getAttribute('cx'), +h.getAttribute('cy')]);
    const band = svg.dataset.band; cur = null;
    emitEvent('panel_vertices', {band, verts});
  }
  document.addEventListener('pointerup', end);
  document.addEventListener('pointercancel', end);
}
"""


# JPEG, not PNG: these are 2592x1944 8-bit previews that get re-pushed to the
# browser on every band switch, timing switch and zoom step. PNG costs ~3.6 MB
# of base64 per band and that transfer *is* the lag the user sees; q85 JPEG is
# ~0.8 MB for a preview whose only job is to place four draggable corners.
_JPEG_QUALITY = 85


def _to_data_url(gray: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    b64 = base64.b64encode(buf).decode() if ok else ""
    return f"data:image/jpeg;base64,{b64}"


def band_data_urls(images: dict[str, np.ndarray]) -> dict[str, str]:
    """Encode one timing's full-frame band previews.

    Called from the preview preload (a worker thread, in parallel across dates)
    so that switching band or before/after in the editor is a dict lookup rather
    than a stretch + encode.
    """
    return {b: _to_data_url(_stretch8(img)) for b, img in images.items()}


def _stretch8(img16: np.ndarray) -> np.ndarray:
    v = img16.astype(np.float32)
    lo, hi = np.percentile(v, (2, 98))
    return (np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def _centroid(poly: PanelPolygon) -> tuple[float, float]:
    xs = [c for c, _ in poly.vertices]
    ys = [r for _, r in poly.vertices]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _fit_zoom(poly: PanelPolygon, W: int, H: int) -> float:
    """Zoom so the target's larger side fills ~60% of the view, whole target visible.

    ponytail: sensor-agnostic — derived from the detected box size, not hardcoded.
    Tune the 0.6 knob if a different framing feels better.
    """
    xs = [c for c, _ in poly.vertices]
    ys = [r for _, r in poly.vertices]
    tw = max(max(xs) - min(xs), 1.0)
    th = max(max(ys) - min(ys), 1.0)
    z = 0.6 / max(tw / W, th / H)
    z = round(z * 4) / 4  # snap to 0.25 steps (matches the slider)
    return float(min(max(z, 1.0), 8.0))


def panel_crop_data_url(img16: np.ndarray, poly: PanelPolygon, margin: float = 0.6) -> str:
    """Crop a SQUARE region around the polygon bbox (+margin), stretch, draw the mask.

    Square by construction, not by CSS: these render as a row of thumbnails and a
    mix of aspect ratios reads badly, while forcing the aspect in CSS would crop
    the mask itself out of view. When the window would run off the image it is
    shifted rather than shrunk, so it stays square.
    """
    xs = [c for c, _ in poly.vertices]
    ys = [r for _, r in poly.vertices]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    H, W = img16.shape
    side = min(max(w, h) * (1.0 + 2.0 * margin), float(min(W, H)))
    a = int(round(min(max((x0 + x1) / 2 - side / 2, 0), W - side)))
    b = int(round(min(max((y0 + y1) / 2 - side / 2, 0), H - side)))
    s = int(round(side))
    bgr = cv2.cvtColor(_stretch8(img16[b:b + s, a:a + s]), cv2.COLOR_GRAY2BGR)
    pts = np.array([[int(cx - a), int(cy - b)] for cx, cy in poly.vertices], np.int32)
    cv2.polylines(bgr, [pts], True, (96, 255, 22), max(int(w * 0.03), 2))
    return _to_data_url(bgr)


def render_panel_editor(ctx) -> None:
    if not ctx.panel_images:
        ui.label("No calibration panel available for this date.").classes("text-orange-600")
        return

    bands = [b for b in ctx.panel_images if b in ctx.panel_polys]
    # Preloaded by build_preview_cache; encode on the spot only if this editor
    # was opened on images that never went through the preload.
    urls = ctx.panel_urls or band_data_urls(ctx.panel_images)
    H, W = ctx.panel_images[bands[0]].shape
    _fit0 = ctx.panel_detected.get(bands[0], ctx.panel_polys[bands[0]])
    state = {"band": bands[0], "zoom": _fit_zoom(_fit0, W, H)}
    html_els: dict[str, "ui.html"] = {}  # active band only — the big draggable SVG
    thumb_els: dict[str, "ui.image"] = {}  # other bands — static preview thumbnails
    editor_id = object()  # only the latest editor handles events (Review re-entry)
    ctx._panel_ed = editor_id

    def _viewbox(b: str) -> tuple[float, float, float, float]:
        z = state["zoom"]
        cx, cy = _centroid(ctx.panel_polys[b])
        w, h = W / z, H / z
        x0 = min(max(cx - w / 2, 0), max(W - w, 0))
        y0 = min(max(cy - h / 2, 0), max(H - h, 0))
        return x0, y0, w, h

    def _markup(b: str) -> str:
        x0, y0, w, h = _viewbox(b)
        rad, sw = w * 0.012, max(w * 0.004, 1)
        verts = ctx.panel_polys[b].vertices
        pts = " ".join(f"{c},{r}" for c, r in verts)
        handles = "".join(
            f'<circle class="pnl-h" data-i="{i}" cx="{c}" cy="{r}" r="{rad}" '
            f'fill="#16ff60" fill-opacity="0.5" stroke="#0a0" stroke-width="{sw}" '
            f'style="cursor:grab"/>'
            for i, (c, r) in enumerate(verts)
        )
        return (
            f'<svg class="pnl-svg" data-band="{b}" viewBox="{x0} {y0} {w} {h}" '
            f'style="width:100%;border:1px solid #E9DFD5;touch-action:none">'
            f'<image href="{urls[b]}" x="0" y="0" width="{W}" height="{H}"/>'
            f'<polygon class="pnl-move" points="{pts}" fill="#16ff60" fill-opacity="0.12" '
            f'stroke="#16ff60" stroke-width="{sw}" style="cursor:move"/>{handles}</svg>'
        )

    def refresh(b: str) -> None:
        if b == state["band"] and b in html_els:
            html_els[b].set_content(_markup(b))
        elif b in thumb_els:
            thumb_els[b].set_source(panel_crop_data_url(ctx.panel_images[b], ctx.panel_polys[b]))

    def refresh_all() -> None:
        for b in bands:
            refresh(b)

    def on_verts(e) -> None:
        if getattr(ctx, "_panel_ed", None) is not editor_id:
            return  # a newer editor (later Review visit) owns the state now
        band = e.args["band"]
        verts = [(float(np.clip(x, 0, W)), float(np.clip(y, 0, H))) for x, y in e.args["verts"]]
        if ctx.panel_linked and ctx.panel_detected:
            # Active band keeps the dragged verts. Other bands get the dragged
            # SHAPE placed at (their own detected centroid + the SAME move delta
            # the user applied to the active band). Reshape-only → delta 0 → each
            # band re-centres on its own detected panel (parallax mapping). Move →
            # all bands follow by the same delta (fixes show-all move desync).
            cbx = sum(x for x, _ in verts) / len(verts)
            cby = sum(y for _, y in verts) / len(verts)
            dcx, dcy = _centroid(ctx.panel_detected.get(band, ctx.panel_polys[band]))
            tdx, tdy = cbx - dcx, cby - dcy  # how far the active band moved
            for ob in bands:
                if ob == band:
                    ctx.panel_polys[ob] = PanelPolygon(ob, tuple(verts))
                    continue
                ox, oy = _centroid(ctx.panel_detected.get(ob, ctx.panel_polys[ob]))
                ncx, ncy = ox + tdx, oy + tdy  # this band's detected centre + move
                ctx.panel_polys[ob] = PanelPolygon(
                    ob, tuple((x - cbx + ncx, y - cby + ncy) for x, y in verts))
            for ob in bands:  # live-update the OTHER visible panels
                if ob != band:
                    refresh(ob)
        else:
            ctx.panel_polys[band] = PanelPolygon(band, tuple(verts))

    # Point the page's single stable dispatcher (registered once in ui/app.py) at
    # this editor's handler, instead of calling ui.on(...) again here — repeated
    # registration corrupts sibling elements' click wiring in NiceGUI (see the
    # comment where ctx._panel_vertices_handler is first set up).
    ctx._panel_vertices_handler = on_verts

    # ---- layout: image (left, ~50%) + adjustment (right, grows, no gap) ----
    with ui.row().classes("w-full gap-6 no-wrap items-start"):
        with ui.column().style("width:50%").classes("gap-2"):
            title = ui.label().classes("font-bold text-center w-full text-base")
            image_area = ui.column().classes("w-full gap-2")
        with ui.column().classes("flex-grow gap-3"):
            ui.label("Panel Adjustment").classes("font-bold text-base")
            indep = ui.checkbox("Adjust all bands together", value=ctx.panel_linked)
            ui.label("Zoom").classes("text-sm")
            zoom_slider = ui.slider(min=1.0, max=8.0, step=0.25, value=state["zoom"]) \
                .props("label-always").classes("w-full")
            ui.button("Reset", on_click=lambda: _reset()).props("outline color=primary") \
                .classes("w-full")
            ui.label("Drag a corner to reshape; drag inside the box to move it. "
                      "Click a thumbnail below to edit that band instead.") \
                .classes("text-xs text-muted")

    def rebuild() -> None:
        image_area.clear()
        html_els.clear()
        thumb_els.clear()
        title.text = f"Band: {state['band']}"
        with image_area:
            html_els[state["band"]] = ui.html("").classes("w-full")
            rest = [b for b in bands if b != state["band"]]
            if rest:
                with ui.row().classes("w-full gap-1 no-wrap"):
                    for b in rest:
                        with ui.column().classes("flex-1 gap-0 items-center cursor-pointer") \
                                .on("click", lambda e, bb=b: _select_band(bb)):
                            ui.label(b).classes("text-xs text-center w-full")
                            thumb_els[b] = ui.image("").classes("w-full border")
        refresh_all()

    async def _select_band(b: str) -> None:
        """Swap the big editable band. Dims first so the click is acknowledged —
        rebuild() pushes a fresh full-frame image and the browser takes a moment
        to paint it, which without this reads as a dead click."""
        if b == state["band"]:
            return
        image_area.classes(add="opacity-40 pointer-events-none")
        await asyncio.sleep(0.05)  # yield: let the dim reach the browser first
        state["band"] = b
        rebuild()
        image_area.classes(remove="opacity-40 pointer-events-none")

    def _reset() -> None:
        for b in bands:
            if b in ctx.panel_detected:
                ctx.panel_polys[b] = ctx.panel_detected[b]
        fit = _fit_zoom(ctx.panel_detected.get(state["band"], ctx.panel_polys[state["band"]]), W, H)
        state["zoom"] = fit
        zoom_slider.value = fit
        refresh_all()

    indep.on_value_change(lambda e: ctx.__setattr__("panel_linked", e.value))
    zoom_slider.on_value_change(lambda e: (state.update(zoom=e.value), refresh(state["band"])))

    rebuild()
    # _DRAG_JS installs a document-level, window._pnlDrag-guarded listener — it
    # only needs to run once per browser session, not once per render. Sending
    # it again on every band/timing switch turned out to be the same class of
    # bug as the ui.on("panel_vertices", ...) re-registration issue: NiceGUI's
    # client can get stuck reconciling repeated script-execution requests, to
    # the point where even later, unrelated ui.run_javascript() round trips
    # (e.g. Confirm-button readiness checks) stop getting a response at all.
    if not getattr(ctx, "_drag_js_injected", False):
        ui.run_javascript(_DRAG_JS)
        ctx._drag_js_injected = True
