"""Canopy segmentation check: SAM2 box-prompt after v5 YOLO assignment.

For each capture processed by v5:
  - YOLO-assigned plots  → SAM2 box prompt from YOLO bbox
  - GPS-predicted plots  → SAM2 box prompt from projected plot bbox
  Final mask = SAM2 mask ∩ box region (prevents over-segmentation into
  adjacent plots; mirrors the approach in strategy4_image_lattice.py:582).

Outputs to ml_canopy_parallel/canopy_segment_check/{date}/:
  overlays/   per-capture overlay with SAM2 masks layered under v5 grid
  seg_plot_matrix.png   8x10 representative matrix (SAM2 canopy crops)
  canopy_seg_check_log.txt   timing and summary log

Usage:
    .conda/python.exe pipeline/05_ml_canopy/canopy_seg_check.py --date 20250610
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image as _PIL_Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.ml_canopy._yolo_v5_core import (
    _CaptureCache, _S1Result, _compute_mean_residual, draw_overlay_v2,
    RESIDUAL_IQR_FACTOR, PRED_ASSIGN_RATIO_GATE,
)
from pipeline.ml_canopy._yolo_v5_pipeline import (
    _stage0_capture, _compute_global_consensus, _ensure_dependencies,
    _stage1_compute, _final_assignment, _resolve_yolo_weights,
)
from pipeline.canopy_segment.canopy_alignment import strategy4_image_lattice as strategy4
from pipeline.canopy_segment.canopy_alignment.strategy4_image_lattice import (
    _load_sam2_point_predictor, _normalize_sam2_device,
    DEFAULT_SAM2_POINT_CFG, DEFAULT_SAM2_POINT_BASE, DEFAULT_SAM2_POINT_CKPT,
    _thumbnail_from_bbox, _build_plot_grid, _matrix_axis_order,
    CELL_SIZE, CELL_PADDING, MARGIN,
)
from pipeline.ml_canopy.flight_classify import classify_captures
import run_pipeline as base

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Per-plot segmentation result
# --------------------------------------------------------------------------- #
@dataclass
class PlotSegResult:
    plot_id: str
    box:       tuple[int, int, int, int]  # box used as SAM2 prompt
    mask:      np.ndarray | None          # bool H×W, clipped to box; None on fail
    is_yolo:   bool                       # True = from YOLO detection
    nadir_px:  float                      # dist of plot centroid from image centre
    # Fraction of the projected plot polygon inside the frame. Edge slivers stay
    # in the results (dropping them pre-match cascaded neighbours onto the wrong
    # row/col) but are reported so downstream aggregation can down-rank them.
    visible_ratio: float = 1.0
    # Refined plot polygon (x, y) in cropped-image px, for gap-fraction extraction
    # (gap_extract.py). Not used by SAM2 or by any default output.
    polygon_px: np.ndarray | None = None


def _polygon_vertices(proj: Any) -> np.ndarray:
    """Exterior vertices of a projected plot polygon as an (N, 2) float32 array."""
    return np.asarray(proj.polygon.exterior.coords, dtype=np.float32)[:-1]


# --------------------------------------------------------------------------- #
# SAM2 box-prompt segmentation
# --------------------------------------------------------------------------- #
def _run_sam2_box(
    predictor: Any,
    box: tuple[int, int, int, int],
    height: int,
    width: int,
) -> np.ndarray | None:
    """Run SAM2 with a box prompt and clip result to the box region."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None
    try:
        masks, _scores, _ = predictor.predict(
            box=np.array([x1, y1, x2, y2], dtype=np.float32),
            multimask_output=False,
        )
        sam2_mask = masks[0].astype(bool)           # (H, W)
    except Exception as exc:
        logger.debug("SAM2 predict failed: %s", exc)
        return None
    # Intersection: clip to the box region
    box_region = np.zeros((height, width), dtype=bool)
    box_region[y1:y2, x1:x2] = True
    return sam2_mask & box_region


def _segment_capture(
    cache: _CaptureCache,
    s1: _S1Result,
    predictor: Any,
    timing: dict[str, float] | None = None,
) -> list[PlotSegResult]:
    """Set SAM2 image and segment all assigned + predicted plots."""
    capture_started = time.perf_counter()
    image = np.array(_PIL_Image.open(cache.mat_png).convert("RGB"))
    h, w = cache.height, cache.width
    cx, cy = w / 2.0, h / 2.0
    results: list[PlotSegResult] = []

    # SAM2 encode (set_image) + per-plot decode (predict) are inference-only. Without
    # inference_mode the Hiera image encoder builds a full autograd graph whose cost is
    # CPU-side Python bookkeeping — slow, low GPU utilisation, and starved when another
    # window has focus. This is THE extraction-speed fix. Numerics are unchanged.
    import torch  # local: keep torch a lazy dep, matching strategy4_image_lattice
    inference_started = time.perf_counter()
    with torch.inference_mode():
        predictor.set_image(image)
        # encode is one big GPU kernel; the per-box decode below is a Python loop
        # whose cost is host-side. Splitting them is what tells a GPU problem
        # apart from a CPU-scheduling one.
        encode_done = time.perf_counter()
        # Assigned (YOLO-detected)
        for ann, proj, _score in s1.assignments:
            box = ann.bbox
            mask = _run_sam2_box(predictor, box, h, w)
            nadir_px = float(np.hypot(proj.centroid_col - cx, proj.centroid_row - cy))
            results.append(PlotSegResult(
                plot_id=proj.plot_id, box=box, mask=mask,
                is_yolo=True, nadir_px=nadir_px,
                visible_ratio=float(proj.visible_ratio),
                polygon_px=_polygon_vertices(proj),
            ))

        # Predicted (GPS-projected, no YOLO)
        for proj in s1.predicted:
            box = proj.bbox
            mask = _run_sam2_box(predictor, box, h, w)
            nadir_px = float(np.hypot(proj.centroid_col - cx, proj.centroid_row - cy))
            results.append(PlotSegResult(
                plot_id=proj.plot_id, box=box, mask=mask,
                is_yolo=False, nadir_px=nadir_px,
                visible_ratio=float(proj.visible_ratio),
                polygon_px=_polygon_vertices(proj),
            ))
    if timing is not None:
        now = time.perf_counter()
        timing["png_load_s"] = inference_started - capture_started
        timing["sam2_encode_s"] = encode_done - inference_started
        timing["sam2_decode_s"] = now - encode_done
        timing["sam2_inference_s"] = now - inference_started
        timing["segment_capture_s"] = now - capture_started
    return results


# --------------------------------------------------------------------------- #
# Overlay drawing
# --------------------------------------------------------------------------- #
_MASK_ALPHA    = 0.40
_YOLO_MASK_BGR = (0, 200, 60)    # green (canopy detected by YOLO)
_PROJ_MASK_BGR = (0, 180, 220)   # yellow-cyan (GPS-projected, no YOLO)


def _apply_seg_masks(image_rgb: np.ndarray, segs: list[PlotSegResult]) -> np.ndarray:
    """Blend SAM2 masks onto the image; return modified RGB copy."""
    out = image_rgb.copy()
    for seg in segs:
        if seg.mask is None or not seg.mask.any():
            continue
        color_bgr = _YOLO_MASK_BGR if seg.is_yolo else _PROJ_MASK_BGR
        # Convert BGR colour to RGB for overlay
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        m = seg.mask
        out[m] = (
            (1 - _MASK_ALPHA) * out[m].astype(np.float32)
            + _MASK_ALPHA * np.array(color_rgb, dtype=np.float32)
        ).clip(0, 255).astype(np.uint8)
        # Draw contour outline
        contours, _ = cv2.findContours(
            m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color_rgb, 2)
    return out


def draw_seg_overlay(
    s1: _S1Result,
    segs: list[PlotSegResult],
    output_path: Path,
) -> None:
    """Draw SAM2 masks (blended) + v5 YOLO/grid overlay and save."""
    image = np.array(_PIL_Image.open(s1.cache.mat_png).convert("RGB"))
    image_with_masks = _apply_seg_masks(image, segs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    draw_overlay_v2(
        image_with_masks,
        s1.cache.all_anns,
        s1.assignments,
        s1.predicted,
        s1.n_icp_iters_s1,
        s1.rot_s1,
        s1.trans_px,
        output_path,
    )


# --------------------------------------------------------------------------- #
# Representative plot matrix
# --------------------------------------------------------------------------- #
def _seg_thumbnail(
    image_path: Path,
    mask: np.ndarray,
    box: tuple[int, int, int, int],
    cell: int,
) -> np.ndarray:
    """Crop around box, dim non-canopy pixels, return RGB thumbnail."""
    image = np.array(_PIL_Image.open(image_path).convert("RGB"))
    x1, y1, x2, y2 = box
    pad = 16
    cx1 = max(x1 - pad, 0)
    cy1 = max(y1 - pad, 0)
    cx2 = min(x2 + pad, image.shape[1])
    cy2 = min(y2 + pad, image.shape[0])
    crop = image[cy1:cy2, cx1:cx2].copy()
    crop_mask = mask[cy1:cy2, cx1:cx2] if mask is not None else np.zeros(crop.shape[:2], bool)
    # Dim non-canopy
    crop[~crop_mask] = (crop[~crop_mask].astype(np.float32) * 0.35).astype(np.uint8)
    # Green tint on canopy
    tint = np.array([40, 255, 80], dtype=np.float32)
    crop[crop_mask] = (
        crop[crop_mask].astype(np.float32) * 0.70 + tint * 0.30
    ).clip(0, 255).astype(np.uint8)
    if crop.size == 0:
        return np.full((cell, cell, 3), 18, dtype=np.uint8)
    scale = min(cell / crop.shape[1], cell / crop.shape[0])
    tw = max(1, int(round(crop.shape[1] * scale)))
    th = max(1, int(round(crop.shape[0] * scale)))
    resized = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), (tw, th), interpolation=cv2.INTER_AREA)
    canvas = np.full((cell, cell, 3), 12, dtype=np.uint8)
    ox, oy = (cell - tw) // 2, (cell - th) // 2
    canvas[oy:oy + th, ox:ox + tw] = resized
    return canvas


def build_plot_matrix(
    plots_gdf: Any,
    best_per_plot: dict[str, dict[str, Any]],
    obs_count: dict[str, int],
    output_path: Path,
    date_str: str,
) -> None:
    """Build 8×10 representative plot matrix with SAM2 canopy crops."""
    rows, cols = _matrix_axis_order(plots_gdf)
    H = MARGIN * 2 + len(rows) * CELL_SIZE
    W = MARGIN * 2 + len(cols) * CELL_SIZE
    canvas = np.full((H, W, 3), 18, dtype=np.uint8)
    row_to_idx = {r: i for i, r in enumerate(rows)}
    col_to_idx = {c: i for i, c in enumerate(cols)}

    cv2.putText(canvas, f"YOLO-v5 + SAM2 box-prompt canopy - {date_str}",
                (MARGIN, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
    cv2.putText(canvas, "Representative: closest nadir (YOLO-assigned preferred over projected)",
                (MARGIN, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (210, 210, 210), 1)
    cv2.putText(canvas, "Green = SAM2 canopy mask  (dark = background)",
                (MARGIN, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (100, 230, 110), 1)

    for _, plot_row in plots_gdf.iterrows():
        ri = row_to_idx[int(plot_row["ROW"])]
        ci = col_to_idx[int(plot_row["COL"])]
        x0 = MARGIN + ci * CELL_SIZE
        y0 = MARGIN + ri * CELL_SIZE
        x1 = x0 + CELL_SIZE
        y1 = y0 + CELL_SIZE
        plot_id = str(plot_row["plot_id"])
        rec = best_per_plot.get(plot_id)

        # 1. Thumbnail first (fills inner area, may cover background)
        if rec is not None:
            cell = CELL_SIZE - 2 * CELL_PADDING
            thumb = _seg_thumbnail(rec["mat_png"], rec["mask"], rec["box"], cell)
            canvas[y0 + CELL_PADDING:y1 - CELL_PADDING,
                   x0 + CELL_PADDING:x1 - CELL_PADDING] = thumb
        else:
            cv2.putText(canvas, "NO DATA", (x0 + 28, y0 + CELL_SIZE // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, (120, 120, 255), 2)

        # 2. Text labels on top of thumbnail
        n_obs = obs_count.get(plot_id, 0)
        cv2.putText(canvas, f"{plot_id}  n={n_obs}", (x0 + 10, y0 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        cv2.putText(canvas, f"R{int(plot_row['ROW'])} C{int(plot_row['COL'])}",
                    (x0 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 220, 220), 1)
        if rec is not None:
            src = "Y" if rec["is_yolo"] else "P"
            cv2.putText(canvas, f"{rec['capture_idx']} [{src}]",
                        (x0 + 10, y0 + 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (150, 240, 150), 1)

        # 3. Cell border last (always on top)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (90, 90, 90), 1)

    for ri, rv in enumerate(rows):
        y = MARGIN + ri * CELL_SIZE + CELL_SIZE // 2
        cv2.putText(canvas, f"ROW {rv}", (20, y + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.08, (255, 255, 255), 2)
    for ci, cv_ in enumerate(cols):
        x = MARGIN + ci * CELL_SIZE + 14
        cv2.putText(canvas, f"COL {cv_}", (x, 148),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.02, (255, 255, 255), 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    logger.info("Plot matrix → %s", output_path)


# --------------------------------------------------------------------------- #
# Main orchestration
# --------------------------------------------------------------------------- #
def run_canopy_seg_check(
    cfg: dict[str, Any],
    date_str: str,
    result_dir: Path,
    output_dir: Path,
    yolo_conf: float,
    sam2_device: str,
) -> None:
    t_total = time.perf_counter()
    log_lines: list[str] = [f"canopy_seg_check  date={date_str}  device={sam2_device}"]

    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(exist_ok=True)

    from pipeline.plot_selection import load_plot_boundaries
    plots_gdf = load_plot_boundaries(cfg["paths"]["shapefile"], epsg=cfg["crs"]["epsg"])
    plots_gdf = plots_gdf.assign(
        ROW=plots_gdf["ROW"].astype(int),
        COL=plots_gdf["COL"].astype(int),
        plot_id=plots_gdf["plot_id"].astype(str),
    )

    raw_dir = base._resolve_raw_dir(cfg, date_str)
    _, inline_df = _ensure_dependencies(cfg, date_str, raw_dir, result_dir)

    proc         = cfg["processing"]
    yolo_weights = _resolve_yolo_weights(cfg)
    yolo_imgsz   = int(proc.get("ml_yolo_imgsz", strategy4.YOLO_IMGSZ))
    yolo_device  = str(proc.get("ml_yolo_device", strategy4._default_yolo_device()))
    yolo_model   = strategy4._load_yolo_model(yolo_weights)
    mat_root     = result_dir / "ml_canopy_segment" / "materialized"

    # Load SAM2 (fine-tuned decoder, box prompts)
    logger.info("Loading SAM2 …")
    t0 = time.perf_counter()
    predictor = _load_sam2_point_predictor(device=sam2_device)
    log_lines.append(f"SAM2 load: {time.perf_counter()-t0:.1f}s")

    # Stage 0
    logger.info("Stage 0 — YOLO + identity-init ICP …")
    caches:  list[_CaptureCache]  = []
    s0_list: list[dict[str, Any]] = []
    for _, meta_row in inline_df.iterrows():
        cap = strategy4._normalize_capture_idx(meta_row["capture_idx"])
        stem    = f"{raw_dir.name}_{cap}_nir_r_g"
        mat_png = mat_root / f"{stem}.png"
        if not mat_png.exists():
            continue
        cache, s0 = _stage0_capture(mat_png, meta_row, cfg, plots_gdf, cap, stem,
                                    yolo_model, yolo_conf, yolo_imgsz, yolo_device)
        caches.append(cache)
        s0_list.append(s0)

    R_global, t_global = _compute_global_consensus(s0_list)
    global_rot   = float(np.degrees(np.arctan2(R_global[1, 0], R_global[0, 0])))
    global_trans = float(np.hypot(*t_global))
    logger.info("Global consensus: rot=%.2f°  |t|=%.0fpx", global_rot, global_trans)

    # Stage 1 + Safety A (v5 composite Safety B inline)
    valid_residuals: list[float] = []
    s1_results: list[_S1Result] = []
    for cache, s0 in zip(caches, s0_list):
        res = _stage1_compute(cache, R_global, t_global, s0["rot_deg"], global_rot)
        s1_results.append(res)
        if res.mean_residual > 0:
            valid_residuals.append(res.mean_residual)

    # Safety B (composite: residual AND ratio)
    if len(valid_residuals) >= 4:
        med   = float(np.median(valid_residuals))
        q75   = float(np.percentile(valid_residuals, 75))
        q25   = float(np.percentile(valid_residuals, 25))
        r_thr = med + RESIDUAL_IQR_FACTOR * (q75 - q25)
        for i, res in enumerate(s1_results):
            ratio = len(res.predicted) / max(len(res.assignments), 1)
            if res.mean_residual > r_thr and ratio > PRED_ASSIGN_RATIO_GATE:
                new_asgn, new_pred = _final_assignment(
                    res.cache.nodes, res.cache.all_anns,
                    R_global, t_global, res.cache.width, res.cache.height)
                s1_results[i] = _S1Result(
                    cache=res.cache, R=R_global.copy(), t=t_global.copy(),
                    rot_s1=global_rot, trans_px=global_trans, n_icp_iters_s1=0,
                    fallback_a=res.fallback_a,
                    assignments=new_asgn, predicted=new_pred,
                    mean_residual=_compute_mean_residual(new_asgn),
                    s0_rot_deg=res.s0_rot_deg,
                )

    # Per-capture SAM2 + overlay
    logger.info("SAM2 segmentation + overlay for %d captures …", len(s1_results))
    best_per_plot: dict[str, dict[str, Any]] = {}
    obs_count: dict[str, int] = {}

    for s1 in s1_results:
        t0 = time.perf_counter()
        segs = _segment_capture(s1.cache, s1, predictor)
        t_seg = time.perf_counter() - t0

        # Draw overlay
        out_png = overlay_dir / f"{s1.cache.stem}_seg_overlay.png"
        draw_seg_overlay(s1, segs, out_png)
        t_draw = time.perf_counter() - t0

        log_lines.append(
            f"{s1.cache.capture_idx}  plots={len(segs)}"
            f"  seg={t_seg:.1f}s  draw={t_draw:.1f}s"
        )
        logger.info("  %s: %d plots  %.1fs", s1.cache.capture_idx, len(segs), t_seg)

        # Track observation count and best representative per plot
        for seg, mat_png in [(seg, s1.cache.mat_png) for seg in segs]:
            pid = seg.plot_id
            obs_count[pid] = obs_count.get(pid, 0) + 1
            prev = best_per_plot.get(pid)
            better = (prev is None
                      or (seg.is_yolo and not prev["is_yolo"])
                      or (seg.is_yolo == prev["is_yolo"] and seg.nadir_px < prev["nadir_px"]))
            if better:
                best_per_plot[pid] = {
                    "capture_idx": s1.cache.capture_idx,
                    "mat_png": mat_png,
                    "box":     seg.box,
                    "mask":    seg.mask,
                    "is_yolo": seg.is_yolo,
                    "nadir_px": seg.nadir_px,
                }

    # Plot matrix
    build_plot_matrix(plots_gdf, best_per_plot, obs_count,
                      output_dir / "seg_plot_matrix.png", date_str)

    t_elapsed = time.perf_counter() - t_total
    log_lines.append(f"\nTotal elapsed: {t_elapsed:.1f}s")
    log_lines.append(f"Captures processed: {len(s1_results)}")
    log_lines.append(f"Plots with representative: {len(best_per_plot)} / {len(plots_gdf)}")
    log_path = output_dir / "canopy_seg_check_log.txt"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    logger.info("Log → %s", log_path)
    logger.info("Done in %.1fs", t_elapsed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Canopy segmentation check: SAM2 box-prompt after v5 YOLO assignment.")
    parser.add_argument("--date",           type=str,  default="20250610")
    parser.add_argument("--config",         type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--result-v2-root", type=Path,
                        default=ROOT / "ml_canopy_parallel" / "result_v2")
    parser.add_argument("--output-dir",     type=Path,
                        default=ROOT / "ml_canopy_parallel" / "canopy_segment_check")
    parser.add_argument("--yolo-conf",      type=float, default=None)
    parser.add_argument("--sam2-device",    type=str,   default=None)
    parser.add_argument("--log-level",      type=str,   default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = base.load_config(args.config)
    yolo_conf  = args.yolo_conf or float(cfg["processing"].get("ml_yolo_conf", 0.40))
    sam2_device = args.sam2_device or strategy4._default_yolo_device()
    result_dir = args.result_v2_root / args.date
    output_dir = args.output_dir / args.date
    run_canopy_seg_check(cfg, args.date, result_dir, output_dir, yolo_conf, sam2_device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
