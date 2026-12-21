"""Stage-0/1, consensus, dependency prep, and overlay helpers for v5.

Imports only from _yolo_v5_core (no v2/v3/v4 dependency).
Public API consumed by run_yolo_rotation_v5.py, canopy_seg_check.py, ml_step56.py.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image as _PIL_Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.ml_canopy._yolo_v5_core import (
    _CaptureCache, _S1Result, GridNode,
    _project_all_plots, _is_interior, _icp_grid_align, _final_assignment,
    _compute_mean_residual, _max_grid_drift, draw_overlay_v2,
    MIN_CONSENSUS_ANCHORS, CONSENSUS_THRESH_DEG, POST_FALLBACK_THRESH_DEG,
    MAX_GRID_DRIFT_FRAC,
)
from pipeline.canopy_segment.canopy_alignment import strategy4_image_lattice as strategy4
from pipeline.ml_canopy.flight_classify import classify_captures
import run_pipeline as base

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Weights resolution
# --------------------------------------------------------------------------- #
def _resolve_yolo_weights(cfg: dict[str, Any]) -> Path:
    proc = cfg["processing"]
    val = proc.get("ml_yolo_weights",
                   "pipeline/05_ml_canopy/canopy_segment/yolo26/runs/detect/yolo26_new_full_aug/weights/best.pt")
    p = Path(val)
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------------------- #
# Dependency preparation (metadata + materialized PNGs)
# --------------------------------------------------------------------------- #
def _ensure_dependencies(
    cfg: dict[str, Any],
    date_str: str,
    raw_dir: Path,
    result_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure metadata_all.csv and materialized NIR-R-G PNGs exist.

    Returns (metadata_df, inline_df).  Generates on demand from raw TIFs.
    """
    result_dir.mkdir(parents=True, exist_ok=True)
    metadata_csv = result_dir / "metadata_all.csv"
    if metadata_csv.exists():
        metadata_df = pd.read_csv(metadata_csv)
        logger.info("metadata_all.csv loaded (%d captures)", len(metadata_df))
    else:
        logger.info("metadata_all.csv missing — running Step 1 …")
        metadata_df = base.run_step_1(cfg, raw_dir, result_dir)

    fcfg = cfg.get("flight", {})
    classified = classify_captures(
        metadata_df,
        line_heading_deg=fcfg.get("line_heading_deg"),
        inline_threshold_deg=float(fcfg.get("inline_angle_threshold_deg", 10.0)),
        min_stable_inline_run=int(fcfg.get("min_stable_inline_run", 3)),
    )
    inline_df = classified[classified["is_inline"]].reset_index(drop=True)
    logger.info("In-line captures: %d / %d", len(inline_df), len(classified))

    mat_root = result_dir / "ml_canopy_segment" / "materialized"
    mat_root.mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in mat_root.glob("*.png")}

    need: list[str] = []
    for _, row in inline_df.iterrows():
        cap = strategy4._normalize_capture_idx(row["capture_idx"])
        stem = f"{raw_dir.name}_{cap}_nir_r_g"
        if stem not in existing:
            need.append(cap)

    if need:
        n_workers = int(cfg.get("processing", {}).get("n_workers", 4)) or 4
        logger.info("Materializing %d NIR-R-G PNGs (%d workers) …", len(need), n_workers)

        def _mat_one(cap: str) -> None:
            dst = mat_root / f"{raw_dir.name}_{cap}_nir_r_g.png"
            composite = strategy4.SAM_PREPARE.process_capture(raw_dir, cap)
            if composite is None:
                logger.warning("process_capture returned None for %s — skipping", cap)
                return
            _PIL_Image.fromarray(composite).save(dst)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=n_workers) as _pool:
            list(_pool.map(_mat_one, need))
    else:
        logger.info("All %d materialized PNGs already present.", len(inline_df))

    return metadata_df, inline_df


# --------------------------------------------------------------------------- #
# Stage 0: YOLO + GPS projection + ICP(identity init)
# --------------------------------------------------------------------------- #
def _stage0_capture(
    mat_png: Path,
    meta_row: pd.Series,
    cfg: dict[str, Any],
    plots_gdf: Any,
    capture_idx: str,
    stem: str,
    yolo_model: Any,
    yolo_conf: float,
    yolo_imgsz: int,
    yolo_device: str,
) -> tuple[_CaptureCache, dict[str, Any]]:
    """YOLO + GPS project + identity-ICP.  Returns (cache, s0_dict)."""
    image, all_anns = strategy4._load_yolo_annotations(
        mat_png, yolo_model, yolo_conf, yolo_imgsz, yolo_device)
    h, w = image.shape[:2]
    del image  # free memory; re-read from disk in Stage 1

    nodes = _project_all_plots(plots_gdf, meta_row, cfg)
    interior_anns = [a for a in all_anns if _is_interior(a, w, h)]

    R, t, n_iters = _icp_grid_align(nodes, interior_anns, w, h)
    rot_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))

    cache = _CaptureCache(
        capture_idx=capture_idx, stem=stem, mat_png=mat_png, meta_row=meta_row,
        nodes=nodes, all_anns=all_anns, interior_anns=interior_anns,
        width=w, height=h,
    )
    s0 = {
        "capture_idx": capture_idx,
        "rot_deg": rot_deg,
        "t": t,
        "R": R,
        "n_interior": len(interior_anns),
        "n_icp_iters": n_iters,
    }
    return cache, s0


# --------------------------------------------------------------------------- #
# Cross-capture consensus
# --------------------------------------------------------------------------- #
def _compute_global_consensus(
    s0_list: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Quality-weighted global (R, t) from Stage-0 estimates."""
    quality = [r for r in s0_list
               if r["n_interior"] >= MIN_CONSENSUS_ANCHORS and r["n_icp_iters"] > 0]
    if not quality:
        logger.warning("No quality captures for consensus; returning identity")
        return np.eye(2, dtype=float), np.zeros(2, dtype=float)

    med_rot = float(np.median([r["rot_deg"] for r in quality]))
    consensus = [r for r in quality
                 if abs(r["rot_deg"] - med_rot) < CONSENSUS_THRESH_DEG]
    if len(consensus) < 4:
        logger.warning("Only %d consensus; using all %d quality captures",
                       len(consensus), len(quality))
        consensus = quality

    logger.info("Global consensus: %d/%d  median rot=%.2f°",
                len(consensus), len(s0_list), med_rot)

    w = np.array([r["n_interior"] for r in consensus], dtype=float)
    w /= w.sum()
    angs = np.array([np.radians(r["rot_deg"]) for r in consensus])
    avg_ang = float(np.arctan2(
        float(np.average(np.sin(angs), weights=w)),
        float(np.average(np.cos(angs), weights=w)),
    ))
    ca, sa = float(np.cos(avg_ang)), float(np.sin(avg_ang))
    # Per-capture fits are similarity transforms, so the consensus has to carry
    # the scale too — rebuilding a pure rotation here would throw away exactly
    # the correction the similarity fit exists to make, and every Stage-1 ICP
    # would then warm-start from a wrong-sized grid.
    scales = [float(np.hypot(r["R"][0, 0], r["R"][1, 0])) for r in consensus]
    s_global = float(np.average(scales, weights=w))
    R_global = s_global * np.array([[ca, -sa], [sa, ca]], dtype=float)
    # Median, not weighted mean: Stage-1 now pins every capture's grid origin to
    # this translation, so a handful of Stage-0 captures that themselves slipped
    # a whole pitch must not be allowed to drag the anchor. Stage 0 runs from the
    # raw projection with no warm start, so it can still slip; the median ignores
    # those, a mean would bake ~1/6 of a pitch of their error into every capture.
    ts = np.array([r["t"] for r in consensus])
    t_global = np.median(ts, axis=0).astype(float)

    logger.info("Consensus result: rot=%.2f°  scale=%.4f  t=(%.1f, %.1f)px",
                float(np.degrees(avg_ang)), s_global,
                float(t_global[0]), float(t_global[1]))
    return R_global, t_global


# --------------------------------------------------------------------------- #
# Stage 1: ICP from global init + Safety A (rotation deviation fallback)
# --------------------------------------------------------------------------- #
def _stage1_compute(
    cache: _CaptureCache,
    R_init: np.ndarray,
    t_init: np.ndarray,
    s0_rot_deg: float,
    global_rot: float,
) -> _S1Result:
    """Stage-1 ICP from global init; applies Safety A (rotation post-check)."""
    R, t, n_iters = _icp_grid_align(
        cache.nodes, cache.interior_anns, cache.width, cache.height,
        R_init=R_init, t_init=t_init,
    )
    rot_s1 = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))

    fallback_a = False
    rot_off = abs(rot_s1 - global_rot)
    drift = _max_grid_drift(cache.nodes, R, t, R_init, t_init,
                            cache.width, cache.height)
    if rot_off > POST_FALLBACK_THRESH_DEG or drift > MAX_GRID_DRIFT_FRAC:
        logger.info("Safety A: %s rot=%+.1f° (%.1f° off) drift=%.2f cells → fallback",
                    cache.capture_idx, rot_s1, rot_off, drift)
        R, t = R_init.copy(), t_init.copy()
        rot_s1 = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        n_iters = 0
        fallback_a = True

    trans_px = float(np.hypot(*t))
    assignments, predicted = _final_assignment(
        cache.nodes, cache.all_anns, R, t, cache.width, cache.height)
    mean_residual = _compute_mean_residual(assignments)

    return _S1Result(
        cache=cache, R=R, t=t,
        rot_s1=rot_s1, trans_px=trans_px,
        n_icp_iters_s1=n_iters,
        fallback_a=fallback_a,
        assignments=assignments, predicted=predicted,
        mean_residual=mean_residual,
        s0_rot_deg=s0_rot_deg,
    )


# --------------------------------------------------------------------------- #
# Draw final overlay and build stats record
# --------------------------------------------------------------------------- #
def _draw_result(res: _S1Result, output_dir: Path, fallback_b: bool) -> dict[str, Any]:
    image = np.array(_PIL_Image.open(res.cache.mat_png).convert("RGB"))
    draw_overlay_v2(
        image, res.cache.all_anns, res.assignments, res.predicted,
        res.n_icp_iters_s1, res.rot_s1, res.trans_px,
        output_dir / f"{res.cache.stem}_overlay.png",
    )
    return {
        "stem":             res.cache.stem,
        "n_yolo":           len(res.cache.all_anns),
        "n_interior":       len(res.cache.interior_anns),
        "n_assigned":       len(res.assignments),
        "n_predicted":      len(res.predicted),
        "rot_deg_s0":       round(res.s0_rot_deg, 2),
        "rot_deg_s1":       round(res.rot_s1, 2),
        "trans_px":         round(res.trans_px, 1),
        "n_icp_iters_s1":   res.n_icp_iters_s1,
        "mean_residual_px": round(res.mean_residual, 1),
        "fallback_a":       res.fallback_a,
        "fallback_b":       fallback_b,
    }
