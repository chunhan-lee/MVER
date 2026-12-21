"""ML canopy parallel — Step 5/6: v5 YOLO-rotation + SAM2 box-prompt extraction.

Assignment flow (v5):
  Stage 0  YOLO + identity-ICP per capture
  Consensus  quality-weighted global (R, t)
  Stage 1  ICP from global init + Safety A
  Safety B  composite gate (residual > X AND ratio > Y)

Segmentation: SAM2 box-prompt (YOLO bbox if assigned, GPS-projected bbox otherwise)
  mask = SAM2(box) ∩ box_region

Reflectance extraction: SAM2 mask pixels → NDVI veg filter → per-band stats
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.canopy_segment.canopy_alignment import strategy4_image_lattice as strategy4
from pipeline.ml_canopy._yolo_v5_core import (
    _CaptureCache, _S1Result, _compute_mean_residual,
    RESIDUAL_IQR_FACTOR, PRED_ASSIGN_RATIO_GATE, MIN_EDGE_VISIBLE_RATIO,
)
from pipeline.ml_canopy._yolo_v5_pipeline import (
    _resolve_yolo_weights, _stage0_capture,
    _compute_global_consensus, _stage1_compute, _final_assignment,
)
from pipeline.ml_canopy._label_unwrap import repair_label_slips
from pipeline.ml_canopy.canopy_seg_check import (
    PlotSegResult, _run_sam2_box, _segment_capture,
    draw_seg_overlay, build_plot_matrix,
)
from pipeline.ml_canopy.gap_extract import extract_gap_fractions
from pipeline.ml_canopy.geometry_trace import write_geometry_trace
from pipeline.canopy_segment.canopy_alignment.strategy4_image_lattice import (
    _load_sam2_point_predictor,
)
from pipeline.plot_extraction import (
    PlotExtractionResult,
    build_output_b_representative,
    build_output_c_all_captures,
    build_output_d_weighted_average,
)
from pipeline.plot_extraction.extractor import _compute_ndvi, _create_vegetation_mask
from pipeline.vi_calculation import (
    PlotVIResult,
    aggregate_vi_stats,
    build_vi_output_b,
    build_vi_output_c,
    build_vi_output_d,
    compute_vi_for_plot_pixels,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MLCanopyArtifacts:
    assignment_df: pd.DataFrame
    assignments_csv: Path
    representatives_csv: Path
    summary_json: Path
    plot_matrix_png: Path
    overlay_sample_png: Path | None
    result_root: Path
    timing_summary: dict[str, float] = field(default_factory=dict)


def _normalize_capture_idx(value: Any) -> str:
    return strategy4._normalize_capture_idx(value)


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def _crop_reflectance_bands(
    reflectance_bands: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    crop_x, crop_y = strategy4._crop_offsets(cfg)
    cropped: dict[str, np.ndarray] = {}
    for band_name, arr in reflectance_bands.items():
        height, width = arr.shape[:2]
        x1 = max(width - crop_x, crop_x)
        y1 = max(height - crop_y, crop_y)
        cropped[band_name] = arr[crop_y:y1, crop_x:x1]
    return cropped


def _materialize_png(
    raw_dir: Path, capture_idx: str, image_path: Path,
    band_bounds: dict[str, tuple[float, float]] | None = None,
) -> Path:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if not image_path.exists():
        composite = strategy4.SAM_PREPARE.process_capture(raw_dir, capture_idx, band_bounds)
        if composite is None:
            raise RuntimeError(f"Failed to materialize composite for {capture_idx}")
        Image.fromarray(composite).save(image_path)
    return image_path


def _build_lookup(
    metadata_df: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> tuple[
    dict[str, str],
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    dict[tuple[str, str], tuple[float, float, float, float]],
]:
    uuid_by_capture = {
        _normalize_capture_idx(row["capture_idx"]): str(row["CaptureUUID"])
        for _, row in metadata_df.iterrows()
    }
    nadir_lookup: dict[tuple[str, str], float] = {}
    obs_angle_lookup: dict[tuple[str, str], float] = {}
    brdf_angle_lookup: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    for row in matches_df.itertuples():
        key = (str(row.plot_id), str(row.CaptureUUID))
        nadir_lookup[key] = float(row.nadir_distance_m)
        obs_angle_lookup[key] = float(row.view_zenith_deg)
        brdf_angle_lookup[key] = (
            float(getattr(row, "view_azimuth_deg", float("nan"))),
            float(getattr(row, "solar_zenith_deg", float("nan"))),
            float(getattr(row, "solar_azimuth_deg", float("nan"))),
            float(getattr(row, "relative_azimuth_deg", float("nan"))),
        )
    return uuid_by_capture, nadir_lookup, obs_angle_lookup, brdf_angle_lookup


def _run_v5_pipeline(
    metadata_df: pd.DataFrame,
    raw_dir: Path,
    cfg: dict[str, Any],
    plots_gdf: Any,
    yolo_model: Any,
    yolo_conf: float,
    yolo_imgsz: int,
    yolo_device: str,
    materialized_root: Path,
) -> tuple[list[_CaptureCache], list[_S1Result], list[bool]]:
    """Run full v5 pipeline: Stage0 → consensus → Stage1+SafetyA → SafetyB."""
    caches:  list[_CaptureCache]  = []
    s0_list: list[dict[str, Any]] = []

    for _, meta_row in metadata_df.iterrows():
        capture_idx = _normalize_capture_idx(meta_row["capture_idx"])
        stem    = f"{raw_dir.name}_{capture_idx}_nir_r_g"
        mat_png = materialized_root / f"{stem}.png"
        if not mat_png.exists():
            logger.warning("Missing materialized PNG: %s", mat_png.name)
            continue
        cache, s0 = _stage0_capture(
            mat_png, meta_row, cfg, plots_gdf, capture_idx, stem,
            yolo_model, yolo_conf, yolo_imgsz, yolo_device,
        )
        caches.append(cache)
        s0_list.append(s0)

    import numpy as np
    R_global, t_global = _compute_global_consensus(s0_list)
    global_rot   = float(np.degrees(np.arctan2(R_global[1, 0], R_global[0, 0])))
    global_trans = float(np.hypot(*t_global))
    logger.info("Global consensus: rot=%.2f°  |t|=%.0fpx", global_rot, global_trans)

    s1_results: list[_S1Result] = []
    for cache, s0 in zip(caches, s0_list):
        res = _stage1_compute(cache, R_global, t_global, s0["rot_deg"], global_rot)
        s1_results.append(res)

    # Safety B: composite residual + ratio gate
    valid_residuals = [r.mean_residual for r in s1_results if r.mean_residual > 0]
    fallback_b_flags: list[bool] = [False] * len(s1_results)
    if len(valid_residuals) >= 4:
        med    = float(np.median(valid_residuals))
        q75    = float(np.percentile(valid_residuals, 75))
        q25    = float(np.percentile(valid_residuals, 25))
        r_thresh = med + RESIDUAL_IQR_FACTOR * (q75 - q25)
        for i, res in enumerate(s1_results):
            ratio = len(res.predicted) / max(len(res.assignments), 1)
            if res.mean_residual > r_thresh and ratio > PRED_ASSIGN_RATIO_GATE:
                new_asgn, new_pred = _final_assignment(
                    res.cache.nodes, res.cache.all_anns,
                    R_global, t_global, res.cache.width, res.cache.height)
                logger.info("Safety B: %s → re-assign from global (R,t)",
                            res.cache.capture_idx)
                s1_results[i] = _S1Result(
                    cache=res.cache, R=R_global.copy(), t=t_global.copy(),
                    rot_s1=global_rot, trans_px=global_trans, n_icp_iters_s1=0,
                    fallback_a=res.fallback_a,
                    assignments=new_asgn, predicted=new_pred,
                    mean_residual=_compute_mean_residual(new_asgn),
                    s0_rot_deg=res.s0_rot_deg,
                )
                fallback_b_flags[i] = True
    if cfg["processing"].get("ml_label_unwrap", True):
        s1_results, fixed = repair_label_slips(s1_results, R_global, t_global)
        if fixed:
            logger.info("Label unwrap repaired %d capture(s): %s", len(fixed), ", ".join(fixed))
    return caches, s1_results, fallback_b_flags


def _write_analysis_summary(
    output_dir: Path,
    date_tag: str,
    n_matches: int,
    n_results: int,
    n_plots: int,
    artifacts: MLCanopyArtifacts,
) -> Path:
    md_path = output_dir / f"ml_canopy_analysis_{date_tag}.md"
    coverage = (n_results / n_matches * 100.0) if n_matches > 0 else 0.0
    represented = artifacts.assignment_df["plot_id"].nunique() if not artifacts.assignment_df.empty else 0
    lines = [
        f"# ML Canopy Parallel Analysis {date_tag}",
        "",
        "## Summary",
        f"- Method: YOLO-rotation v5 + SAM2 box-prompt",
        f"- Matched plot-capture pairs (Step 4): {n_matches}",
        f"- ML-extracted plot-capture pairs: {n_results}",
        f"- Extraction coverage: {coverage:.1f}%",
        f"- Plots with representative: {represented}/{n_plots}",
        "",
        "## Artifacts",
        f"- Assignments CSV: {artifacts.assignments_csv}",
        f"- Representatives CSV: {artifacts.representatives_csv}",
        f"- Plot matrix: {artifacts.plot_matrix_png}",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_ml_canopy_step_5_and_6(
    cfg: dict[str, Any],
    raw_dir: Path,
    metadata_df: pd.DataFrame,
    reflectance_dict: dict[str, dict[str, np.ndarray]],
    plots_gdf: Any,
    matches_df: pd.DataFrame,
    output_dir: Path,
    date_tag: str,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    list[PlotExtractionResult],
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    list[PlotVIResult],
    MLCanopyArtifacts,
    Path,
]:
    proc = cfg["processing"]
    vi_names        = cfg["output"].get("vegetation_indices", [])
    ndvi_threshold  = float(proc.get("ndvi_vegetation_threshold", 0.20))
    min_veg_cov     = float(proc.get("min_vegetation_coverage", 0.30))
    yolo_conf       = float(proc.get("ml_yolo_conf", strategy4.YOLO_CONF_THRESH))
    yolo_imgsz      = int(proc.get("ml_yolo_imgsz", strategy4.YOLO_IMGSZ))
    yolo_device     = str(proc.get("ml_yolo_device", strategy4._default_yolo_device()))
    yolo_weights    = _resolve_repo_path(proc.get(
        "ml_yolo_weights",
        "pipeline/05_ml_canopy/canopy_segment/yolo26/runs/detect/yolo26_new_full_aug/weights/best.pt"))
    sam2_cfg  = str(proc.get("ml_sam2_cfg", strategy4.DEFAULT_SAM2_POINT_CFG))
    sam2_base = _resolve_repo_path(proc.get("ml_sam2_base_checkpoint",
                                            str(strategy4.DEFAULT_SAM2_POINT_BASE)))
    # Vanilla SAM2 by default: under a box prompt the point-fine-tuned decoder
    # gains <= 0.003 IoU for YOLO-like boxes (valid/sam2_eval/). Set the key to
    # a decoder checkpoint to opt back in.
    sam2_ckpt_value = proc.get("ml_sam2_point_checkpoint")
    sam2_ckpt = _resolve_repo_path(sam2_ckpt_value) if sam2_ckpt_value else None

    # Gap-fraction extraction over the whole plot polygon (off by default; writes
    # results_gap_<date>.csv only and touches no other output). See gap_extract.py.
    gap_enabled = bool(proc.get("gap_extract_enabled", False))
    gap_params = {
        "ndvi_threshold": ndvi_threshold,
        "soft_soil": float(proc.get("gap_ndvi_soil", 0.15)),
        "soft_veg": float(proc.get("gap_ndvi_veg", 0.80)),
        "shade_frac": float(proc.get("gap_shade_frac", 0.50)),
        "sun_percentile": float(proc.get("gap_sun_percentile", 75.0)),
    }
    gap_rows: list[dict[str, Any]] = []

    ml_root           = output_dir / "ml_canopy_segment"
    materialized_root = ml_root / "materialized"
    overlay_root      = ml_root / "overlays"
    figure_root       = output_dir / "figures"
    for d in [ml_root, materialized_root, overlay_root, figure_root]:
        d.mkdir(parents=True, exist_ok=True)

    uuid_by_capture, nadir_lookup, obs_angle_lookup, brdf_angle_lookup = _build_lookup(
        metadata_df, matches_df,
    )

    # Load models. Log the resolved device: "cpu" here means SAM2 image
    # embedding runs on CPU (~5 s/image) — that, not window focus, is the main
    # slowness. Install a CUDA torch build (or set processing.ml_yolo_device) to
    # move it to GPU.
    logger.info("YOLO/SAM2 device: %s", yolo_device)
    logger.info("SAM2 mask decoder: %s", sam2_ckpt or "vanilla (sam2.1_hiera_tiny)")
    yolo_model     = strategy4._load_yolo_model(yolo_weights)
    sam2_predictor = strategy4._load_sam2_point_predictor(
        sam2_cfg=sam2_cfg,
        base_checkpoint=sam2_base,
        point_checkpoint=sam2_ckpt,
        device=yolo_device,
    )

    # Materialize PNGs — CPU/IO bound (TIF read + composite + PNG encode), GPU-idle
    # by design; cached, so re-runs skip it. Parallel: cv2/PIL release the GIL, so
    # threads scale across cores instead of stalling on one.
    # ponytail: process_capture is per-capture pure; drop to serial if it ever
    # shares mutable state.
    materialize_started = time.perf_counter()
    logger.info("Materializing NIR-R-G PNGs …")
    mat_tasks = [
        (capture_idx, materialized_root
         / f"{raw_dir.name}_{capture_idx}_nir_r_g.png")
        for capture_idx in (
            _normalize_capture_idx(r["capture_idx"]) for _, r in metadata_df.iterrows())
        if capture_idx in reflectance_dict
    ]
    # stretch_to_uint8's default percentile-stretches each capture's own
    # histogram independently, so the false-colour composite's overall colour
    # cast drifts capture to capture (some come out noticeably redder than
    # their neighbours) even though the underlying scene is similar. A shared
    # reference stretch — sampled from a handful of captures that actually
    # need (re-)materializing — keeps the whole flight visually consistent.
    to_materialize = [t for t in mat_tasks if not t[1].exists()]
    band_bounds = None
    if to_materialize:
        sample_ids = [t[0] for t in
                     to_materialize[::max(1, len(to_materialize) // 5)][:5]]
        band_bounds = strategy4.SAM_PREPARE.compute_reference_band_bounds(raw_dir, sample_ids)
    with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as ex:
        list(ex.map(lambda t: _materialize_png(raw_dir, t[0], t[1], band_bounds), mat_tasks))
    # Always report the cache state: a run that skipped materialize is not
    # comparable against one that did (CLAUDE.md has this trap recorded).
    materialize_s = time.perf_counter() - materialize_started
    logger.info("Materialize: %.1fs (%d of %d captures actually written, %d cache hits)",
                materialize_s, len(to_materialize),
                len(mat_tasks), len(mat_tasks) - len(to_materialize))

    # v5 pipeline: Stage0 → consensus → Stage1+SafetyA → SafetyB
    logger.info("Running v5 YOLO-rotation pipeline …")
    v5_started = time.perf_counter()
    _, s1_results, _ = _run_v5_pipeline(
        metadata_df, raw_dir, cfg, plots_gdf,
        yolo_model, yolo_conf, yolo_imgsz, yolo_device,
        materialized_root,
    )
    v5_assignment_s = time.perf_counter() - v5_started
    logger.info("v5 assignment (YOLO + ICP): %.1fs", v5_assignment_s)

    # Assignment quality, per capture. `score` is 1 - (elliptical grid radius),
    # so 1.0 is dead-centre on the node and 0.0 sits exactly on the gate: a low
    # score_p10 means a whole capture's matches are hugging the gate and are one
    # small projection error away from landing on the neighbouring row/col.
    # This is the metric to watch after any change to the fit or the gate —
    # off-by-one is not visible in mean residual alone.
    quality_rows = []
    for s1 in s1_results:
        scores = np.array([sc for _, _, sc in s1.assignments], dtype=float)
        quality_rows.append({
            "capture_idx":      s1.cache.capture_idx,
            "n_yolo":           len(s1.cache.all_anns),
            "n_assigned":       len(s1.assignments),
            "n_predicted":      len(s1.predicted),
            "rot_deg":          round(s1.rot_s1, 2),
            "scale":            round(float(np.hypot(s1.R[0, 0], s1.R[1, 0])), 4),
            "trans_px":         round(s1.trans_px, 1),
            "mean_residual_px": round(s1.mean_residual, 2),
            "score_min":        round(float(scores.min()), 3) if scores.size else np.nan,
            "score_p10":        round(float(np.percentile(scores, 10)), 3) if scores.size else np.nan,
            "score_median":     round(float(np.median(scores)), 3) if scores.size else np.nan,
            "n_low_visibility": sum(1 for _, p, _ in s1.assignments
                                    if p.visible_ratio < MIN_EDGE_VISIBLE_RATIO),
        })
    quality_df = pd.DataFrame(quality_rows)
    quality_df.to_csv(ml_root / "assignment_quality.csv", index=False)
    if not quality_df.empty:
        logger.info(
            "Assignment quality: scale median=%.4f; score p10 median=%.2f min=%.2f; "
            "residual median=%.1fpx; %d low-visibility matches",
            quality_df.scale.median(), quality_df.score_p10.median(),
            quality_df.score_min.min(), quality_df.mean_residual_px.median(),
            int(quality_df.n_low_visibility.sum()),
        )

    # SAM2 segmentation + reflectance extraction
    all_assignment_rows:   list[dict[str, Any]] = []
    all_extraction_results: list[PlotExtractionResult] = []
    all_vi_results:         list[PlotVIResult]          = []
    best_per_plot: dict[str, dict[str, Any]] = {}
    obs_count:     dict[str, int]            = {}

    seg_total = sum(
        1 for s1 in s1_results
        if uuid_by_capture.get(s1.cache.capture_idx) is not None
        and s1.cache.capture_idx in reflectance_dict)
    seg_done = 0
    sam2_inference_durations_s: list[float] = []
    segment_capture_durations_s: list[float] = []
    overlay_durations_s: list[float] = []
    # Per-capture timing breakdown -> timing.csv. Wall-clock stamps use the same
    # HH:MM:SS.mmm format as ui_stream.log so a run can be aligned against an
    # external sampler (_archived/perf_probes/core_watch.ps1) after the fact.
    timing_rows: list[dict[str, Any]] = []

    for s1 in s1_results:
        capture_idx  = s1.cache.capture_idx
        capture_uuid = uuid_by_capture.get(capture_idx)
        if capture_uuid is None or capture_idx not in reflectance_dict:
            continue

        capture_started = time.perf_counter()
        _tw = time.time()
        capture_wall = (f"{time.strftime('%H:%M:%S', time.localtime(_tw))}"
                        f".{int(_tw % 1 * 1000):03d}")
        segmentation_timing: dict[str, float] = {}
        segs = _segment_capture(s1.cache, s1, sam2_predictor, segmentation_timing)
        sam2_inference_durations_s.append(segmentation_timing["sam2_inference_s"])
        segment_capture_durations_s.append(segmentation_timing["segment_capture_s"])
        seg_done += 1
        if seg_done % 10 == 0 or seg_done == seg_total:
            recent_sam2 = sam2_inference_durations_s[-10:]
            recent_capture = segment_capture_durations_s[-10:]
            logger.info(
                "SAM2 segmentation: %d/%d captures (last %d mean: inference=%.2fs, total=%.2fs)",
                seg_done, seg_total, len(recent_sam2),
                float(np.mean(recent_sam2)), float(np.mean(recent_capture)),
            )
        overlay_started = time.perf_counter()
        draw_seg_overlay(s1, segs, overlay_root / f"{s1.cache.stem}_overlay.png")
        overlay_durations_s.append(time.perf_counter() - overlay_started)

        crop_started = time.perf_counter()
        refl_cropped   = _crop_reflectance_bands(reflectance_dict[capture_idx], cfg)
        image_h, image_w = next(iter(refl_cropped.values())).shape
        crop_s = time.perf_counter() - crop_started

        extract_started = time.perf_counter()
        for seg in segs:
            pid          = seg.plot_id
            obs_angle    = obs_angle_lookup.get((pid, capture_uuid), 0.0)
            nadir_dist_m = nadir_lookup.get((pid, capture_uuid))
            view_azimuth, solar_zenith, solar_azimuth, relative_azimuth = (
                brdf_angle_lookup.get(
                    (pid, capture_uuid),
                    (float("nan"), float("nan"), float("nan"), float("nan")),
                )
            )

            obs_count[pid] = obs_count.get(pid, 0) + 1
            prev = best_per_plot.get(pid)
            better = (prev is None
                      or (seg.is_yolo and not prev["is_yolo"])
                      or (seg.is_yolo == prev["is_yolo"]
                          and seg.nadir_px < prev["nadir_px"]))
            if better:
                best_per_plot[pid] = {
                    "capture_idx": capture_idx,
                    "mat_png":     s1.cache.mat_png,
                    "box":         seg.box,
                    "mask":        seg.mask,
                    "is_yolo":     seg.is_yolo,
                    "nadir_px":    seg.nadir_px,
                }

            has_mask = seg.mask is not None and seg.mask.any()
            all_assignment_rows.append({
                "capture_idx": capture_idx,
                "capture_uuid": capture_uuid,
                "plot_id": pid,
                "is_yolo": seg.is_yolo,
                "obs_angle_deg": obs_angle,
                "nadir_distance_m": nadir_dist_m,
                "has_mask": has_mask,
                "visible_ratio": round(seg.visible_ratio, 4),
                # Kept, not dropped: an edge sliver's reflectance is thin, not
                # wrong, and each plot has 6-14 captures to outvote it. What
                # must never happen is its canopy being credited to a neighbour.
                "low_visibility": seg.visible_ratio < MIN_EDGE_VISIBLE_RATIO,
            })

            if gap_enabled and seg.polygon_px is not None:
                gap_rows.append({
                    "plot_id": pid, "capture_uuid": capture_uuid,
                    "is_yolo": seg.is_yolo,
                    "visible_ratio": round(seg.visible_ratio, 4),
                    "view_zenith_deg": float(obs_angle),
                    "view_azimuth_deg": view_azimuth,
                    "solar_zenith_deg": solar_zenith,
                    "solar_azimuth_deg": solar_azimuth,
                    "relative_azimuth_deg": relative_azimuth,
                    **extract_gap_fractions(seg.polygon_px, refl_cropped, **gap_params),
                })

            if not has_mask:
                continue

            mask_2d     = seg.mask                          # bool H×W
            band_pixels = {b: arr[mask_2d] for b, arr in refl_cropped.items()}
            valid_mask  = np.ones(mask_2d.sum(), dtype=bool)
            for pix in band_pixels.values():
                valid_mask &= ~np.isnan(pix)

            if "NIR" in band_pixels and "Red" in band_pixels:
                ndvi_pix = _compute_ndvi(band_pixels["NIR"], band_pixels["Red"])
                veg_mask = valid_mask & _create_vegetation_mask(ndvi_pix, ndvi_threshold)
            else:
                veg_mask = valid_mask

            n_total = int(mask_2d.sum())
            n_veg   = int(np.count_nonzero(veg_mask))
            veg_cov = n_veg / n_total if n_total > 0 else 0.0

            band_means: dict[str, float] = {}
            band_stds:  dict[str, float] = {}
            band_meds:  dict[str, float] = {}
            for band, pix in band_pixels.items():
                sel = pix[veg_mask]
                if sel.size == 0:
                    band_means[band] = band_stds[band] = band_meds[band] = np.nan
                else:
                    band_means[band] = float(np.nanmean(sel))
                    band_stds[band]  = float(np.nanstd(sel))
                    band_meds[band]  = float(np.nanmedian(sel))

            x1, y1, x2, y2 = seg.box
            extraction_result = PlotExtractionResult(
                plot_id=pid,
                capture_uuid=capture_uuid,
                view_zenith_deg=float(obs_angle),
                view_azimuth_deg=view_azimuth,
                solar_zenith_deg=solar_zenith,
                solar_azimuth_deg=solar_azimuth,
                relative_azimuth_deg=relative_azimuth,
                band_means=band_means,
                band_stds=band_stds,
                band_medians=band_meds,
                n_total_pixels=n_total,
                n_vegetation_pixels=n_veg,
                vegetation_coverage=veg_cov,
                crop_bbox=(y1, y2, x1, x2),
                refine_meta={"ml_canopy": {"source": "yolo_v5_sam2_box",
                                           "is_yolo": seg.is_yolo}},
            )
            all_extraction_results.append(extraction_result)

            vi_arrays = compute_vi_for_plot_pixels(
                band_pixels=band_pixels, vi_names=vi_names, vegetation_mask=veg_mask)
            vi_result = aggregate_vi_stats(
                vi_arrays=vi_arrays, band_pixels=band_pixels,
                vegetation_mask=veg_mask, plot_id=pid,
                capture_uuid=capture_uuid, view_zenith_deg=float(obs_angle),
                view_azimuth_deg=view_azimuth, solar_zenith_deg=solar_zenith,
                solar_azimuth_deg=solar_azimuth, relative_azimuth_deg=relative_azimuth)
            all_vi_results.append(vi_result)

        timing_rows.append({
            "capture_idx":     capture_idx,
            "t_start":         capture_wall,
            "n_boxes":         len(segs),
            "n_yolo":          len(s1.assignments),
            "n_predicted":     len(s1.predicted),
            "png_load_s":      round(segmentation_timing["png_load_s"], 4),
            "sam2_encode_s":   round(segmentation_timing["sam2_encode_s"], 4),
            "sam2_decode_s":   round(segmentation_timing["sam2_decode_s"], 4),
            "overlay_s":       round(overlay_durations_s[-1], 4),
            "refl_crop_s":     round(crop_s, 4),
            "extract_vi_s":    round(time.perf_counter() - extract_started, 4),
            "capture_total_s": round(time.perf_counter() - capture_started, 4),
        })

    if gap_rows:
        gap_csv = output_dir / f"results_gap_{date_tag}.csv"
        pd.DataFrame(gap_rows).to_csv(gap_csv, index=False)
        logger.info("Gap fractions: %d plot-captures -> %s", len(gap_rows), gap_csv)

    if timing_rows:
        timing_csv = ml_root / "timing.csv"
        pd.DataFrame(timing_rows).to_csv(timing_csv, index=False)
        logger.info("Per-capture timing → %s", timing_csv)

    if sam2_inference_durations_s:
        timing_summary = {
            "sam2_inference_median_s": float(np.median(sam2_inference_durations_s)),
            "sam2_inference_p95_s": float(np.percentile(sam2_inference_durations_s, 95)),
            "segment_capture_median_s": float(np.median(segment_capture_durations_s)),
            "segment_capture_p95_s": float(np.percentile(segment_capture_durations_s, 95)),
            "overlay_generation_median_s": float(np.median(overlay_durations_s)),
            "overlay_generation_p95_s": float(np.percentile(overlay_durations_s, 95)),
        }
        logger.info(
            "ML per-capture timing: SAM2 inference median=%.2fs p95=%.2fs; "
            "segment capture median=%.2fs p95=%.2fs; overlay median=%.2fs p95=%.2fs",
            float(np.median(sam2_inference_durations_s)),
            float(np.percentile(sam2_inference_durations_s, 95)),
            float(np.median(segment_capture_durations_s)),
            float(np.percentile(segment_capture_durations_s, 95)),
            float(np.median(overlay_durations_s)),
            float(np.percentile(overlay_durations_s, 95)),
        )
    else:
        timing_summary = {}

    # Step 5 phases that sit outside the per-capture loop, and the loop's column
    # sums, so the per-capture rows plus these account for the whole step.
    timing_summary.update({
        "materialize_s": float(materialize_s),
        "v5_assignment_s": float(v5_assignment_s),
    })
    if timing_rows:
        timing_df = pd.DataFrame(timing_rows)
        for col in ("png_load_s", "sam2_encode_s", "sam2_decode_s", "overlay_s",
                    "refl_crop_s", "extract_vi_s", "capture_total_s"):
            timing_summary[f"sum_{col}"] = float(timing_df[col].sum())

    # Post-hoc plot crop export (representative band/VI PNGs, SAM2 mask overlay)
    if proc.get("export_plot_crops", False):
        from pipeline.ml_canopy.plot_crop_export import export_plot_crops
        export_plot_crops(
            best_per_plot=best_per_plot,
            reflectance_dict=reflectance_dict,
            cfg=cfg,
            bands=proc.get("export_plot_crops_bands", ["NIR", "Red", "RedEdge", "Green"]),
            vi_names=proc.get("export_plot_crops_vis", []),
            alpha=float(proc.get("export_plot_crops_alpha", 0.40)),
            out_dir=ml_root / "plot_crops",
        )

    # Build output DataFrames
    extracted_pairs = {(r.plot_id, r.capture_uuid) for r in all_extraction_results}
    assignment_rows:    list[dict[str, Any]] = []
    representative_rows: list[dict[str, Any]] = []
    for pid, info in sorted(best_per_plot.items()):
        uuid = uuid_by_capture.get(info["capture_idx"])
        if uuid is None or (pid, uuid) not in extracted_pairs:
            continue
        assignment_rows.append({"plot_id": pid, "representative_capture_uuid": uuid})
        representative_rows.append({
            "plot_id": pid,
            "capture_idx": info["capture_idx"],
            "is_yolo": info["is_yolo"],
            "nadir_px": info["nadir_px"],
            "obs_count": obs_count.get(pid, 0),
        })

    ml_assignment_df  = pd.DataFrame(assignment_rows)
    assignments_csv   = ml_root / "v5_assignments.csv"
    representatives_csv = ml_root / "v5_representatives.csv"
    pd.DataFrame(all_assignment_rows).to_csv(assignments_csv, index=False)
    pd.DataFrame(representative_rows).to_csv(representatives_csv, index=False)

    # Before/after geometry, for attributing any disagreement with an SfM
    # back-projection to geometry rather than radiometry.
    write_geometry_trace(s1_results, ml_root / "v5_geometry_trace.csv")

    # Plot matrix
    plot_matrix_png = ml_root / "plot_matrix.png"
    matrix_started = time.perf_counter()
    build_plot_matrix(plots_gdf, best_per_plot, obs_count, plot_matrix_png, date_tag)
    timing_summary["plot_matrix_s"] = float(time.perf_counter() - matrix_started)
    logger.info("Plot matrix build: %.1fs", timing_summary["plot_matrix_s"])
    shutil.copy2(plot_matrix_png, figure_root / "plot_matrix.png")

    # Sample overlay
    overlay_sample = next(iter(sorted(overlay_root.glob("*_overlay.png"))), None)
    if overlay_sample is not None:
        shutil.copy2(overlay_sample, figure_root / "overlay_plot.png")

    # Summary JSON
    summary_json = ml_root / "v5_summary.json"
    summary_json.write_text(json.dumps({
        "source_date": raw_dir.name,
        "method": "yolo_v5_sam2_box",
        "n_captures": len(s1_results),
        "n_extraction_results": len(all_extraction_results),
        "n_representative_plots": len(ml_assignment_df),
    }, indent=2), encoding="utf-8")

    artifacts = MLCanopyArtifacts(
        assignment_df=ml_assignment_df,
        assignments_csv=assignments_csv,
        representatives_csv=representatives_csv,
        summary_json=summary_json,
        plot_matrix_png=plot_matrix_png,
        overlay_sample_png=overlay_sample,
        result_root=ml_root,
        timing_summary=timing_summary,
    )

    refl_b = build_output_b_representative(all_extraction_results, ml_assignment_df)
    refl_c = build_output_c_all_captures(all_extraction_results)
    refl_d = build_output_d_weighted_average(all_extraction_results)
    vi_b   = build_vi_output_b(all_vi_results, ml_assignment_df)
    vi_c   = build_vi_output_c(all_vi_results)
    vi_d   = build_vi_output_d(all_vi_results, vi_names=vi_names)

    analysis_md = _write_analysis_summary(
        output_dir=output_dir, date_tag=date_tag,
        n_matches=len(matches_df), n_results=len(all_extraction_results),
        n_plots=len(plots_gdf), artifacts=artifacts,
    )

    logger.info(
        "ML Step 5+6 complete: refl C=%d  VI C=%d  representatives=%d",
        len(refl_c), len(vi_c), len(ml_assignment_df),
    )
    return (refl_b, refl_c, refl_d, all_extraction_results,
            vi_b, vi_c, vi_d, all_vi_results, artifacts, analysis_md)
