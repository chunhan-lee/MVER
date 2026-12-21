"""Post-hoc export: per-plot representative band/VI crop images with SAM2 mask overlay.

For each plot's representative (box, mask, capture) already computed by
ml_step56's `best_per_plot`, renders one PNG per requested band (percentile-
stretched grayscale) and per requested VI (viridis colormap), with the SAM2
canopy mask alpha-blended on top — for post-hoc QC of segmentation quality
per band/index without re-deriving anything beyond what Step 5/6 already
produced in memory.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.ml_canopy.ml_step56 import _crop_reflectance_bands
from pipeline.vi_calculation import compute_vi

logger = logging.getLogger(__name__)

_MASK_COLOR_BGR = (0, 200, 60)  # green, matches canopy_seg_check.py convention
_PAD_PX = 12


def _stretch_to_uint8(band: np.ndarray, pct: tuple[float, float] = (2, 98)) -> np.ndarray:
    valid = band[np.isfinite(band)]
    if valid.size == 0:
        return np.zeros(band.shape, dtype=np.uint8)
    lo, hi = np.percentile(valid, pct)
    if hi <= lo:
        hi = lo + 1e-6
    clipped = np.nan_to_num(np.clip((band - lo) / (hi - lo), 0, 1))
    return (clipped * 255).astype(np.uint8)


def _crop_with_pad(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    h, w = arr.shape[:2]
    cx1, cy1 = max(x1 - _PAD_PX, 0), max(y1 - _PAD_PX, 0)
    cx2, cy2 = min(x2 + _PAD_PX, w), min(y2 + _PAD_PX, h)
    return arr[cy1:cy2, cx1:cx2]


def _overlay_mask(image_bgr: np.ndarray, mask_crop: np.ndarray | None, alpha: float) -> np.ndarray:
    out = image_bgr.copy()
    if mask_crop is None or not mask_crop.any():
        return out
    color = np.array(_MASK_COLOR_BGR, dtype=np.float32)
    out[mask_crop] = (
        (1 - alpha) * out[mask_crop].astype(np.float32) + alpha * color
    ).clip(0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, _MASK_COLOR_BGR, 1)
    return out


def export_plot_crops(
    best_per_plot: dict[str, dict[str, Any]],
    reflectance_dict: dict[str, dict[str, np.ndarray]],
    cfg: dict[str, Any],
    bands: list[str],
    vi_names: list[str],
    alpha: float,
    out_dir: Path,
) -> None:
    """Write one PNG per plot x band and per plot x VI, SAM2 mask alpha-blended."""
    out_dir.mkdir(parents=True, exist_ok=True)
    refl_cache: dict[str, dict[str, np.ndarray]] = {}
    n_written = 0

    for plot_id, info in sorted(best_per_plot.items()):
        capture_idx = info["capture_idx"]
        if capture_idx not in reflectance_dict:
            continue
        if capture_idx not in refl_cache:
            refl_cache[capture_idx] = _crop_reflectance_bands(reflectance_dict[capture_idx], cfg)
        refl = refl_cache[capture_idx]
        box = info["box"]
        mask_crop = _crop_with_pad(info["mask"], box) if info["mask"] is not None else None

        for band in bands:
            if band not in refl:
                logger.warning("Plot %s: band '%s' not in reflectance dict, skipping", plot_id, band)
                continue
            gray = _stretch_to_uint8(_crop_with_pad(refl[band], box))
            composed = _overlay_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), mask_crop, alpha)
            cv2.imwrite(str(out_dir / f"plot_{plot_id}_{band}.png"), composed)
            n_written += 1

        if vi_names and not {"Green", "Red", "RedEdge", "NIR"} <= refl.keys():
            logger.warning("Plot %s: missing bands for VI computation, skipping VIs", plot_id)
            continue
        for vi_name in vi_names:
            try:
                vi_map = compute_vi(
                    vi_name,
                    green=_crop_with_pad(refl["Green"], box),
                    red=_crop_with_pad(refl["Red"], box),
                    red_edge=_crop_with_pad(refl["RedEdge"], box),
                    nir=_crop_with_pad(refl["NIR"], box),
                )
            except KeyError as exc:
                logger.warning("Plot %s: %s", plot_id, exc)
                continue
            colored = cv2.applyColorMap(_stretch_to_uint8(vi_map), cv2.COLORMAP_VIRIDIS)
            composed = _overlay_mask(colored, mask_crop, alpha)
            cv2.imwrite(str(out_dir / f"plot_{plot_id}_{vi_name}.png"), composed)
            n_written += 1

    logger.info("Plot crop export → %s (%d plots, %d images)", out_dir, len(best_per_plot), n_written)
