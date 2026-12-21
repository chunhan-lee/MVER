"""Per-image overlay rendering for the baseline pipeline.

Draws the final canopy-locked plot polygons + plot IDs onto a false-colour
NIR-Red-Green render of each capture. Output mirrors the parallel ML branch's
``_draw_overlay`` style and is intended for visual verification of the
geometry assignment per image.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["draw_capture_overlay"]


def _stretch_band(band: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    finite = band[np.isfinite(band)]
    if finite.size == 0:
        return np.zeros_like(band, dtype=np.uint8)
    lo = float(np.percentile(finite, p_low))
    hi = float(np.percentile(finite, p_high))
    if hi <= lo:
        return np.zeros_like(band, dtype=np.uint8)
    norm = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    norm = np.where(np.isfinite(norm), norm, 0.0)
    return (norm * 255).astype(np.uint8)


def _false_colour_uint8(refl_bands: dict[str, np.ndarray]) -> np.ndarray:
    """Compose an 8-bit NIR-Red-Green false-colour image."""
    nir = refl_bands.get("NIR")
    red = refl_bands.get("Red")
    green = refl_bands.get("Green")
    if nir is None or red is None or green is None:
        h, w = next(iter(refl_bands.values())).shape
        return np.zeros((h, w, 3), dtype=np.uint8)
    r = _stretch_band(nir)
    g = _stretch_band(red)
    b = _stretch_band(green)
    return np.dstack([r, g, b])


def draw_capture_overlay(
    capture_label: str,
    refl_bands: dict[str, np.ndarray],
    plot_polygons_px: Sequence[tuple[str, np.ndarray]],
    output_path: Path,
    line_thickness: int = 2,
    line_colour_bgr: tuple[int, int, int] = (0, 255, 255),
    label_colour_bgr: tuple[int, int, int] = (255, 255, 255),
) -> Path:
    """Render a per-image overlay PNG with all matched plot polygons + IDs.

    Parameters
    ----------
    capture_label
        Header text drawn at the top-left (capture index or filename).
    refl_bands
        Calibrated reflectance ``{band_name: (H, W) float32}`` used to build
        the NIR-Red-Green background.
    plot_polygons_px
        Sequence of ``(plot_id, polygon_px)`` pairs. ``polygon_px`` is an
        ``(N, 2)`` array of ``(col, row)`` pixel coordinates -- the final
        canopy-locked polygon for that plot in this capture.
    output_path
        PNG destination.

    Returns
    -------
    Path
        ``output_path`` on success.
    """
    rgb = _false_colour_uint8(refl_bands)
    h, w = rgb.shape[:2]
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()

    for plot_id, polygon_px in plot_polygons_px:
        if polygon_px is None or len(polygon_px) < 3:
            continue
        valid = polygon_px[~np.isnan(polygon_px).any(axis=1)]
        if len(valid) < 3:
            continue
        pts = valid.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], isClosed=True, color=line_colour_bgr,
                      thickness=line_thickness, lineType=cv2.LINE_AA)
        centroid = valid.mean(axis=0)
        cx, cy = int(centroid[0]), int(centroid[1])
        cx = max(5, min(w - 5, cx))
        cy = max(5, min(h - 5, cy))
        cv2.putText(canvas, str(plot_id), (cx + 4, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, str(plot_id), (cx + 4, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_colour_bgr, 1, cv2.LINE_AA)

    header = f"{capture_label}  ({len(plot_polygons_px)} plots)"
    cv2.putText(canvas, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_path = output_path
    encode_params: list[int] = []
    if output_path.suffix.lower() == ".png":
        # Default to JPG to keep disk footprint manageable for many captures.
        write_path = output_path.with_suffix(".jpg")
    if write_path.suffix.lower() in {".jpg", ".jpeg"}:
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 85]
    cv2.imwrite(str(write_path), canvas, encode_params)
    return write_path
