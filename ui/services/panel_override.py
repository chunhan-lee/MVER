"""Per-date calibration-panel override: which capture, its boxes, persistence."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from ui.state import PanelOverride, PanelPolygon

logger = logging.getLogger(__name__)

_FILENAME = "panel_override.json"


def _path(date: str, results_root: Path, output_dir: Path | None = None) -> Path:
    return (output_dir or (results_root / date)) / _FILENAME


def save_override(
    override: PanelOverride,
    results_root: Path,
    output_dir: Path | None = None,
) -> Path:
    """Write the per-date override side-car; returns its path."""
    path = _path(override.date, results_root, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(override), indent=2), encoding="utf-8")
    logger.info("Saved panel override → %s", path)
    return path


def load_override(
    date: str,
    results_root: Path,
    output_dir: Path | None = None,
) -> PanelOverride | None:
    """Read the per-date override, or None if absent or from the old schema.

    Boxes are drawn on one specific photo, so an override is only meaningful
    alongside the `capture_key` naming that photo. Files written before
    capture selection existed carry only `polygons_before`/`polygons_after`
    and no way to tell which capture they belonged to — a date can now hold
    eight candidates, so attaching them to a guess would silently calibrate
    against boxes drawn on a different image. Those are discarded and
    re-detected instead.
    """
    path = _path(date, results_root, output_dir)
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "capture_key" not in raw:
        logger.warning(
            "Discarding pre-capture-selection panel override at %s "
            "(no capture_key — cannot tell which photo its boxes belong to). "
            "Panel will be re-detected.", path,
        )
        return None
    return PanelOverride(
        date=raw["date"],
        capture_key=raw["capture_key"],
        linked=raw.get("linked", False),
        polygons=raw.get("polygons", {}),
    )


def clear_override(
    date: str,
    results_root: Path,
    output_dir: Path | None = None,
) -> None:
    """Delete the override side-car (revert to auto-detection)."""
    _path(date, results_root, output_dir).unlink(missing_ok=True)


def polygons_to_mask(polygon: PanelPolygon, shape: tuple[int, int]) -> np.ndarray:
    """Rasterize a (col, row) polygon to a bool mask (matches detect_panel_region)."""
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.array(polygon.vertices, dtype=np.int32).reshape((-1, 1, 2))  # (col, row)
    cv2.fillPoly(mask, [pts], color=1)
    return mask.astype(bool)
