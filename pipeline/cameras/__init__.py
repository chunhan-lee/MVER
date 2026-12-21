"""Camera backends: which camera took a raw-image folder, and who handles its Step 1 and Step 2.

MVER was developed on the DJI Mavic 3 Multispectral (M3M).  The M3M path is the core of the
pipeline and is not routed through a backend.  A second camera (MicaSense Altum-PT) is handled by
``pipeline.cameras.micasense_altum``, which supplies the four things that differ:

* Step 1, the metadata table (one row per capture, DJI-style columns);
* Step 2, the reflectance of every capture (the radiometric model and the band alignment);
* the band composite the plot detector is run on;
* the flight height, which has no record in the Altum files.

Everything from Step 3 on is shared.  The camera of a folder is read from its file names and
confirmed by the EXIF Make of the first image, or set with ``sensor.camera`` in the config
(``auto``, ``dji_m3m`` or ``micasense_altum``) or ``--camera``.
"""
from __future__ import annotations

import importlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

__all__ = ["CAMERAS", "Camera", "CameraDetectionError", "DEFAULT_BANDS", "DJI_M3M", "MICASENSE_ALTUM",
           "active_backend", "active_camera", "apply_band_order", "camera_for", "detect_camera", "set_active"]

logger = logging.getLogger(__name__)

DEFAULT_BANDS = ["Green", "Red", "RedEdge", "NIR"]
_BAND_ORDER_MODULES = ("pipeline.vi_calculation.aggregator", "pipeline.output.assembler")


@dataclass(frozen=True)
class Camera:
    """One supported camera. ``module`` is None for the M3M, which the core handles itself."""

    name: str
    label: str
    make: str           # as written in the EXIF Make tag
    module: str | None  # backend with step1, step2, aligned_bands, prepare, finish


DJI_M3M = Camera("dji_m3m", "DJI Mavic 3 Multispectral", "DJI", None)
MICASENSE_ALTUM = Camera("micasense_altum", "MicaSense Altum-PT", "MicaSense",
                         "pipeline.cameras.micasense_altum")
CAMERAS: dict[str, Camera] = {c.name: c for c in (DJI_M3M, MICASENSE_ALTUM)}

_DJI_FILE = re.compile(r"^DJI_.*_MS_(G|R|RE|NIR)\.tif$", re.IGNORECASE)
_ALTUM_FILE = re.compile(r"^IMG_\d{4}_\d\.tif$", re.IGNORECASE)

_active: Camera = DJI_M3M


class CameraDetectionError(RuntimeError):
    """The folder holds files of two cameras, or the EXIF Make contradicts the file names."""


def _first_match(files: list[Path], pattern: re.Pattern[str]) -> Path | None:
    return next((p for p in files if pattern.match(p.name)), None)


def _exif_make(path: Path) -> str | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            make = im.getexif().get(271)
        return str(make).strip() if make else None
    except Exception:  # an unreadable header decides nothing, the file names stay
        return None


def detect_camera(raw_dir: Path) -> Camera | None:
    """The camera of a raw-image folder, or None when it holds no recognisable image.

    The M3M writes ``DJI_<time>_<n>_MS_<band>.TIF`` into the folder itself, the Altum-PT
    ``IMG_<n>_<band>.tif`` into the folder or its card sub-folders (``000``, ``001``).
    The EXIF Make of the first image of the guessed camera must agree.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return None
    top = sorted(p for p in raw_dir.iterdir() if p.is_file())
    sub = sorted(p for d in raw_dir.iterdir() if d.is_dir() and d.name != "refl_panel"
                 for p in d.iterdir() if p.is_file())
    dji = _first_match(top, _DJI_FILE)
    altum = _first_match(top + sub, _ALTUM_FILE)
    if dji and altum:
        raise CameraDetectionError(
            f"{raw_dir} holds DJI M3M images ({dji.name}) and MicaSense images ({altum.name}). "
            "Put each camera's flight in its own folder, or set sensor.camera / --camera.")
    found = {DJI_M3M: dji, MICASENSE_ALTUM: altum}
    for camera, sample in found.items():
        if sample is None:
            continue
        make = _exif_make(sample)
        if make and camera.make.lower() not in make.lower():
            raise CameraDetectionError(
                f"{sample.name} is named like a {camera.label} image, but its EXIF Make is '{make}'. "
                "Set sensor.camera / --camera to say which camera it is.")
        return camera
    return None


def camera_for(cfg: dict[str, Any], raw_dir: Path) -> Camera:
    """The camera to use for ``raw_dir``: ``sensor.camera`` when set, else detected, else the M3M."""
    wanted = str(cfg.get("sensor", {}).get("camera", "auto") or "auto").lower()
    if wanted != "auto":
        if wanted not in CAMERAS:
            raise CameraDetectionError(f"sensor.camera '{wanted}' is not one of auto, {', '.join(CAMERAS)}")
        return CAMERAS[wanted]
    return detect_camera(raw_dir) or DJI_M3M


def set_active(camera: Camera) -> None:
    """Remember the camera of the date being processed (read by the band-composite hook)."""
    global _active
    _active = camera
    apply_band_order(None)   # a backend that adds bands sets them again in its Step 2


def active_camera() -> Camera:
    """The camera of the date being processed (the M3M until a run sets another)."""
    return _active


def active_backend() -> ModuleType | None:
    """The backend module of the active camera, None for the M3M."""
    return importlib.import_module(_active.module) if _active.module else None


def apply_band_order(bands: list[str] | None) -> None:
    """Set the band columns of the output tables (in place, the modules keep their list objects)."""
    for name in _BAND_ORDER_MODULES:
        order = importlib.import_module(name)._BAND_ORDER
        order[:] = list(DEFAULT_BANDS if bands is None else bands)
