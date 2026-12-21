"""MicaSense Altum-PT captures: file grouping and per-image metadata.

One capture is the files ``IMG_<n>_<band>.tif`` of the same ``<n>`` in one folder
(``000``, ``001`` ... on the card): 1 Blue, 2 Green, 3 Red, 4 NIR, 5 Red edge, 6 Pan,
7 LWIR.  1-5 are required, Pan is read when present, LWIR (temperature) is not read.  The card folders restart ``<n>`` at 0, so the capture id is the number
``<folder><n>`` written with at least 4 digits (``0012``, ``10005``): the form the DJI-era
code (``_capture_index``) expects.

Everything comes from the file itself: GPS from EXIF, the rest from the Pix4D/MicaSense
XMP packet (TIFF tag 700) and the EXIF exposure.  Nothing here is DJI specific.
"""
from __future__ import annotations

import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["BAND_FILE", "PIXEL_UM", "list_captures", "read_band", "read_capture", "tilt_deg"]

BAND_FILE = {"Blue": 1, "Green": 2, "Red": 3, "NIR": 4, "RedEdge": 5, "Pan": 6}
_REQUIRED = BAND_FILE.keys() - {"Pan"}
PIXEL_UM = 3.45   # 1 / EXIF FocalPlaneXResolution (289.855 px/mm)
_NAME = re.compile(r"IMG_(\d{4})_(\d)\.tif$", re.IGNORECASE)


def list_captures(raw_dir: Path) -> dict[str, dict[str, Path]]:
    """``{capture_id: {band_name: path}}``, in flight order, complete captures only."""
    by_file = {n: b for b, n in BAND_FILE.items()}
    found: dict[str, dict[str, Path]] = {}
    for path in sorted(Path(raw_dir).glob("*/IMG_*_?.tif")) + sorted(Path(raw_dir).glob("IMG_*_?.tif")):
        m = _NAME.search(path.name)
        if not m or int(m.group(2)) not in by_file:
            continue
        folder = path.parent.name if path.parent != Path(raw_dir) else ""
        found.setdefault(f"{int(folder + m.group(1)):04d}", {})[by_file[int(m.group(2))]] = path
    return {k: v for k, v in sorted(found.items()) if _REQUIRED <= v.keys()}


def _xmp(path: Path) -> tuple[str, Any]:
    from PIL import Image

    with Image.open(path) as im:
        packet = im.tag_v2[700]
        packet = packet[0] if isinstance(packet, tuple) else packet
        text = packet if isinstance(packet, str) else packet.decode("utf-8", "replace")
        return text, (im.tag_v2.get(50714), im.getexif().get_ifd(0x8769), im.getexif().get_ifd(0x8825), im.size)


def _tag(text: str, name: str) -> str | None:
    m = re.search(rf"<[A-Za-z0-9]+:{name}>([^<]*)</", text)
    return m.group(1).strip() if m else None


def _seq(text: str, name: str) -> list[str]:
    m = re.search(rf"<[A-Za-z0-9]+:{name}>(.*?)</[A-Za-z0-9]+:{name}>", text, re.S)
    return re.findall(r"<rdf:li>([^<]*)</rdf:li>", m.group(1)) if m else []


def _dms(v: Any, ref: Any = None) -> float:
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


@lru_cache(maxsize=4096)
def read_band(path: Path) -> dict[str, Any]:
    """Radiometric, camera and DLS values of one band image."""
    text, (black, exif, gps, size) = _xmp(Path(path))
    f = lambda n: float(_tag(text, n))   # noqa: E731
    pp = [float(v) for v in _tag(text, "PrincipalPoint").split(",")]
    names = _seq(text, "VignettingPolynomial2DName")[0].split(",")
    return {
        "band": _tag(text, "BandName"), "wavelength": f("CentralWavelength"), "fwhm": f("WavelengthFWHM"),
        "width": int(size[0]), "height": int(size[1]),
        "focal_mm": f("PerspectiveFocalLength"), "pp_mm": pp,
        "dist": [float(v) for v in _seq(text, "PerspectiveDistortion")],   # k1 k2 k3 p1 p2
        "vig_exp": [(int(names[i]), int(names[i + 1])) for i in range(0, len(names), 2)],
        "vig_coef": [float(v) for v in _seq(text, "VignettingPolynomial2D")[0].split(",")],
        "cal": [float(v) for v in _seq(text, "RadiometricCalibration")],      # a1 a2 a3
        "black": float(np.mean(black)), "exposure_s": float(exif[33434]), "gain": float(exif[34867]) / 100.0,
        "e_horizontal": f("HorizontalIrradiance"), "e_spectral": f("SpectralIrradiance"),
        "pressure_alt": float(_tag(text, "PressureAlt") or "nan"),
        "yaw": f("Yaw"), "pitch": f("Pitch"), "roll": f("Roll"),
        "xy_acc": f("GPSXYAccuracy"), "z_acc": f("GPSZAccuracy"),
        "capture_id": _tag(text, "CaptureId"), "flight_id": _tag(text, "FlightId"),
        "lat": _dms(gps[2], gps.get(1)), "lon": _dms(gps[4], gps.get(3)), "alt": float(gps[6]),
        "time": datetime.strptime(exif[36867], "%Y:%m:%d %H:%M:%S").timestamp() + float("0." + exif.get(37520, "0")),
    }


def read_capture(paths: dict[str, Path]) -> dict[str, Any]:
    """Position, attitude and time from the NIR image, plus every band's own record."""
    bands = {b: read_band(p) for b, p in paths.items()}
    ref = bands["NIR"]
    return {k: ref[k] for k in ("lat", "lon", "alt", "yaw", "pitch", "roll", "xy_acc", "z_acc",
                                "capture_id", "flight_id", "time")} | {"bands": bands}


def tilt_deg(pitch: float, roll: float) -> float:
    """Angle of the optical axis from straight down for a pitch and a roll tilt."""
    return float(np.degrees(np.arccos(np.clip(np.cos(np.radians(pitch)) * np.cos(np.radians(roll)), -1, 1))))
