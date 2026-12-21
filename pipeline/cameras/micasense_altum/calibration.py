"""Altum-PT radiometry and band geometry, giving MVER's Step 2 output for another sensor.

Per band: black level, MicaSense vignette (1 / the 2-D polynomial, x/W and y/H), the
rolling-shutter term and exposure, then divided by the DLS horizontal irradiance
(``X_rel``).  The reflectance panel turns X_rel into reflectance exactly as MVER does:
``slope = albedo / mean(X_rel on the panel)``, one panel capture, forced through zero.

Geometry: every band is undistorted with its own XMP camera onto the NIR band's ideal
pinhole, then moved by a fixed per-flight homography (the rig's residual offset,
estimated once on gradient images with ECC).  The output is MVER's
``{band: float32 reflectance, NaN outside}`` in one common frame.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from pipeline.cameras.micasense_altum.captures import PIXEL_UM, read_band

logger = logging.getLogger(__name__)

__all__ = ["BANDS", "ideal_camera", "rel_reflectance", "panel_x_rel", "undistort_to_ref",
           "estimate_rig_homographies", "capture_reflectance", "panel_albedo"]

BANDS = ("Blue", "Green", "Red", "RedEdge", "NIR")   # every reflective band on the NIR-size grid


def ideal_camera(ref: dict[str, Any]) -> np.ndarray:
    """3x3 pinhole matrix of the reference (NIR) band, in pixels."""
    f = ref["focal_mm"] / (PIXEL_UM * 1e-3)
    return np.array([[f, 0, ref["pp_mm"][0] / (PIXEL_UM * 1e-3)],
                     [0, f, ref["pp_mm"][1] / (PIXEL_UM * 1e-3)], [0, 0, 1.0]])


def _own_camera(b: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, k3, p1, p2 = b["dist"]
    return ideal_camera(b), np.array([k1, k2, p1, p2, k3])


@lru_cache(maxsize=16)
def _vignette(exps: tuple, coef: tuple, w: int, h: int) -> np.ndarray:
    x, y = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    poly = sum(c * x ** i * y ** j for c, (i, j) in zip(coef, exps))
    return (1.0 / poly).astype(np.float32)


def rel_reflectance(path: Path) -> np.ndarray:
    """``L / E_horizontal`` of one band image (float32, DN-black-level based)."""
    b = read_band(path)
    dn = np.asarray(Image.open(path), dtype=np.float32) - b["black"]
    a1, a2, a3 = b["cal"]
    y = np.arange(b["height"], dtype=np.float32)[:, None]
    shutter = 1.0 / (1.0 + a2 * y / b["exposure_s"] - a3 * y)
    v = _vignette(tuple(b["vig_exp"]), tuple(b["vig_coef"]), b["width"], b["height"])
    radiance = np.clip(v * shutter * dn, 0, None) / (b["gain"] * b["exposure_s"]) * a1 / 65536.0
    return (radiance / b["e_horizontal"]).astype(np.float32)


def panel_albedo(csv: Path, band: dict[str, Any]) -> float:
    """Mean albedo over the band's own width (``wavelength, albedo`` table)."""
    t = np.loadtxt(csv, delimiter=",", skiprows=1)
    lo, hi = band["wavelength"] - band["fwhm"] / 2, band["wavelength"] + band["fwhm"] / 2
    sel = (t[:, 0] >= lo) & (t[:, 0] <= hi)
    return float(t[sel, 1].mean())


def panel_x_rel(paths: dict[str, Path], erode: float = 0.8,
                bands: tuple[str, ...] = BANDS) -> dict[str, dict[str, float]]:
    """Mean X_rel of the detected panel, per band, with MVER's own panel detector."""
    import importlib

    det = importlib.import_module("pipeline.calibration.panel_detection")
    out = {}
    for name in bands:
        dn = np.asarray(Image.open(paths[name]))
        mask = det.erode_mask_to_fraction(det.detect_panel_region(dn), erode)
        x = rel_reflectance(paths[name])[mask]
        out[name] = {"x_rel": float(x.mean()), "cv": float(x.std() / x.mean()), "n": int(mask.sum()),
                     "e_panel": read_band(paths[name])["e_horizontal"]}
    return out


def _maps(b: dict[str, Any], ref: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    K, d = _own_camera(b)
    return cv2.initUndistortRectifyMap(K, d, None, ideal_camera(ref), (ref["width"], ref["height"]), cv2.CV_32FC1)


def undistort_to_ref(img: np.ndarray, b: dict[str, Any], ref: dict[str, Any],
                     homography: np.ndarray | None = None) -> np.ndarray:
    """Band image in the reference band's ideal pinhole frame, NaN where it has no data."""
    mx, my = _maps(b, ref)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    if homography is not None:
        out = cv2.warpPerspective(out, homography, (ref["width"], ref["height"]), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return out


def _gradient(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(a, nan=float(np.nanmedian(a)))
    a = cv2.GaussianBlur(np.log1p(np.clip(a, 0, None) * 100), (0, 0), 1.5)
    g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    return g / (g.std() + 1e-9)


def _shift(ref_g: np.ndarray, g: np.ndarray) -> tuple[float, float, float]:
    """Sub-pixel shift of ``g`` relative to ``ref_g`` and the correlation peak."""
    win = cv2.createHanningWindow(ref_g.shape[::-1], cv2.CV_32F)
    (dx, dy), peak = cv2.phaseCorrelate(ref_g.astype(np.float32), g.astype(np.float32), win)
    return dx, dy, peak


def estimate_rig_homographies(captures: list[dict[str, Path]], min_peak: float = 0.05) -> dict[str, np.ndarray]:
    """Per-band translation (as a homography, band -> NIR) after undistortion, median over captures.

    The six lenses of the rig see one scene from a few centimetres apart, so at flight height
    what is left after undistortion is a fixed shift.  Phase correlation of gradient images
    is blind to the contrast reversal between visible bands and NIR.
    """
    found: dict[str, list[tuple[float, float]]] = {b: [] for b in BANDS if b != "NIR"}
    for paths in captures:
        ref = read_band(paths["NIR"])
        ref_g = _gradient(undistort_to_ref(rel_reflectance(paths["NIR"]), ref, ref))
        for name in found:
            b = read_band(paths[name])
            dx, dy, peak = _shift(ref_g, _gradient(undistort_to_ref(rel_reflectance(paths[name]), b, ref)))
            if peak >= min_peak:
                found[name].append((dx, dy))
    out = {}
    for name, shifts in found.items():
        arr = np.array(shifts).reshape(-1, 2)
        med = np.median(arr, axis=0) if len(arr) else np.zeros(2)
        logger.info("rig shift %s: %d of %d captures, median (%.2f, %.2f) px, sd (%.2f, %.2f) px", name,
                    len(arr), len(captures), *med, *(arr.std(axis=0) if len(arr) else (np.nan, np.nan)))
        out[name] = np.array([[1, 0, -med[0]], [0, 1, -med[1]], [0, 0, 1.0]])   # moves the band back onto NIR
    return out


def capture_reflectance(paths: dict[str, Path], slopes: dict[str, float],
                        homographies: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Reflectance of every band in ``slopes`` of one capture, in the NIR pinhole frame."""
    ref = read_band(paths["NIR"])
    out = {}
    for name in slopes:
        x = rel_reflectance(paths[name]) * np.float32(slopes[name])
        out[name] = undistort_to_ref(x, read_band(paths[name]), ref, None if name == "NIR" else homographies[name])
    return out
