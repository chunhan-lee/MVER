"""Band alignment with MicaSense's own ``imageprocessing`` code (vendored, unmodified).

Same steps as ``imageutils.align_capture`` with its default arguments: the initial
homography of every band comes from the factory rig relatives (``Image.get_homography``),
then ``imageutils.align`` refines it with pyramid ECC on gradient images.  The reference
band is the library's Altum-PT default (``reference="Pan"``) or NIR.  Only the metadata is read
by us (``captures``), so ExifTool is not needed.  Either way the result is expressed on the NIR
grid (MVER's working frame): with a Pan reference each band is mapped onto Pan and then back by
the inverse of NIR's mapping, so reflectance is never resampled onto the 2x Pan grid.

The result is converted to the interface of ``calibration.estimate_rig_homographies``:
``{band: homography}`` applied after each band is undistorted onto the NIR pinhole.
"""
from __future__ import annotations

import logging
import re
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

_VENDOR = Path(__file__).resolve().parent / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

if not hasattr(np, "mat"):
    np.mat = np.asmatrix   # removed in NumPy 2; the vendored code still calls it
for _name in ("exiftool", "pysolar", "pysolar.solar"):   # imported, never used by the alignment
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["pysolar"].solar = sys.modules["pysolar.solar"]

import micasense.image as ms_image  # noqa: E402
import micasense.imageutils as ms_utils  # noqa: E402

from pipeline.cameras.micasense_altum import calibration as C  # noqa: E402
from pipeline.cameras.micasense_altum.captures import PIXEL_UM, _xmp, read_band  # noqa: E402

logger = logging.getLogger(__name__)

__all__ = ["estimate_rig_homographies"]


def _ms_image(path: Path) -> ms_image.Image:
    """A MicaSense ``Image`` carrying only the attributes the alignment methods read."""
    b = read_band(path)
    text, _ = _xmp(path)
    rig = re.search(r"<[A-Za-z0-9]+:RigRelatives>([^<]*)<", text).group(1)
    im = ms_image.Image.__new__(ms_image.Image)
    im.meta = types.SimpleNamespace(image_size=lambda: (b["width"], b["height"]))
    im.focal_plane_resolution_px_per_mm = (1000 / PIXEL_UM,) * 2
    im.focal_length, im.principal_point = b["focal_mm"], b["pp_mm"]
    im.distortion_parameters = b["dist"]
    im.rig_relatives = [float(v) for v in rig.split(",")]
    im._Image__undistorted_source = im._Image__undistorted_image = None
    return im


def _new_camera(im: ms_image.Image) -> np.ndarray:
    """The camera matrix ``Image.undistorted`` maps onto."""
    return cv2.getOptimalNewCameraMatrix(im.cv2_camera_matrix(), im.cv2_distortion_coeff(), im.size(), 1)[0]


def _align_pair(job: tuple[str, Path, Path, Path, int | None, int]) -> tuple[str, np.ndarray]:
    """``(band, H)`` for one band of one capture: band -> reference band, both on the NIR ideal pinhole."""
    cv2.setNumThreads(1)
    name, ref_path, path, nir_path, levels, iterations = job
    ref, img = _ms_image(ref_path), _ms_image(path)
    und = lambda im, p: im.undistorted(C.rel_reflectance(p)).astype("float32")  # noqa: E731
    init = np.linalg.inv(img.get_homography(ref))
    warp = ms_utils.align({
        "warp_mode": cv2.MOTION_HOMOGRAPHY, "max_iterations": iterations, "epsilon_threshold": 1e-9,
        "ref_index": 0, "match_index": 1, "translations": img.rig_xy_offset_in_px(),
        "warp_matrix_init": np.array(init / init[2, 2], dtype=np.float32), "debug": False, "pyramid_levels": levels,
        "ref_image": und(ref, ref_path), "match_image": und(img, path)})["warp_matrix"]
    # warp: ref (their undistorted frame) -> band (their frame); re-express both on the NIR pinhole
    K = C.ideal_camera(read_band(nir_path))
    dst_to_src = K @ np.linalg.inv(_new_camera(img)) @ warp @ _new_camera(ref) @ np.linalg.inv(K)
    H = np.linalg.inv(dst_to_src)
    return name, H / H[2, 2]


def to_nir(found: dict[str, np.ndarray], reference: str) -> dict[str, np.ndarray]:
    """Re-express ``{band: H band -> reference}`` of one capture as band -> NIR."""
    if reference == "NIR":
        return found
    back = np.linalg.inv(found["NIR"])   # reference -> NIR
    out = {n: back @ H for n, H in found.items() if n != "NIR"} | {reference: back}
    return {n: H / H[2, 2] for n, H in out.items()}


def estimate_rig_homographies(captures: list[dict[str, Path]], n_captures: int = 5,
                              workers: int = 8, reference: str = "NIR",
                              pyramid_levels: int | None = None, max_iterations: int = 2500) -> dict[str, np.ndarray]:
    """Per-band homography (band -> NIR), element-wise median over ``n_captures`` spread over the flight."""
    picks = [captures[i] for i in np.linspace(0, len(captures) - 1, n_captures).round().astype(int)]
    names = [n for n in C.BANDS if n != reference]
    jobs = [(n, p[reference], p[n], p["NIR"], pyramid_levels, max_iterations) for p in picks for n in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_align_pair, jobs))
    found: dict[str, list[np.ndarray]] = {}
    for i in range(0, len(results), len(names)):   # one capture at a time
        for name, H in to_nir(dict(results[i:i + len(names)]), reference).items():
            found.setdefault(name, []).append(H)
    centre = np.array([1032.0, 772.0, 1.0])
    out = {}
    for name, Hs in found.items():
        out[name] = np.median(np.stack(Hs), axis=0)
        moved = np.array([(H @ centre)[:2] / (H @ centre)[2] - centre[:2] for H in Hs])
        logger.info("MicaSense alignment (%s reference) %s: %d captures, centre shift (%.2f, %.2f) px, "
                    "sd (%.2f, %.2f) px", reference, name, len(Hs), *np.median(moved, axis=0), *moved.std(axis=0))
    return out
