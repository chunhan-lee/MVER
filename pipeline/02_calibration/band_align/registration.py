"""
02_calibration/band_align/registration.py
==========================================
Band-to-band alignment for DJI M3M captures using pre-calibrated Homography
matrices (CalibratedHMatrix) stored in XMP metadata.

DJI M3M alignment convention
-----------------------------
Each band records its own ``CalibratedHMatrix`` (3 × 3 float64).  Applying
``cv2.warpPerspective`` with this matrix maps the band's native pixel
coordinates into a common aligned coordinate system, making all four bands
pixel-accurate.  This is necessary because each multispectral sensor has a
slightly different optical centre, focal length, and orientation.

The NIR band is conventionally used as the "reference" band for downstream
processing (vegetation indices), but **all four bands — including NIR — must
be warped** using their own CalibratedHMatrix to reach the common space.

Processing
----------
    raw image (uint16)
        ↓ astype(float32)
        ↓ cv2.warpPerspective(..., h_matrix, (W, H))
        ↓ set out-of-bounds pixels to NaN
    aligned image (float32, NaN at borders)

Typical usage
-------------
    from pipeline.band_align.registration import align_capture_bands

    aligned = align_capture_bands(
        band_images={"Green": img_g, "Red": img_r, "RedEdge": img_re, "NIR": img_n},
        band_metas={"Green": meta_g, "Red": meta_r, "RedEdge": meta_re, "NIR": meta_n},
    )
    # aligned["Green"] is a float32 array aligned with aligned["NIR"]
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# DJI M3M native image dimensions (pixels)
_IMG_H: int = 1944
_IMG_W: int = 2592


# ---------------------------------------------------------------------------
# Core alignment function
# ---------------------------------------------------------------------------


def apply_band_alignment(
    image: np.ndarray,
    h_matrix: np.ndarray,
    output_size: tuple[int, int] | None = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Warp a single-band image with a 3×3 Homography matrix.

    Pixels that fall outside the source image after warping are set to NaN.
    The output is always float32, regardless of the input dtype.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Input single-band image.  Any numeric dtype is accepted.
    h_matrix : np.ndarray, shape (3, 3), dtype float64
        CalibratedHMatrix from DJI XMP metadata.
    output_size : tuple[int, int] | None
        Output (width, height).  Defaults to the input image dimensions
        (W, H) so the spatial extent is preserved.
    interpolation : int
        OpenCV interpolation flag (default: cv2.INTER_LINEAR).

    Returns
    -------
    np.ndarray, shape (H_out, W_out), dtype float32
        Aligned image.  Border pixels not covered by the source image are NaN.

    Raises
    ------
    ValueError
        If h_matrix is not a 3×3 array, or image is not 2-D.
    """
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}")
    if h_matrix.shape != (3, 3):
        raise ValueError(f"h_matrix must be (3, 3), got {h_matrix.shape}")

    H, W = image.shape
    if output_size is None:
        output_size = (W, H)  # OpenCV expects (width, height)
    out_w, out_h = output_size

    img_f32 = image.astype(np.float32)
    H_mat = h_matrix.astype(np.float64)

    # --- Warp image ---
    aligned = cv2.warpPerspective(
        img_f32, H_mat, (out_w, out_h),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    # --- NaN mask: warp a ones image to identify valid (covered) pixels ---
    validity = cv2.warpPerspective(
        np.ones((H, W), dtype=np.float32), H_mat, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    # Pixels where the validity map < 0.5 were outside the source image
    aligned[validity < 0.5] = np.nan

    n_nan = int(np.isnan(aligned).sum())
    logger.debug(
        "apply_band_alignment: output (%d×%d), NaN border pixels: %d (%.1f%%)",
        out_h, out_w, n_nan, n_nan / (out_h * out_w) * 100,
    )
    return aligned


# ---------------------------------------------------------------------------
# Metadata convenience wrapper
# ---------------------------------------------------------------------------


def apply_band_alignment_from_meta(
    image: np.ndarray,
    band_meta: dict[str, Any],
    output_size: tuple[int, int] | None = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Apply band alignment using the CalibratedHMatrix from a parsed metadata dict.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Input single-band image.
    band_meta : dict
        As returned by ``pipeline.metadata.parser._parse_single_band``.
        Must contain the key ``'CalibratedHMatrix'`` (3×3 numpy array).
    output_size : tuple[int, int] | None
        Output (width, height).  Defaults to image dimensions.
    interpolation : int
        OpenCV interpolation flag.

    Returns
    -------
    np.ndarray, shape (H_out, W_out), dtype float32
        Aligned image with NaN borders.

    Raises
    ------
    ValueError
        If ``'CalibratedHMatrix'`` is missing or has wrong shape.
    """
    h_matrix = band_meta.get("CalibratedHMatrix")
    if h_matrix is None:
        raise ValueError(
            "band_meta does not contain 'CalibratedHMatrix'. "
            "Ensure the image was parsed with _parse_single_band()."
        )
    if not isinstance(h_matrix, np.ndarray) or h_matrix.shape != (3, 3):
        raise ValueError(
            f"CalibratedHMatrix must be a (3, 3) numpy array, "
            f"got {type(h_matrix)} shape={getattr(h_matrix, 'shape', 'N/A')}"
        )
    return apply_band_alignment(
        image=image,
        h_matrix=h_matrix,
        output_size=output_size,
        interpolation=interpolation,
    )


# ---------------------------------------------------------------------------
# Full-capture alignment
# ---------------------------------------------------------------------------


def align_capture_bands(
    band_images: dict[str, np.ndarray],
    band_metas: dict[str, dict[str, Any]],
    output_size: tuple[int, int] | None = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> dict[str, np.ndarray]:
    """
    Align all bands of a single capture to a common coordinate space.

    Every band — including NIR — is warped using its own ``CalibratedHMatrix``.
    The result is a dictionary of float32 images that are spatially aligned;
    corresponding pixels in different bands represent the same ground location.

    Parameters
    ----------
    band_images : dict[str, np.ndarray]
        Band name → raw or radiometrically-corrected image array.
        Expected keys: ``'Green'``, ``'Red'``, ``'RedEdge'``, ``'NIR'``.
        Missing bands are silently skipped.
    band_metas : dict[str, dict[str, Any]]
        Band name → metadata dict (must contain ``'CalibratedHMatrix'``).
    output_size : tuple[int, int] | None
        Output (width, height) for all bands.  Defaults to (2592, 1944).
    interpolation : int
        OpenCV interpolation flag (default: cv2.INTER_LINEAR).

    Returns
    -------
    dict[str, np.ndarray]
        Band name → aligned float32 image with NaN borders.
        Only bands present in both ``band_images`` and ``band_metas`` are returned.

    Raises
    ------
    ValueError
        If a band's metadata is missing ``'CalibratedHMatrix'``.
    """
    if output_size is None:
        # Infer from the first available image
        first_img = next(iter(band_images.values()))
        h, w = first_img.shape[:2]
        output_size = (w, h)

    aligned: dict[str, np.ndarray] = {}
    common_bands = set(band_images) & set(band_metas)

    for band in sorted(common_bands):
        image = band_images[band]
        meta = band_metas[band]
        aligned[band] = apply_band_alignment_from_meta(
            image=image,
            band_meta=meta,
            output_size=output_size,
            interpolation=interpolation,
        )
        logger.debug("Aligned band: %s", band)

    if not aligned:
        raise ValueError(
            "No bands could be aligned. Check that band_images and band_metas "
            "share common keys."
        )

    logger.debug(
        "Aligned %d/%d bands: %s",
        len(aligned), len(band_images), list(aligned.keys()),
    )
    return aligned
