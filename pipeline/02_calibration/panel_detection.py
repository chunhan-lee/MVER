"""
02_calibration/panel_detection.py
==================================
Panel region detection for reflectance calibration.

This module provides computer vision algorithms to detect the reflectance
panel region in raw M3M images.  The panel is identified as the smoothest
(lowest internal texture) quadrilateral region in the image.

Strategy 0 — **Smooth square** (primary):
    1. Local coefficient of variation (box-filter std / mean) on a 1/4-scale copy.
    2. Threshold to a "smooth" mask -> connected components.
    3. Keep components that are panel-sized, roughly square, and solidly fill
       their own minAreaRect; take the largest.
    Being a *relative* spread test it is blind to absolute brightness, so it
    survives the two cases that defeat the strategies below: a mid-grey panel
    sitting beside a brighter printed lid (the panel is then not the brightest
    object), and a panel whose outline Canny fails to close.

Strategy 1 — **Texture Variance & Contour Analysis** (fallback):
    1. Canny edge detection → find closed contours.
    2. Polygon approximation (approxPolyDP) → filter quadrilaterals.
    3. Score each quadrilateral by internal pixel variance (lower = smoother).
    4. Select the quadrilateral with the lowest variance above area threshold.

Strategy 2 — **Saturation Boundary** (fallback when strategy 1 fails and band is saturated):
    When the panel interior saturates the sensor (DN ≥ sat_dn), the texture
    method cannot find a low-variance quadrilateral and falls through here.
    The boundary between the saturated blob and the surrounding scene IS the
    panel edge; the blob centroid is the true panel centre even when all
    interior pixels are clipped.  Only attempted when the image contains
    enough saturated pixels to form a plausible panel-sized region.

Strategy 3 — **Multi-threshold + CV% scoring** (final fallback):
    If strategies 1 and 2 both fail, fall back to the original
    brightness-threshold scanning method that scores candidates by their
    coefficient of variation (CV%).

Strategies 1-3 remain as fallbacks for anything Strategy 0 rejects
(non-square or ragged panels, e.g. a partially occluded target).

Running saturation-boundary AFTER the texture method prevents it from
triggering on bands where the reflectance panel itself is not saturated but
background vegetation or sky pixels happen to saturate (e.g., RedEdge on
bright days, where plant reflectance is high near 700–750 nm).
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Default saturation DN for DJI M3M (16-bit, sensor clips at 65520)
_SAT_DN: float = 65520.0

# Warning threshold for panel CV
_CV_WARNING_PCT: float = 15.0

# --- Strategy 0 (smooth-square) knobs -------------------------------------
# The panel is the only large, SQUARE, texture-free surface in the frame.  That
# holds regardless of how bright it is, so this test is blind to the two things
# that break the brightness/edge strategies below: a mid-grey panel next to a
# brighter printed lid, and a panel whose outline Canny fails to close.
_SMOOTH_MIN_SIDE_PX: int = 512   # smaller images are analysed at full res
_SMOOTH_SCALE: float = 0.25      # local statistics are cheap on a 1/4 image
_SMOOTH_WIN: int = 9             # local-statistics window, in working pixels
_SMOOTH_CV_MAX: float = 0.03     # local CV below this counts as "smooth"
_SMOOTH_AR_MIN: float = 0.85     # panel is square -> so is its smooth blob
_SMOOTH_FILL_MIN: float = 0.88   # ... and it fills its own minAreaRect


def detect_panel_region(
    image: np.ndarray,
    sat_dn: float = _SAT_DN,
    min_area_px: int = 2000,
    max_area_fraction: float = 0.40,
    morph_kernel_px: int = 5,
) -> np.ndarray:
    """
    Detect the reflectance panel region using a three-strategy cascade.

    Strategy 1 — Texture variance & contour analysis:
        Finds the smoothest quadrilateral via Canny + approxPolyDP.
        Works for all bands where the panel interior is visible (not clipped).

    Strategy 2 — Saturation boundary (when strategy 1 fails and band saturated):
        When strategy 1 fails and ≥ min_area_px pixels are saturated, finds the
        largest compact saturated blob.  Gives the correct panel centroid even
        when the panel interior is fully clipped.  Returned mask covers the
        saturated pixels.  Only triggered after texture failure to avoid
        false-positive detections on bands where background vegetation saturates
        but the panel itself is not clipped (e.g., RedEdge on bright days).

    Strategy 3 — Multi-threshold + CV% scoring (final fallback):
        Scans brightness thresholds for the most uniform bright blob.

    Parameters
    ----------
    image : np.ndarray, shape (H, W), dtype uint16
        Raw panel image in DN units.
    sat_dn : float
        Pixels at or above this DN are treated as saturated.
    min_area_px : int
        Minimum panel area in pixels.
    max_area_fraction : float
        Maximum panel area as fraction of the full image.
    morph_kernel_px : int
        Kernel size for morphological operations.

    Returns
    -------
    np.ndarray, shape (H, W), dtype bool
        True inside the detected panel region.  For strategy 1, all returned
        pixels are saturated; callers must handle the zero-valid-pixel case.

    Raises
    ------
    RuntimeError
        If no suitable panel candidate is found by any strategy.
    """
    img_f = image.astype(np.float32)
    sat_mask = image >= sat_dn
    non_sat = img_f[~sat_mask]

    if non_sat.size == 0:
        raise RuntimeError("All pixels are saturated — cannot detect panel region.")

    H, W = image.shape
    total_px = H * W
    max_area_px = int(total_px * max_area_fraction)
    n_sat_px = int(sat_mask.sum())

    # --- Strategy 0: smooth square ---
    # Tried first because it is the only strategy that does not assume the panel
    # is the brightest thing in frame or that Canny closes its outline.
    try:
        mask = _detect_by_smooth_square(img_f, min_area_px, max_area_px)
        logger.debug("Panel detected via smooth-square method.")
        return mask
    except _NoCandidateError as exc:
        logger.debug("Smooth-square method found no candidate (%s); "
                     "trying texture-contour.", exc)

    # --- Contrast stretch to uint8 (used by strategies 1 & 3) ---
    p_lo = float(np.percentile(non_sat, 1))
    p_hi = float(np.percentile(non_sat, 99))
    if p_hi <= p_lo:
        raise RuntimeError(
            f"No panel region detected: image has too little dynamic range "
            f"(p1={p_lo:.0f}, p99={p_hi:.0f}). "
            "The panel image may be entirely uniform or all pixels saturated."
        )

    img_8 = np.clip(
        (img_f - p_lo) / (p_hi - p_lo) * 255, 0, 255
    ).astype(np.uint8)
    img_8[sat_mask] = 0

    # --- Pre-compute saturation panel hint ---
    # When a compact saturated blob of panel-plausible size exists, pre-compute
    # its mask and centroid.  Used for two purposes:
    #   1. Validate the texture result: reject texture candidates far from the
    #      saturation centroid (prevents bright non-panel objects being selected
    #      on heavily saturated bands after ring-skip removes ring candidates).
    #   2. Serve as the Strategy 2 result directly if texture fails, avoiding a
    #      redundant second call to _detect_by_saturation_boundary.
    _sat_hint_mask: np.ndarray | None = None
    _sat_hint_cx: float | None = None
    _sat_hint_cy: float | None = None

    # For the hint, use a tighter area upper bound (~1.5% of image) to exclude
    # large vegetation saturation blobs (e.g. RedEdge on bright days) which
    # would produce a misleading centroid far from the reflectance panel.
    _HINT_MAX_AREA_FRACTION = 0.015
    _hint_max_area_px = int(total_px * _HINT_MAX_AREA_FRACTION)
    _sat_hint_radius: float = 0.0

    if n_sat_px >= min_area_px:
        try:
            _sat_hint_mask = _detect_by_saturation_boundary(
                image,
                sat_dn=sat_dn,
                min_area_px=min_area_px,
                max_area_px=_hint_max_area_px,
                morph_kernel_px=morph_kernel_px,
            )
            _ys_h, _xs_h = np.where(_sat_hint_mask)
            if _xs_h.size > 0:
                _sat_hint_cx = float(_xs_h.mean())
                _sat_hint_cy = float(_ys_h.mean())
                _sat_hint_radius = float(
                    np.sqrt(int(_sat_hint_mask.sum()) / np.pi)
                )
                logger.debug(
                    "Saturation panel hint: centroid=(%.0f, %.0f), "
                    "radius=%.0f px, area=%d px (%d raw sat px in image).",
                    _sat_hint_cx, _sat_hint_cy, _sat_hint_radius,
                    int(_sat_hint_mask.sum()), n_sat_px,
                )
        except _NoCandidateError:
            logger.debug(
                "No compact saturated blob found within panel-size bounds "
                "(%d sat px, hint_max=%d px) — "
                "texture will run without saturation hint.",
                n_sat_px, _hint_max_area_px,
            )

    # --- Strategy 1: texture-based quadrilateral detection ---
    # Runs first for all bands — accurate when the panel interior is visible.
    # When a saturation hint exists, the result is validated for proximity to
    # the hint centroid; far-away results are rejected and fall through to
    # Strategy 2.
    try:
        mask = _detect_by_texture_contour(
            image, img_f, img_8, sat_mask,
            min_area_px=min_area_px,
            max_area_px=max_area_px,
            morph_kernel_px=morph_kernel_px,
            sat_hint_cx=_sat_hint_cx,
            sat_hint_cy=_sat_hint_cy,
            sat_hint_radius=_sat_hint_radius,
        )
        logger.debug("Panel detected via texture-contour method.")
        return mask
    except _NoCandidateError:
        logger.debug(
            "Texture-contour method found no valid candidates; "
            "trying saturation-boundary method."
        )

    # --- Strategy 2: saturation-boundary detection ---
    # Reuse the pre-computed hint mask if available; otherwise compute now.
    if _sat_hint_mask is not None:
        logger.debug(
            "Panel detected via saturation-boundary method "
            "(reusing pre-computed hint, %d total px).",
            int(_sat_hint_mask.sum()),
        )
        return _sat_hint_mask

    if n_sat_px >= min_area_px:
        try:
            mask = _detect_by_saturation_boundary(
                image,
                sat_dn=sat_dn,
                min_area_px=min_area_px,
                max_area_px=max_area_px,
                morph_kernel_px=morph_kernel_px,
            )
            logger.debug(
                "Panel detected via saturation-boundary method "
                "(%d saturated px in image).",
                n_sat_px,
            )
            return mask
        except _NoCandidateError:
            logger.debug(
                "Saturation-boundary method found no compact blob "
                "(%d saturated px); falling back to threshold + CV%% method.",
                n_sat_px,
            )

    # --- Strategy 3: multi-threshold + CV% scoring ---
    mask = _detect_by_threshold_cv(
        image, img_f, img_8, sat_mask, non_sat,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        morph_kernel_px=morph_kernel_px,
    )
    logger.debug("Panel detected via threshold + CV%% fallback method.")
    return mask


class _NoCandidateError(Exception):
    """Internal: raised when a detection method finds no candidates."""


# ---------------------------------------------------------------------------
# Strategy 0: Smooth-square detection
# ---------------------------------------------------------------------------

def _detect_by_smooth_square(
    img_f: np.ndarray,
    min_area_px: int,
    max_area_px: int,
) -> np.ndarray:
    """
    Detect the panel as the largest texture-free, square, solid region.

    Local coefficient of variation (window std / window mean) is computed with
    box filters, thresholded to a "smooth" mask, and split into connected
    components.  A component is a panel candidate only if it is within the area
    bounds, roughly square (min side / max side) and solidly fills its own
    minimum-area rectangle — which rules out printed sheets, blank margins and
    smooth ground, all of which are elongated, ragged or both.  The largest
    surviving candidate wins.

    Using a *relative* spread makes the test brightness-independent: it holds
    for a mid-grey panel, a white one, and a fully clipped one alike, so
    saturated pixels are deliberately NOT excluded here.

    Parameters
    ----------
    img_f : np.ndarray, shape (H, W), dtype float32
        Raw panel image in DN units.
    min_area_px, max_area_px : int
        Panel area bounds, in full-resolution pixels.

    Returns
    -------
    np.ndarray, shape (H, W), dtype bool
        True inside the detected panel quadrilateral.

    Raises
    ------
    _NoCandidateError
        If no component satisfies the area and shape constraints.
    """
    H, W = img_f.shape
    scale = _SMOOTH_SCALE if min(H, W) >= _SMOOTH_MIN_SIDE_PX else 1.0
    work = (img_f if scale == 1.0 else
            cv2.resize(img_f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))

    win = (_SMOOTH_WIN, _SMOOTH_WIN)
    mean = cv2.blur(work, win)
    var = np.maximum(cv2.blur(work * work, win) - mean * mean, 0.0)
    local_cv = np.sqrt(var) / np.maximum(mean, 1.0)

    smooth = cv2.morphologyEx(
        (local_cv < _SMOOTH_CV_MAX).astype(np.uint8),
        cv2.MORPH_OPEN, np.ones((3, 3), np.uint8),
    )
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(smooth, 8)

    lo_area = min_area_px * scale * scale
    hi_area = max_area_px * scale * scale
    best_area, best_rect = 0.0, None
    for i in range(1, n_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < lo_area or area > hi_area or area <= best_area:
            continue
        contours, _ = cv2.findContours(
            (labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rect = cv2.minAreaRect(contours[0])
        rw, rh = rect[1]
        if rw <= 0 or rh <= 0:
            continue
        if min(rw, rh) / max(rw, rh) < _SMOOTH_AR_MIN:
            continue
        if area / (rw * rh) < _SMOOTH_FILL_MIN:
            continue
        best_area, best_rect = area, rect

    if best_rect is None:
        raise _NoCandidateError("No smooth square candidate found.")

    box = np.round(cv2.boxPoints(best_rect) / scale).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [box], 1)
    logger.debug(
        "Smooth-square: %d px at working scale %.2f, rect %s.",
        int(best_area), scale, np.round(best_rect[0]).tolist(),
    )
    return mask.astype(bool)


# ---------------------------------------------------------------------------
# Strategy 1: Saturation-boundary detection
# ---------------------------------------------------------------------------

def _detect_by_saturation_boundary(
    image: np.ndarray,
    sat_dn: float,
    min_area_px: int,
    max_area_px: int,
    morph_kernel_px: int,
) -> np.ndarray:
    """
    Detect the panel as the largest compact saturated region.

    Used when the panel interior clips the sensor (DN ≥ sat_dn).  The
    boundary between the saturated blob and the surrounding scene is the panel
    edge, so the blob centroid is the true panel centre regardless of how much
    the interior is clipped.

    The returned mask covers the saturated core PLUS the bright non-saturated
    border ring (pixels within ~20 px dilation of the blob and with DN ≥ 30% of
    sat_dn).  This gives a complete panel mask that includes the edge ring for
    calibration, while black dewarp borders (DN ≈ 0) and vegetation are excluded.

    Raises _NoCandidateError if no compact saturated blob satisfies the area
    and shape constraints.
    """
    sat_mask = (image >= sat_dn).astype(np.uint8)

    # Morphological cleanup: remove isolated hot pixels and close small gaps
    ksize = max(3, morph_kernel_px)
    kernel = np.ones((ksize, ksize), np.uint8)
    sat_cleaned = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, kernel)
    sat_cleaned = cv2.morphologyEx(sat_cleaned, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sat_cleaned)
    if n_labels <= 1:
        raise _NoCandidateError("No saturated connected region found.")

    best_label: int | None = None
    best_score = float("inf")  # lower = more square + more filled = better

    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area_px or area > max_area_px:
            continue

        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h_box = int(stats[label, cv2.CC_STAT_HEIGHT])
        if w == 0 or h_box == 0:
            continue

        # Panel is roughly square (lenient: allow up to 2.5:1 aspect ratio)
        ar = min(w, h_box) / max(w, h_box)
        if ar < 0.40:
            continue

        # Panel is a dense filled region, not a thin ring or edge
        bbox_area = w * h_box
        fill = area / bbox_area if bbox_area > 0 else 0.0
        if fill < 0.50:
            continue

        score = (1.0 - ar) + (1.0 - fill)
        if score < best_score:
            best_score = score
            best_label = label

    if best_label is None:
        raise _NoCandidateError(
            f"No compact saturated blob found within area bounds "
            f"[{min_area_px}, {max_area_px}] px with ar≥0.40, fill≥0.50."
        )

    sat_blob_mask = (labels == best_label).astype(bool)

    # --- Select white part: expand blob to include bright non-saturated border ---
    # The saturated core gives the correct centroid but excludes the panel edge ring.
    # Dilate outward and keep pixels bright enough to be panel material.
    # Threshold 0.60 × sat_dn: panel edge ring (vignette-reduced) is typically
    # ≥ 70% of sat_dn; NIR vegetation can reach 50-60%, so 0.60 excludes most
    # vegetation while capturing the genuine panel border ring.
    # Dilation kept small (10 px) so the ring does not extend into background.
    _WHITE_BRIGHTNESS_FLOOR = float(sat_dn) * 0.60
    _DILATION_PX = 10
    dil_kernel = np.ones((_DILATION_PX * 2 + 1, _DILATION_PX * 2 + 1), np.uint8)
    blob_dilated = cv2.dilate(sat_blob_mask.astype(np.uint8), dil_kernel) > 0
    bright_ring = blob_dilated & ~sat_blob_mask & (image >= _WHITE_BRIGHTNESS_FLOOR)
    panel_mask = sat_blob_mask | bright_ring

    logger.debug(
        "Saturation-boundary: blob=%d px + bright ring=%d px = total %d px, score=%.3f.",
        int(sat_blob_mask.sum()), int(bright_ring.sum()), int(panel_mask.sum()), best_score,
    )
    return panel_mask


# ---------------------------------------------------------------------------
# Strategy 2: Texture Variance & Contour Analysis
# ---------------------------------------------------------------------------

def _detect_by_texture_contour(
    raw_image: np.ndarray,
    img_f: np.ndarray,
    img_8: np.ndarray,
    sat_mask: np.ndarray,
    min_area_px: int,
    max_area_px: int,
    morph_kernel_px: int,
    sat_hint_cx: float | None = None,
    sat_hint_cy: float | None = None,
    sat_hint_radius: float = 0.0,
) -> np.ndarray:
    """
    Detect panel as the smoothest (lowest-variance) quadrilateral in the image.

    Steps:
        1. Gaussian blur + Canny edge detection on contrast-stretched uint8.
        2. Morphological closing to connect broken edges.
        3. Find contours → approximate each as polygon → keep 4-vertex shapes.
        4. Filter by area bounds; skip quads whose interior is >40% saturated
           (ring detection artefacts from a saturated panel core).
        5. For each quad, compute internal pixel variance on raw DN values.
        6. Select the quad with the lowest internal variance.
        7. If ``sat_hint_cx/cy`` is provided, reject the result if its centroid
           is >15% of the image diagonal from the saturation panel hint centroid
           (prevents selecting non-panel bright objects when the panel saturates).

    Raises _NoCandidateError if no valid quadrilateral is found or the best
    result fails the saturation-hint proximity check.
    """
    H, W = raw_image.shape

    # --- Edge detection ---
    ksize = max(3, morph_kernel_px)
    blurred = cv2.GaussianBlur(img_8, (ksize, ksize), 0)

    # Adaptive Canny thresholds from median
    median_val = float(np.median(blurred[blurred > 0])) if np.any(blurred > 0) else 128
    canny_lo = int(max(10, median_val * 0.4))
    canny_hi = int(min(255, median_val * 1.2))
    edges = cv2.Canny(blurred, canny_lo, canny_hi)

    # Close small gaps in edges
    close_kernel = np.ones((ksize, ksize), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel)

    # --- Find contours ---
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # --- Filter to quadrilaterals and score by internal variance ---
    candidates: list[dict] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px or area > max_area_px:
            continue

        # Polygon approximation — allow some tolerance for noisy edges
        peri = cv2.arcLength(cnt, True)
        epsilon = 0.03 * peri
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        # Must be a quadrilateral (4 vertices)
        if len(approx) != 4:
            continue

        # Convexity check — the panel should be convex (or nearly so)
        if not cv2.isContourConvex(approx):
            continue

        # --- Compute internal variance on raw DN ---
        cnt_mask = np.zeros((H, W), np.uint8)
        cv2.drawContours(cnt_mask, [approx], -1, 255, cv2.FILLED)

        # Skip ring detections: when the panel core is saturated, the contrast
        # stretch sets those pixels to 0 and the contour traces the outer ring.
        # A genuine panel detection should have most interior pixels visible
        # (non-saturated).  If >40% of the filled quad area is saturated, this
        # is a ring around a saturated core — let saturation-boundary handle it.
        total_in_quad = int((cnt_mask > 0).sum())
        if total_in_quad > 0:
            sat_in_quad = int(((cnt_mask > 0) & sat_mask).sum())
            if sat_in_quad / total_in_quad > 0.40:
                logger.debug(
                    "Skipping quad candidate: %.0f%% of interior is saturated "
                    "(ring detection artefact).",
                    sat_in_quad / total_in_quad * 100.0,
                )
                continue

        valid = (cnt_mask > 0) & (~sat_mask)
        vals = img_f[valid].astype(np.float64)

        if vals.size < min_area_px:
            continue

        pix_mean = float(vals.mean())
        pix_var = float(vals.var())
        if pix_mean <= 0:
            continue

        # Normalized variance (CV^2) for scale-invariant comparison
        norm_var = pix_var / (pix_mean ** 2) if pix_mean > 0 else float("inf")

        candidates.append({
            "mask": valid,
            "contour": approx,
            "area": int(vals.size),
            "variance": pix_var,
            "norm_var": norm_var,
            "mean": pix_mean,
        })

    if not candidates:
        raise _NoCandidateError("No quadrilateral candidates found.")

    # Select the candidate with the lowest normalized variance
    # Tie-break by larger area
    best = min(candidates, key=lambda c: (c["norm_var"], -c["area"]))

    cv_pct = (best["variance"] ** 0.5) / best["mean"] * 100.0
    logger.debug(
        "Texture-contour: best quad %d px, CV=%.1f%%, norm_var=%.6f, "
        "mean_DN=%.0f",
        best["area"], cv_pct, best["norm_var"], best["mean"],
    )

    if cv_pct > _CV_WARNING_PCT:
        logger.warning(
            "Best quad candidate has high CV=%.1f%% (threshold %.0f%%). "
            "The detected region may not be the actual reflectance panel.",
            cv_pct, _CV_WARNING_PCT,
        )

    # Saturation-hint proximity check: when a compact panel-sized saturated blob
    # was found, the texture result must be within ~1× its radius of the blob
    # centroid.  On bands where the panel saturates, ring-skip removes ring
    # candidates leaving non-panel objects (dark or bright) as the only quads;
    # these are rejected here, letting saturation-boundary take over.
    # Non-saturated bands produce no hint → this check is skipped entirely.
    if sat_hint_cx is not None and sat_hint_cy is not None and sat_hint_radius > 0:
        best_ys, best_xs = np.where(best["mask"])
        if best_xs.size > 0:
            best_cx = float(best_xs.mean())
            best_cy = float(best_ys.mean())
            dist = float(np.sqrt((best_cx - sat_hint_cx) ** 2 + (best_cy - sat_hint_cy) ** 2))
            # Allow 1× hint radius as tolerance (panel centroid should be well
            # within the saturated blob's own spatial extent)
            max_dist = max(sat_hint_radius, 30.0)
            if dist > max_dist:
                logger.debug(
                    "Texture result centroid %.1f px from saturation hint "
                    "(hint_radius=%.1f px, limit=%.1f px) — rejecting.",
                    dist, sat_hint_radius, max_dist,
                )
                raise _NoCandidateError(
                    f"Texture result {dist:.1f} px from saturation panel centroid "
                    f"(limit {max_dist:.1f} px)."
                )

    return best["mask"]


# ---------------------------------------------------------------------------
# Strategy 3: Multi-threshold + CV% scoring (final fallback)
# ---------------------------------------------------------------------------

def _detect_by_threshold_cv(
    raw_image: np.ndarray,
    img_f: np.ndarray,
    img_8: np.ndarray,
    sat_mask: np.ndarray,
    non_sat: np.ndarray,
    min_area_px: int,
    max_area_px: int,
    morph_kernel_px: int,
) -> np.ndarray:
    """
    Fallback: detect panel via multi-threshold scanning + CV% scoring.

    This is the original detection algorithm.  It sweeps multiple brightness
    thresholds, finds bright blobs, and selects the most uniform (lowest CV%)
    approximately-square region above a brightness floor.

    Raises RuntimeError if no candidate is found.
    """
    H, W = raw_image.shape
    total_px = H * W

    # Brightness floor: top 5% of non-saturated pixels
    bright_min_dn = float(np.percentile(non_sat, 95))

    ksize = max(3, morph_kernel_px)
    kernel = np.ones((ksize, ksize), np.uint8)

    candidates: list[dict] = []
    seen_keys: set[tuple] = set()

    for thresh_val in [240, 220, 200, 180, 160, 140, 120, 100, 80]:
        binary = (img_8 > thresh_val).astype(np.uint8) * 255
        binary[sat_mask] = 0

        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px or area > max_area_px:
                continue

            # Bounding box aspect ratio (roughly square)
            _, _, w_r, h_r = cv2.boundingRect(cnt)
            if w_r == 0 or h_r == 0:
                continue
            ar = min(w_r, h_r) / max(w_r, h_r)
            if ar < 0.65:
                continue

            # Fill ratio
            fill = area / float(w_r * h_r)
            if fill < 0.40:
                continue

            # Deduplicate
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx_c = int(M["m10"] / M["m00"])
            cy_c = int(M["m01"] / M["m00"])
            dedup_key = (cx_c // 30, cy_c // 30, int(area // 1000))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            # Internal uniformity
            cnt_mask = np.zeros((H, W), np.uint8)
            cv2.drawContours(cnt_mask, [cnt], -1, 255, cv2.FILLED)
            valid = (cnt_mask > 0) & (~sat_mask)
            vals = img_f[valid].astype(np.float64)

            if vals.size < min_area_px:
                continue

            pix_mean = float(vals.mean())
            pix_std = float(vals.std())
            if pix_mean <= 0:
                continue

            # Brightness gate
            if pix_mean < bright_min_dn:
                continue

            cv_ratio = pix_std / pix_mean

            candidates.append({
                "mask": valid,
                "area": int(vals.size),
                "cv_pct": cv_ratio * 100.0,
                "ar": ar,
                "fill": fill,
                "thresh": thresh_val,
            })

    if not candidates:
        raise RuntimeError(
            f"No panel region detected: no uniform candidate found by either "
            f"texture-contour or threshold-CV method "
            f"(min_area={min_area_px} px, "
            f"max_area_fraction={max_area_px / total_px:.0%}). "
            "Check that the panel image contains a bright reflectance target."
        )

    best = min(candidates, key=lambda c: (c["cv_pct"], -c["area"]))

    logger.debug(
        "Threshold-CV fallback: %d px (%.1f%% of image), CV=%.1f%%, "
        "AR=%.2f, thresh_uint8=%d",
        best["area"],
        best["area"] / total_px * 100.0,
        best["cv_pct"],
        best["ar"],
        best["thresh"],
    )

    if best["cv_pct"] > _CV_WARNING_PCT:
        logger.warning(
            "Best fallback candidate has high CV=%.1f%% (threshold %.0f%%). "
            "The detected region may not be the actual reflectance panel.",
            best["cv_pct"], _CV_WARNING_PCT,
        )

    return best["mask"]


def trim_dark_intrusions(
    mask: np.ndarray,
    image: np.ndarray,
    sat_dn: float = _SAT_DN,
    dark_frac_threshold: float = 0.02,
) -> np.ndarray:
    """
    Remove black-border and dark-background pixels that leaked into a panel mask.

    Designed for consensus (H-warped) masks that may extend into zero-DN dewarp
    border pixels or visually dark background regions adjacent to the panel.

    Algorithm
    ---------
    1. Compute the fraction of in-mask pixels that are clearly dark
       (DN < 30 % of the 90th-percentile in-mask DN).
    2. If that fraction exceeds *dark_frac_threshold*, apply Otsu thresholding
       on the in-mask pixel histogram to find the bright/dark split.
    3. Keep only the largest connected bright component whose centroid lies
       within 25 % of the image diagonal from the original mask centroid.
    4. If the retained region would be < 30 % of the original mask area the
       operation is aborted and the unmodified mask is returned.

    Parameters
    ----------
    mask : np.ndarray, shape (H, W), bool
        Input panel mask (e.g., H-warped consensus mask).
    image : np.ndarray, shape (H, W)
        Raw band image in DN (uint16 or float32).
    sat_dn : float
        Saturation DN (default 65520).
    dark_frac_threshold : float
        Minimum dark-pixel fraction that triggers trimming (default 0.02).

    Returns
    -------
    np.ndarray, shape (H, W), bool
        Trimmed mask; the original mask is returned when no significant dark
        intrusion is detected or when trimming would be too aggressive.
    """
    if not mask.any():
        return mask

    img_f = image.astype(np.float32)
    in_vals = img_f[mask]

    # Detect dark intrusion: any pixel below 30 % of the bright cluster median
    p90 = float(np.percentile(in_vals, 90))
    if p90 <= 0:
        return mask
    dark_thresh_detect = p90 * 0.30
    dark_frac = float((in_vals < dark_thresh_detect).sum()) / in_vals.size
    if dark_frac < dark_frac_threshold:
        return mask  # no significant intrusion

    logger.info(
        "trim_dark_intrusions: %.1f%% of in-mask pixels are dark (< %.0f DN) — trimming.",
        dark_frac * 100.0, dark_thresh_detect,
    )

    # Otsu split on the in-mask pixel histogram (scaled to uint8)
    p_lo = float(np.percentile(in_vals, 1))
    p_hi = float(np.percentile(in_vals, 99))
    if p_hi <= p_lo:
        return mask
    scaled_u8 = np.clip(
        (in_vals - p_lo) / (p_hi - p_lo) * 255.0, 0, 255
    ).astype(np.uint8)
    otsu_u8, _ = cv2.threshold(scaled_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dn_thresh = p_lo + (float(otsu_u8) / 255.0) * (p_hi - p_lo)
    logger.debug(
        "trim_dark_intrusions: Otsu threshold = %.0f DN (uint8 = %d).",
        dn_thresh, otsu_u8,
    )

    # Strict '>' matches cv2.THRESH_BINARY semantics; with a bimodal {0, bright}
    # histogram Otsu returns 0 and '>= 0' would keep the zero-DN border pixels
    # this function exists to remove.
    bright_mask = mask & (img_f > dn_thresh)
    if not bright_mask.any():
        logger.warning(
            "trim_dark_intrusions: Otsu removed all in-mask pixels — keeping original."
        )
        return mask

    # Connected-component analysis: keep the largest bright component near original centroid
    H_img, W_img = mask.shape
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright_mask.astype(np.uint8)
    )
    if n_labels <= 1:
        return bright_mask

    ys_o, xs_o = np.where(mask)
    orig_cx = float(xs_o.mean())
    orig_cy = float(ys_o.mean())
    orig_area = int(mask.sum())
    max_dist = float(np.hypot(H_img, W_img)) * 0.25

    best_label: int | None = None
    best_area = 0
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < orig_area * 0.10:
            continue
        comp = labels == lbl
        ys_c, xs_c = np.where(comp)
        cx = float(xs_c.mean())
        cy = float(ys_c.mean())
        if np.hypot(cx - orig_cx, cy - orig_cy) <= max_dist and area > best_area:
            best_area = area
            best_label = lbl

    if best_label is None:
        logger.warning(
            "trim_dark_intrusions: no suitable bright component found — keeping original."
        )
        return mask

    result = (labels == best_label)
    retain_pct = float(result.sum()) / orig_area * 100.0
    if retain_pct < 30.0:
        logger.warning(
            "trim_dark_intrusions: only %.0f%% of original mask would be retained — "
            "keeping original.",
            retain_pct,
        )
        return mask

    logger.info(
        "trim_dark_intrusions: %d → %d px (%.0f%% retained).",
        orig_area, int(result.sum()), retain_pct,
    )
    return result


def erode_mask_to_fraction(
    mask: np.ndarray,
    target_fraction: float = 0.80,
    max_iterations: int = 20,
) -> np.ndarray:
    """
    Erode a boolean mask inward until its area is ~target_fraction of original.

    Uses iterative morphological erosion with a 3×3 kernel.  Stops when the
    remaining area drops to or below ``target_fraction × original_area``.

    Parameters
    ----------
    mask : np.ndarray, shape (H, W), dtype bool
        Input boolean mask.
    target_fraction : float
        Target area as fraction of original (e.g. 0.80 = keep 80%).
    max_iterations : int
        Safety cap on erosion iterations.

    Returns
    -------
    np.ndarray, shape (H, W), dtype bool
        Eroded mask.
    """
    original_area = int(mask.sum())
    if original_area == 0:
        return mask

    target_area = original_area * target_fraction
    eroded = mask.astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)

    for _ in range(max_iterations):
        candidate = cv2.erode(eroded, kernel, iterations=1)
        if int(candidate.sum() // 255) <= target_area:
            eroded = candidate
            break
        eroded = candidate
    else:
        # Reached max iterations without hitting target
        logger.debug(
            "Mask erosion: reached max_iterations=%d, area=%d (target=%d)",
            max_iterations, int(eroded.sum() // 255), int(target_area),
        )

    return eroded > 0
