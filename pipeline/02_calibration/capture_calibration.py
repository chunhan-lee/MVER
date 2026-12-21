"""
02_calibration/capture_calibration.py
======================================
Per-capture panel calibration with cross-band consensus detection.

This module implements the Step 2.4 calibration strategy:
    1. Load all 4 band images of a single capture.
    2. Apply vignette + DLS correction to each band → X_rel.
    3. Detect the panel region **independently in each band**.
    4. Cross-band consensus validation: if one band's detected position/
       area deviates from the majority, replace its mask with the
       consensus band's mask warped to this band's coordinate system via
       its CalibratedHMatrix (WARP_INVERSE_MAP).
       Falls back to best-contrast-band strategy if <2 bands detect.
    5. For each band: erode mask → exclude saturated pixels → compute
       X_rel stats.  If erosion leaves too few valid pixels, fall back
       to un-eroded mask.  Only skip a band when ALL panel pixels are
       saturated (zero usable pixels).
    6. Fit empirical line coefficients independently for each band.

Panel-distance H-matrix note:
    CalibratedHMatrix is calibrated at far-field (~25 m).  At panel
    distance (~1-2 m) the rotation component is still accurate; the
    translation component carries a ~5-10% scale error due to parallax,
    which is acceptable for a panel spanning hundreds of pixels.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .vignette import build_vignette_map_from_meta, apply_vignette_correction
from .dls_correction import apply_dls_correction_from_meta
from .panel_detection import detect_panel_region, erode_mask_to_fraction, trim_dark_intrusions
from .panel_calibration import (
    PanelCalibResult,
    compute_panel_stats,
    fit_single_panel,
)

logger = logging.getLogger(__name__)

# Default saturation DN for DJI M3M (16-bit, sensor clips at 65520)
_SAT_DN: float = 65520.0

# Warning threshold for panel CV
_CV_WARNING_PCT: float = 15.0

# CV threshold above which the calibration is deemed unreliable and
# cross-band slope estimation is triggered.
_CV_UNRELIABLE_PCT: float = 30.0

# Local re-detection window for a deviating band: the H-warped consensus
# position is only an *initial guess* (the H-matrix carries ~5-10% translation
# error at panel distance — see module docstring), so before accepting it we
# search a small window around it for this band's own panel signal. The
# window must stay small enough to exclude unrelated bright objects, but wide
# enough to cover that translation error.
_LOCAL_SEARCH_MARGIN_MIN_PX: int = 200
_LOCAL_SEARCH_MARGIN_AREA_FACTOR: float = 2.5

# Backward-compatible alias (moved to panel_detection.py)
_erode_mask_to_fraction = erode_mask_to_fraction


def _load_raw_image(path: str | Path) -> np.ndarray:
    """Load a single-band raw TIF as uint16 array."""
    import PIL.Image as PilImage
    return np.array(PilImage.open(Path(path))).astype(np.uint16)


def _preprocess_band(
    raw: np.ndarray,
    band_meta: dict[str, Any],
) -> np.ndarray:
    """Apply vignette + DLS correction to a raw band image → X_rel (float32)."""
    H, W = raw.shape
    vmap = build_vignette_map_from_meta(band_meta, height=H, width=W)
    vignette_corrected = apply_vignette_correction(raw, vmap)
    x_rel = apply_dls_correction_from_meta(vignette_corrected, band_meta)
    return x_rel


def _cross_band_consensus_panel(
    raw_images: dict[str, np.ndarray],
    band_metas: dict[str, dict[str, Any]],
    sat_dn: float = _SAT_DN,
    min_area_px: int = 2000,
    center_thresh_fraction: float = 0.5,
    area_ratio_min: float = 0.5,
    area_ratio_max: float = 2.0,
) -> dict[str, np.ndarray]:
    """Per-band independent panel detection with cross-band consensus validation.

    Each band's detected mask is compared to the median position and area
    of all detections.  Bands that deviate (large center offset or area
    outlier) are re-masked using the consensus band's mask warped into
    the failing band's coordinate system via its CalibratedHMatrix.

    Parameters
    ----------
    raw_images : dict[str, np.ndarray]
        Band name → raw uint16 image.
    band_metas : dict[str, dict]
        Band name → metadata dict (must contain ``CalibratedHMatrix`` key).
    sat_dn : float
        Saturation DN threshold.
    min_area_px : int
        Minimum panel area in pixels for a detection to be valid.
    center_thresh_fraction : float
        Maximum centre-offset allowed, as a fraction of sqrt(median_area).
    area_ratio_min, area_ratio_max : float
        Allowed area range relative to median detected area.

    Returns
    -------
    dict[str, np.ndarray]
        Band → validated bool mask.  Returns **empty dict** when fewer
        than 2 bands detect successfully (caller should fall back to
        single-band strategy).
    """
    # ------------------------------------------------------------------
    # Step 1: detect independently in each band
    # ------------------------------------------------------------------
    # (mask, cx, cy, area)
    detections: dict[str, tuple[np.ndarray, float, float, int]] = {}
    for band, img in raw_images.items():
        try:
            mask = detect_panel_region(img, sat_dn=sat_dn, min_area_px=min_area_px)
            ys, xs = np.where(mask)
            if len(xs) > 0:
                cx, cy = float(xs.mean()), float(ys.mean())
                detections[band] = (mask, cx, cy, int(mask.sum()))
        except RuntimeError:
            logger.warning(
                "Panel detection failed for band %s — will try consensus fallback", band
            )

    if len(detections) < 2:
        logger.warning(
            "Too few bands detected panel (%d / %d) — consensus not possible",
            len(detections), len(raw_images),
        )
        return {}

    # ------------------------------------------------------------------
    # Step 2: compute consensus (median centre and area)
    # ------------------------------------------------------------------
    cx_vals = np.array([d[1] for d in detections.values()])
    cy_vals = np.array([d[2] for d in detections.values()])
    area_vals = np.array([d[3] for d in detections.values()], dtype=float)
    median_cx = float(np.median(cx_vals))
    median_cy = float(np.median(cy_vals))
    median_area = float(np.median(area_vals))
    radius_thresh = center_thresh_fraction * float(np.sqrt(max(median_area, 1.0)))

    # ------------------------------------------------------------------
    # Step 3: classify each band as agreeing or deviating
    # ------------------------------------------------------------------
    agreeing: list[str] = []
    deviating: list[str] = []
    for band, (mask, cx, cy, area) in detections.items():
        dist = float(np.hypot(cx - median_cx, cy - median_cy))
        area_ratio = area / median_area if median_area > 0 else 0.0
        if dist <= radius_thresh and area_ratio_min <= area_ratio <= area_ratio_max:
            agreeing.append(band)
        else:
            deviating.append(band)
            logger.warning(
                "Band %s panel detection deviating: "
                "center_offset=%.1f px (thresh=%.1f px), area_ratio=%.2f "
                "→ consensus override",
                band, dist, radius_thresh, area_ratio,
            )

    # Bands that failed detection entirely also need override
    for band in raw_images:
        if band not in detections:
            deviating.append(band)

    # ------------------------------------------------------------------
    # Step 4: choose reference band from agreeing set (prefer NIR)
    # ------------------------------------------------------------------
    ref_priority = ["NIR", "RedEdge", "Red", "Green"]
    ref_band = next(
        (b for b in ref_priority if b in agreeing),
        agreeing[0] if agreeing else None,
    )
    if ref_band is None:
        logger.warning("No agreeing bands found — consensus fallback not possible")
        return {}

    consensus_mask = detections[ref_band][0]
    logger.info(
        "Panel consensus: %d agreeing %s, %d deviating %s "
        "(ref=%s, median_area=%d px, radius_thresh=%.0f px)",
        len(agreeing), agreeing,
        len(deviating), deviating,
        ref_band, int(median_area), radius_thresh,
    )

    # ------------------------------------------------------------------
    # Step 5: build per-band masks
    #   agreeing → own detected mask
    #   deviating → consensus mask warped to this band's coordinate system
    #
    # cv2.warpPerspective with WARP_INVERSE_MAP applies H directly as the
    # forward map: dst(x,y) = src(H @ [x, y, 1]).
    # H_band maps band-native coords → NIR-aligned coords, so this samples
    # the consensus (NIR-space) mask at the NIR location of each band pixel.
    # ------------------------------------------------------------------
    result: dict[str, np.ndarray] = {b: detections[b][0] for b in agreeing}

    for band in deviating:
        h_mat = band_metas.get(band, {}).get("CalibratedHMatrix")
        band_img = raw_images[band]
        H_img, W_img = band_img.shape[:2]

        if h_mat is not None and band != ref_band:
            warped = cv2.warpPerspective(
                consensus_mask.astype(np.float32),
                h_mat.astype(np.float64),
                (W_img, H_img),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            warped_mask = warped > 0.5
            # Exclude black dewarp border pixels (DN = 0 from warpPerspective fill).
            warped_mask = warped_mask & (band_img > 0)
            # Trim any residual dark-border / dark-background leakage.
            warped_mask = trim_dark_intrusions(warped_mask, band_img, sat_dn=sat_dn)

            # Refine position using the band's own saturation boundary.
            # When the panel clips the sensor in this band, the saturated region
            # centroid near the H-warped mask IS the true panel centre.  Shift
            # the H-warped mask to align with it, correcting residual H-matrix
            # translation error.
            # Only look at saturated pixels LOCAL to the H-warp position (within
            # a ±_LOCAL_SAT_MARGIN px neighbourhood) to avoid being pulled by
            # distant background saturation (e.g. RedEdge vegetation, sky).
            _LOCAL_SAT_MARGIN = 150
            H_img2, W_img2 = band_img.shape[:2]
            ys_warp, xs_warp = np.where(warped_mask)
            n_warp = int(warped_mask.sum())
            if n_warp > 0:
                cy_warp = float(ys_warp.mean())
                cx_warp = float(xs_warp.mean())
                r0 = max(0, int(cy_warp) - _LOCAL_SAT_MARGIN)
                r1 = min(H_img2, int(cy_warp) + _LOCAL_SAT_MARGIN)
                c0 = max(0, int(cx_warp) - _LOCAL_SAT_MARGIN)
                c1 = min(W_img2, int(cx_warp) + _LOCAL_SAT_MARGIN)
                local_sat = (band_img[r0:r1, c0:c1] >= sat_dn)
                n_local_sat = int(local_sat.sum())
                if n_local_sat >= min_area_px:
                    ys_ls, xs_ls = np.where(local_sat)
                    dx = int(round(float(xs_ls.mean() + c0) - cx_warp))
                    dy = int(round(float(ys_ls.mean() + r0) - cy_warp))
                    if abs(dx) < 100 and abs(dy) < 100:
                        warped_mask = np.roll(warped_mask, (dy, dx), axis=(0, 1))
                        logger.info(
                            "Band %s: H-warp mask shifted (%+d, %+d) px "
                            "via local saturation centroid refinement "
                            "(%d local sat px).",
                            band, dx, dy, n_local_sat,
                        )
                    else:
                        logger.warning(
                            "Band %s: local saturation centroid offset (%+d, %+d) px "
                            "exceeds limit (100 px) — keeping H-warp as-is.",
                            band, dx, dy,
                        )

            # The H-warped (and possibly saturation-shifted) mask is only an
            # *initial guess* — the H-matrix's parallax error at panel
            # distance is real even after that shift. Search a small window
            # around it for this band's own panel signal before accepting
            # the guess outright; fall back to it only if nothing plausible
            # is found nearby.
            local_mask = None
            ys_i, xs_i = np.where(warped_mask)
            if len(xs_i) > 0:
                cx_i, cy_i = float(xs_i.mean()), float(ys_i.mean())
                half = int(max(
                    _LOCAL_SEARCH_MARGIN_MIN_PX,
                    _LOCAL_SEARCH_MARGIN_AREA_FACTOR * np.sqrt(max(median_area, 1.0)),
                ))
                r0s, r1s = max(0, int(cy_i) - half), min(H_img, int(cy_i) + half)
                c0s, c1s = max(0, int(cx_i) - half), min(W_img, int(cx_i) + half)
                try:
                    crop_mask = detect_panel_region(
                        band_img[r0s:r1s, c0s:c1s], sat_dn=sat_dn, min_area_px=min_area_px,
                    )
                    area_ratio_local = (
                        int(crop_mask.sum()) / median_area if median_area > 0 else 0.0
                    )
                    if area_ratio_min <= area_ratio_local <= area_ratio_max:
                        local_mask = np.zeros_like(warped_mask)
                        local_mask[r0s:r1s, c0s:c1s] = crop_mask
                    else:
                        logger.info(
                            "Band %s: local re-detection near H-warp guess rejected "
                            "(area_ratio=%.2f outside [%.2f, %.2f]) — keeping H-warp mask",
                            band, area_ratio_local, area_ratio_min, area_ratio_max,
                        )
                except RuntimeError:
                    logger.info(
                        "Band %s: no panel found within +/-%dpx of H-warp guess — "
                        "keeping H-warp mask",
                        band, half,
                    )

            if local_mask is not None:
                result[band] = local_mask
                logger.info(
                    "Band %s: real panel re-detected near H-warp initial guess "
                    "(ref=%s) — using own detection instead of consensus copy",
                    band, ref_band,
                )
            else:
                result[band] = warped_mask
                logger.info(
                    "Band %s: panel mask replaced via consensus (ref=%s, H-warp applied)",
                    band, ref_band,
                )
        else:
            result[band] = consensus_mask.copy()
            logger.info(
                "Band %s: panel mask replaced via consensus (ref=%s, direct copy)",
                band, ref_band,
            )

    return result


def _select_best_detection_band(
    raw_images: dict[str, np.ndarray],
    sat_dn: float = _SAT_DN,
) -> str:
    """Select the band with best contrast for panel detection.

    Scoring: ``dynamic_range × (1 - saturation_ratio)``.
    Dynamic range is measured as the p99-p1 spread of non-saturated pixels.
    Bands with lower saturation and higher contrast score higher.

    Parameters
    ----------
    raw_images : dict[str, ndarray]
        Band name → raw uint16 image.
    sat_dn : float
        Saturation DN threshold.

    Returns
    -------
    str
        Name of the best band for detection.
    """
    scores: dict[str, float] = {}
    for band, img in raw_images.items():
        n_total = img.size
        n_sat = int((img >= sat_dn).sum())
        sat_ratio = n_sat / n_total

        non_sat = img[img < sat_dn].astype(np.float64)
        if non_sat.size == 0:
            scores[band] = -1.0
            continue

        p1 = float(np.percentile(non_sat, 1))
        p99 = float(np.percentile(non_sat, 99))
        dynamic_range = p99 - p1
        scores[band] = dynamic_range * (1.0 - sat_ratio)

    best = max(scores, key=lambda b: scores[b])
    logger.info(
        "Best-contrast band for panel detection: %s "
        "(scores: %s)",
        best,
        ", ".join(f"{b}={s:.0f}" for b, s in sorted(scores.items())),
    )
    return best


def calibrate_panel_capture(
    band_paths: dict[str, str | Path],
    band_metas: dict[str, dict[str, Any]],
    albedo_dict: dict[str, float],
    sat_dn: float = _SAT_DN,
    min_area_px: int = 2000,
    detection_band: str | None = None,
    override_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, PanelCalibResult]:
    """
    Per-capture panel calibration using best-contrast-band detection.

    Strategy:
      1. Load raw image and apply vignette + DLS → X_rel for each band.
      2. Select the band with best contrast (or use *detection_band* if
         given) and run panel detection on it.
      3. Apply the reference mask to every band.
      4. Per-band: erode mask to 80 % → exclude saturated pixels.
         If too few valid pixels remain after erosion, fall back to the
         un-eroded mask.  Only skip a band when zero usable pixels remain.
      5. Compute X_rel statistics and fit empirical line coefficients.

    Band alignment is **skipped** for panel images (parallax at ~1-2 m).

    Parameters
    ----------
    band_paths : dict[str, Path]
        Band name → path to panel TIF.
    band_metas : dict[str, dict]
        Band name → metadata dict.
    albedo_dict : dict[str, float]
        Band name → known panel albedo value.
    sat_dn : float
        Saturation DN threshold (default 65520).
    min_area_px : int
        Minimum panel area in pixels.
    detection_band : str or None
        Force a specific band for detection.  If *None* (default), the
        best-contrast band is selected automatically.

    Returns
    -------
    dict[str, PanelCalibResult]
        Band name → calibration result with slope, intercept, and QC stats.

    Raises
    ------
    RuntimeError
        If panel detection fails on the reference band.
    """
    # --- Validate detection_band early (before loading images) ---
    if detection_band is not None and detection_band not in band_paths:
        raise ValueError(
            f"Detection band '{detection_band}' not found in band_paths. "
            f"Available bands: {list(band_paths.keys())}"
        )

    # --- Step 1: Load raw images and compute X_rel ---
    raw_images: dict[str, np.ndarray] = {}
    x_rel_images: dict[str, np.ndarray] = {}
    for band, path in band_paths.items():
        raw_images[band] = _load_raw_image(path)
        x_rel_images[band] = _preprocess_band(raw_images[band], band_metas[band])

    # --- Step 2: Cross-band consensus panel detection ---
    # Attempt to detect independently in every band; validate by consensus.
    # Falls back to single best-contrast-band detection when <2 bands succeed.
    if override_masks is not None:
        # UI-supplied manual panel masks bypass detection entirely.
        consensus_masks = override_masks
    elif detection_band is None:
        consensus_masks = _cross_band_consensus_panel(
            raw_images, band_metas, sat_dn=sat_dn, min_area_px=min_area_px,
        )
    else:
        consensus_masks = {}  # forced single-band mode below

    if consensus_masks:
        # Use the NIR (or best available) agreeing mask as the shared reference
        # for any band that somehow wasn't included in the consensus result.
        _ref_priority = ["NIR", "RedEdge", "Red", "Green"]
        _fallback_ref = next(
            (b for b in _ref_priority if b in consensus_masks),
            next(iter(consensus_masks.values()), None),
        )
        reference_mask = consensus_masks[_fallback_ref] if _fallback_ref else None
        reference_band = _fallback_ref or "consensus"  # used in per-band log messages
    else:
        # Fallback: single-band best-contrast detection applied to all bands
        reference_band = detection_band or _select_best_detection_band(raw_images, sat_dn)
        try:
            reference_mask = detect_panel_region(
                image=raw_images[reference_band],
                sat_dn=sat_dn,
                min_area_px=min_area_px,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"Panel detection failed on reference band {reference_band}: {exc}"
            ) from exc
        logger.info(
            "Panel detected on reference band %s: %d px.",
            reference_band, int(reference_mask.sum()),
        )

    if reference_mask is None:
        raise RuntimeError("Panel detection failed: no usable mask from any band.")

    # --- Step 3: Per-band calibration using per-band validated masks ---
    results: dict[str, PanelCalibResult] = {}

    for band in band_paths:
        if band not in albedo_dict:
            logger.warning("Band %s not in albedo_dict; skipping.", band)
            continue

        # Per-band mask: consensus-validated mask if available, else shared reference
        band_mask = consensus_masks.get(band, reference_mask)

        # Check saturation in this band's panel region
        raw_in_mask = raw_images[band][band_mask]
        n_total_mask = int(band_mask.sum())
        n_sat = int((raw_in_mask >= sat_dn).sum())
        sat_pct = n_sat / n_total_mask * 100.0 if n_total_mask > 0 else 0.0

        if sat_pct > 0:
            logger.info(
                "Band %s: %.1f%% of panel pixels saturated (%d / %d).",
                band, sat_pct, n_sat, n_total_mask,
            )

        # Erode to 80% to drop edge uncertainty — UNLESS a UI-supplied manual mask
        # is in use: that box is already the user-confirmed final region, so
        # eroding it again would make analysis disagree with what they reviewed.
        if override_masks is not None:
            eroded_mask = band_mask
        else:
            eroded_mask = erode_mask_to_fraction(band_mask, target_fraction=0.80)
        xrel = x_rel_images[band]

        # Valid pixels = eroded mask, non-NaN, non-saturated
        valid_mask = eroded_mask & ~np.isnan(xrel) & (raw_images[band] < sat_dn)

        if valid_mask.sum() < min_area_px:
            # Fall back to un-eroded mask (preserves non-saturated edge pixels)
            valid_mask = band_mask & ~np.isnan(xrel) & (raw_images[band] < sat_dn)
            if valid_mask.sum() > 0:
                logger.warning(
                    "Band %s: eroded mask left only %d valid px; "
                    "using un-eroded mask (%d valid px).",
                    band,
                    int((eroded_mask & ~np.isnan(xrel)
                         & (raw_images[band] < sat_dn)).sum()),
                    int(valid_mask.sum()),
                )
            else:
                # All panel pixels saturated — last resort: include them
                valid_mask = band_mask & ~np.isnan(xrel)
                if valid_mask.sum() == 0:
                    logger.error(
                        "Band %s: zero usable panel pixels. Skipping.", band,
                    )
                    continue
                logger.warning(
                    "Band %s: ALL panel pixels saturated — including "
                    "them for calibration. Slope will be a lower bound.",
                    band,
                )

        # Panel statistics in X_rel space
        stats = compute_panel_stats(xrel, valid_mask)

        # Quality check
        if stats["cv_pct"] > _CV_WARNING_PCT:
            logger.warning(
                "Band %s: panel X_rel CV = %.1f%% (threshold %.0f%%). "
                "Check panel uniformity.",
                band, stats["cv_pct"], _CV_WARNING_PCT,
            )

        # Fit empirical line
        slope, intercept = fit_single_panel(stats["mean"], albedo_dict[band])

        logger.info(
            "Band %s [ref=%s]: albedo=%.4f  X_rel_mean=%.5f  slope=%.4f  "
            "CV=%.1f%%  N=%d px  sat=%.1f%%",
            band, reference_band, albedo_dict[band], stats["mean"],
            slope, stats["cv_pct"], stats["count"], sat_pct,
        )

        results[band] = PanelCalibResult(
            band=band,
            capture_key="",
            slope=slope,
            intercept=intercept,
            panel_albedo=albedo_dict[band],
            panel_x_rel_mean=stats["mean"],
            panel_pixel_count=stats["count"],
            panel_cv_pct=stats["cv_pct"],
            panel_saturation_pct=sat_pct,
        )

    # --- Step 4: Cross-band slope estimation for degraded bands ---
    results = _estimate_degraded_slopes(results, albedo_dict)

    return results


def _estimate_degraded_slopes(
    results: dict[str, PanelCalibResult],
    albedo_dict: dict[str, float],
) -> dict[str, PanelCalibResult]:
    """
    Replace unreliable slopes with estimates from reliable bands.

    A band is considered unreliable when its CV exceeds
    ``_CV_UNRELIABLE_PCT`` AND it has heavy saturation (high CV often
    correlates with saturation-induced edge-pixel bias).

    Estimation method: the slope for the degraded band is set to the
    median slope of reliable bands, scaled by the ratio of albedos:

        estimated_slope = median(reliable_slopes) × (albedo_d / median(reliable_albedos))

    Since all bands share roughly the same panel albedo (~0.54),
    this simplifies to approximately the median of reliable slopes.
    """
    reliable: list[tuple[str, float, float]] = []  # (band, slope, albedo)
    degraded: list[str] = []

    for band, r in results.items():
        if r.panel_cv_pct > _CV_UNRELIABLE_PCT:
            degraded.append(band)
        else:
            reliable.append((band, r.slope, albedo_dict.get(band, r.panel_albedo)))

    if not degraded or not reliable:
        return results

    reliable_slopes = [s for _, s, _ in reliable]
    reliable_albedos = [a for _, _, a in reliable]
    median_slope = float(np.median(reliable_slopes))
    median_albedo = float(np.median(reliable_albedos))

    updated = dict(results)
    for band in degraded:
        old = results[band]
        band_albedo = albedo_dict.get(band, old.panel_albedo)
        # Scale by albedo ratio (usually ~1.0 since all bands ≈ 0.54)
        estimated_slope = median_slope * (band_albedo / median_albedo) if median_albedo > 0 else median_slope
        estimated_x_rel = band_albedo / estimated_slope if estimated_slope > 0 else 0.0

        logger.warning(
            "Band %s: calibration unreliable (CV=%.1f%%). "
            "Replacing slope %.2f → %.4f (estimated from %d reliable bands: %s). "
            "Estimated X_rel_mean=%.5f.",
            band, old.panel_cv_pct, old.slope, estimated_slope,
            len(reliable), [b for b, _, _ in reliable],
            estimated_x_rel,
        )

        updated[band] = PanelCalibResult(
            band=old.band,
            capture_key=old.capture_key,
            slope=estimated_slope,
            intercept=old.intercept,
            panel_albedo=old.panel_albedo,
            panel_x_rel_mean=estimated_x_rel,
            panel_pixel_count=old.panel_pixel_count,
            panel_cv_pct=old.panel_cv_pct,
            panel_saturation_pct=old.panel_saturation_pct,
        )

    return updated
