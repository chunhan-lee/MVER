"""In-process pipeline invocation: metadata/panel preview + full run with progress.

Reuses run_pipeline's own functions rather than re-implementing step orchestration.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.services.config import read_ui_settings, results_root
from ui.services.panel_override import polygons_to_mask
from ui.state import DateReviewItem, PanelPolygon, RunConfiguration

logger = logging.getLogger(__name__)

_BANDS = ("Green", "Red", "RedEdge", "NIR")


def _mask_to_quad(band: str, mask: np.ndarray) -> PanelPolygon:
    """Detected mask → rotated 4-corner quad (col, row), matching panel orientation.

    ponytail: minAreaRect rotated rectangle — faithful to the report mask's
    orientation and editable as 4 vertices. Upgrade to approxPolyDP N-gon only
    if panels turn out non-rectangular.
    """
    cnts, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("empty panel mask")
    box = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
    return PanelPolygon(band=band, vertices=tuple((float(x), float(y)) for x, y in box))


# A band whose detected box sits further than this fraction of a panel diagonal
# from the others is a detection failure, not parallax: the panel does not move
# between bands and the lenses are rigidly mounted, so the boxes can only differ
# by the small inter-lens offset. Panel diagonal is ~450 px at this sensor, so
# the tolerance is ~225 px — far above parallax, far below a failed detection.
_POS_OUTLIER_FRAC = 0.5


def _poly_centroid(poly: PanelPolygon) -> tuple[float, float]:
    xs = [x for x, _ in poly.vertices]
    ys = [y for _, y in poly.vertices]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _fix_position_outlier(polygons: dict[str, PanelPolygon]) -> dict[str, PanelPolygon]:
    """Replace a single position-outlier band with the consensus box.

    Exactly one disagreeing band is a detection failure and the other bands are
    a usable majority (the 2026-05-15 before-flight RedEdge is the case this
    exists for). Two or more disagreeing means there is no majority to trust, so
    nothing is changed and the user sees the raw detections — silently
    "correcting" toward a position that might itself be wrong is worse than
    showing the disagreement.

    ponytail: lives here rather than in panel_detection.py because this is the
    only caller and the pipeline path has its own area-based consensus. Move it
    down if the CLI path ever needs the same positional check.
    """
    if len(polygons) < 3:  # need a majority to appeal to
        return polygons
    cents = {b: _poly_centroid(p) for b, p in polygons.items()}
    diag = float(np.median([
        float(np.hypot(max(x for x, _ in p.vertices) - min(x for x, _ in p.vertices),
                       max(y for _, y in p.vertices) - min(y for _, y in p.vertices)))
        for p in polygons.values()]))
    tol = _POS_OUTLIER_FRAC * diag

    med = np.median(np.array(list(cents.values()), dtype=float), axis=0)
    outliers = [b for b, c in cents.items()
                if float(np.hypot(c[0] - med[0], c[1] - med[1])) > tol]
    if len(outliers) != 1:
        if outliers:
            logger.warning("Panel position: %d bands disagree (%s) — no majority, "
                           "leaving all boxes as detected", len(outliers),
                           ", ".join(sorted(outliers)))
        return polygons

    bad = outliers[0]
    # Recompute the centre from the agreeing bands only — the outlier drags the
    # all-band median toward itself, which would offset the replacement box.
    good = [b for b in cents if b != bad]
    gmed = np.median(np.array([cents[b] for b in good], dtype=float), axis=0)
    ref = min(good, key=lambda b: float(np.hypot(cents[b][0] - gmed[0], cents[b][1] - gmed[1])))
    rcx, rcy = cents[ref]
    logger.warning("Panel position outlier: %s detected %.0f px from the other bands "
                   "(tolerance %.0f px) — replaced with the %s box at the consensus centre",
                   bad, float(np.hypot(cents[bad][0] - med[0], cents[bad][1] - med[1])),
                   tol, ref)
    out = dict(polygons)
    out[bad] = PanelPolygon(
        band=bad,
        vertices=tuple((x - rcx + float(gmed[0]), y - rcy + float(gmed[1]))
                       for x, y in polygons[ref].vertices),
    )
    return out


# _fix_position_outlier's replacement box is borrowed geometry (another band's
# shape, shifted to the consensus centre) — it never looks at the outlier
# band's own pixels, so it only ever gets the panel "roughly" right (~70%
# overlap in practice). The window below re-runs detection on that band's own
# image around the borrowed box to recover the real position; small enough to
# exclude unrelated bright objects, wide enough to cover the borrowed box
# being off by more than the true inter-lens offset.
_LOCAL_REFINE_MARGIN_MIN_PX = 150
_LOCAL_REFINE_MARGIN_FACTOR = 1.5


def _refine_outlier_locally(
    fixed: dict[str, PanelPolygon],
    detected: dict[str, PanelPolygon],
    images: dict[str, np.ndarray],
) -> dict[str, PanelPolygon]:
    """Re-detect a replaced band's own panel near its borrowed initial guess.

    Falls back to the borrowed box (`fixed[band]`, unchanged) if nothing
    plausible is found nearby — same fallback contract as the borrowed box
    itself already had, just with a real detection attempt first.
    """
    from pipeline.calibration import detect_panel_region
    from pipeline.calibration.panel_detection import erode_mask_to_fraction

    out = dict(fixed)
    for band, poly in fixed.items():
        if detected.get(band) is poly:
            continue  # untouched by _fix_position_outlier — nothing to refine
        img = images.get(band)
        if img is None:
            continue
        cx, cy = _poly_centroid(poly)
        diag = float(np.hypot(
            max(x for x, _ in poly.vertices) - min(x for x, _ in poly.vertices),
            max(y for _, y in poly.vertices) - min(y for _, y in poly.vertices)))
        half = int(max(_LOCAL_REFINE_MARGIN_MIN_PX, _LOCAL_REFINE_MARGIN_FACTOR * diag))
        H, W = img.shape[:2]
        r0, r1 = max(0, int(cy) - half), min(H, int(cy) + half)
        c0, c1 = max(0, int(cx) - half), min(W, int(cx) + half)
        try:
            crop_mask = erode_mask_to_fraction(
                detect_panel_region(img[r0:r1, c0:c1]), target_fraction=0.80)
            full_mask = np.zeros(img.shape[:2], dtype=bool)
            full_mask[r0:r1, c0:c1] = crop_mask
            out[band] = _mask_to_quad(band, full_mask)
            logger.info(
                "Panel position outlier %s: own panel re-detected within "
                "+/-%dpx of the borrowed box — using it instead", band, half)
        except Exception as exc:
            logger.info(
                "Panel position outlier %s: no panel found within +/-%dpx "
                "of the borrowed box (%s) — keeping borrowed box", band, half, exc)
    return out


def _load_panel_timing(paths: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, PanelPolygon]]:
    """Load one timing's panel images + run detection. Empty dicts if no paths."""
    from pipeline.calibration import detect_panel_region
    from pipeline.calibration.panel_detection import erode_mask_to_fraction

    images: dict[str, np.ndarray] = {}
    polygons: dict[str, PanelPolygon] = {}
    for band, path in paths.items():
        if path is None:
            continue
        img = np.array(Image.open(path)).astype(np.uint16)
        images[band] = img
        try:
            # Erode to 80% so the box the user reviews == the box analysis and
            # the report use. Their confirmed box is then applied verbatim (no
            # second erosion downstream — see calibrate_panel_capture).
            mask = erode_mask_to_fraction(detect_panel_region(img), target_fraction=0.80)
            polygons[band] = _mask_to_quad(band, mask)
        except Exception as exc:  # detection can fail on some bands
            logger.warning("Panel detect failed for %s: %s", band, exc)
    fixed = _fix_position_outlier(polygons)
    return images, _refine_outlier_locally(fixed, polygons, images)


def _apply_albedo_setting(cfg: dict[str, Any]) -> None:
    """Tool-level panel albedo CSV replaces config.yaml's shared default. Both are
    fallbacks: the albedo CSV nearest the images wins (run_pipeline.find_nearest_albedo)."""
    albedo_csv = read_ui_settings().get("panel_albedo_csv")
    if albedo_csv:
        cfg["paths"]["panel_albedo_csv"] = str(albedo_csv)


def band_albedo(csv_path: Path, cfg: dict[str, Any]) -> dict[str, float]:
    """Band-integrated albedo of a panel CSV, exactly as Step 2 reads it.

    Raises whatever load_panel_albedo raises (missing file, wrong columns,
    a band with no samples) — callers show the reason to the user.
    """
    from pipeline.calibration.panel_calibration import load_panel_albedo

    ranges = cfg["panel"]["band_wavelength_ranges"]
    return load_panel_albedo(Path(csv_path), {k: tuple(v) for k, v in ranges.items()})


def load_preview(
    cfg: dict[str, Any],
    date_item: DateReviewItem,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, Any, dict[str, Any], Path | None]:
    """Run Step 1 (+ panel detection for the selected capture) for review.

    Returns ``(metadata_df, panel_info, panel_data, albedo_csv)``.
    ``panel_data`` is ``{"images", "urls", "polys", "detected"}`` for the
    selected capture only — every candidate's DLS is scored (an XMP header
    read, milliseconds) but decoding and detecting all of them would multiply
    the batch preload by the number of panel shots the user happened to take.
    Other captures are loaded on demand by :func:`load_panel_capture`.

    ponytail: the panel review needs metadata + panel images + detected boxes,
    NOT the plot reflectance_dict — computing that would calibrate all captures
    just to draw a metadata screen. Full calibration happens in run_date.
    """
    import run_pipeline as base

    _apply_albedo_setting(cfg)  # show the review page what the run will use
    raw_dir = date_item.raw_dir
    out_dir = date_item.output_dir or (results_root(cfg) / date_item.date)
    metadata_df = base.run_step_1(cfg, raw_dir, out_dir, progress=progress)

    panel_info = base._resolve_panel_for_date(
        cfg, raw_dir, metadata_df=metadata_df,
        capture_key=date_item.panel_capture_key or None,
    )
    date_item.panel_available = panel_info.has_panel
    panel_data: dict[str, Any] = {}
    if panel_info.selected is not None:
        panel_data = load_panel_capture(panel_info.selected)
    return metadata_df, panel_info, panel_data, (
        panel_info.albedo_csv if panel_info.has_panel else None)


def load_panel_capture(capture: Any) -> dict[str, Any]:
    """Decode + detect one panel capture, ready for the editor.

    Returns ``{"images", "urls", "polys", "detected"}``. Boxes belong to this
    photo alone — switching capture means detecting again, never reusing.
    """
    from ui.views.panel_overlay import band_data_urls

    images, polygons = _load_panel_timing(capture.band_paths)
    return {"images": images, "urls": band_data_urls(images),
            "polys": polygons, "detected": dict(polygons)}


# SAM2 (and its numpy-image wrapper) log these once per image with no diagnostic
# value. Drop them entirely — progress comes from ml_step56's "SAM2 segmentation:
# N/M captures" line. ponytail: substring match — widen the tuple if SAM2 adds
# new spam. (Volume was never the focus-slowdown cause; that is OS-level.)
_NOISE = (
    "we assume",                 # "For numpy array image, we assume (HxWxC) format"
    "Image embeddings computed",  # emitted once per capture by SAM2
    "Computing image embeddings",
)


def _run_isolated(cfg: dict[str, Any], date_str: str, kwargs: dict[str, Any],
                  sink: Callable[[str], None]) -> dict[str, Any]:
    """Run one date's pipeline in a dedicated process; stream its logs to `sink`.

    Isolation is the point: in-process, the compute thread shares the GIL/CPU
    with the foreground WebView2 event loop, so a run crawls whenever the window
    is focused. A separate process has its own GIL and scheduling.
    """
    import multiprocessing as mp
    import queue as _queue
    from datetime import datetime
    from pathlib import Path

    from pipeline_worker import run_pipeline_child

    # Wall-clock stream log. The UI widget shows a filtered, timestamp-less tail
    # that dies with the window; this keeps the full record so a run can be
    # correlated against external samplers (CPU/GPU) after the fact.
    stream = None
    out_dir = kwargs.get("date_output_dir")
    if out_dir:
        try:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            stream = open(Path(out_dir) / "ui_stream.log", "w", encoding="utf-8")
        except OSError:
            stream = None

    ctx = mp.get_context("spawn")
    log_q: Any = ctx.Queue()
    res_q: Any = ctx.Queue()
    proc = ctx.Process(target=run_pipeline_child,
                       args=(cfg, date_str, kwargs, log_q, res_q))
    proc.start()

    try:
        while proc.is_alive() or not log_q.empty():
            try:
                record = log_q.get(timeout=0.2)
            except _queue.Empty:
                continue
            msg = record.getMessage()
            if stream is not None:  # unfiltered: the SAM2 "noise" is per-capture timing
                ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.%f")[:-3]
                stream.write(f"{ts} {record.levelname[0]} {msg}\n")
                stream.flush()
            if any(n in msg for n in _NOISE):
                continue  # SAM2 per-image spam; progress comes from "SAM2 segmentation: N/M"
            sink(msg)
    finally:
        if stream is not None:
            stream.close()

    try:
        result = res_q.get(timeout=10)
    except _queue.Empty:
        result = {"error": "pipeline process exited without a result"}
    proc.join(timeout=10)
    return result


def _panel_shape(cfg: dict[str, Any]) -> tuple[int, int]:
    s = cfg.get("sensor", {})
    return int(s.get("image_height_px", 1944)), int(s.get("image_width_px", 2592))


def _split_crop_selections(selections: tuple[str, ...]) -> tuple[list[str], list[str]]:
    bands = [s for s in selections if s in _BANDS]
    vis = [s for s in selections if s not in _BANDS]
    return bands, vis


def run_date(
    cfg: dict[str, Any],
    date_item: DateReviewItem,
    run_config: RunConfiguration,
    progress: Callable[[str], None],
    metadata_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run the full pipeline for one date in a dedicated process (blocking; call
    via a background thread).

    Maps run_config to pipeline flags, applies any panel override, streams the
    pipeline's log lines to `progress`, and captures failure into the date item.
    Runs out-of-process so the UI's foreground event loop can't starve compute.
    """
    _apply_albedo_setting(cfg)

    proc = cfg["processing"]
    cfg["_report_flag_"] = run_config.generate_report
    proc["diagnostic_vi"] = run_config.diagnostic_vi
    vi_list = cfg["output"].setdefault("vegetation_indices", [])
    if run_config.diagnostic_vi not in vi_list:
        vi_list.append(run_config.diagnostic_vi)
    proc["export_plot_crops"] = run_config.export_plot_crops
    if run_config.export_plot_crops:
        bands, vis = _split_crop_selections(run_config.crop_selections)
        proc["export_plot_crops_bands"] = bands
        proc["export_plot_crops_vis"] = vis

    # Panel override: rasterize the (possibly edited) polygons to per-band masks.
    # Before/after are different photos with the panel in different pixel
    # positions, so each timing's masks are built and applied separately.
    shape = _panel_shape(cfg)

    def _masks(positions: dict[str, PanelPolygon]) -> dict[str, np.ndarray] | None:
        if not positions:
            return None
        return {band: polygons_to_mask(poly, shape) for band, poly in positions.items()}

    kwargs = dict(
        steps=[1, 2, 3, 4, 5, 6, 7, 8],
        output_dir=results_root(cfg),
        no_figures=not run_config.generate_report,
        use_ml_canopy=True,
        panel_override_masks=_masks(date_item.panel_positions),
        panel_capture=date_item.panel_capture_key or None,
        metadata_df=metadata_df,
        date_output_dir=date_item.output_dir,
        raw_dir_override=date_item.raw_dir,
    )
    date_item.status = "running"
    try:
        result = _run_isolated(cfg, date_item.date, kwargs, progress)
    except Exception as exc:
        logger.error("Run failed for %s: %s", date_item.date, exc, exc_info=True)
        date_item.status = "failed"
        date_item.failure_reason = str(exc)
        return {"error": str(exc)}
    if "error" in result:
        date_item.status = "failed"
        date_item.failure_reason = str(result["error"])
    else:
        date_item.status = "succeeded"
    return result


def run_batch(
    cfg: dict[str, Any],
    items: list[DateReviewItem],
    run_config: RunConfiguration,
    progress: Callable[[str, str], None],
) -> dict[str, Any]:
    """Run every confirmed date in turn, then combine the successes.

    Reuses `run_date` per date (no step logic re-implemented). A failing date is
    recorded and skipped — the batch continues. `progress(date, message)` streams
    each date's log lines. Returns {"dates": [...per-date...], "combined": [paths]}.

    ponytail: per-date metadata is re-parsed inside run_date (metadata_df=None) —
    skip caching it across the batch; add a metadata_by_date arg if EXIF re-parse
    per date proves too slow.
    """
    from ui.services.combined_output import combine_results

    per_date: list[dict[str, Any]] = []
    succeeded: dict[str, Path] = {}
    for item in items:
        if item.skip:
            progress(item.date, f"=== {item.date} skipped ===")
            continue
        progress(item.date, f"=== {item.date} starting ===")
        result = run_date(cfg, item, run_config, lambda m, d=item.date: progress(d, m))
        per_date.append({
            "date": item.date, "status": item.status,
            "output_dir": item.output_dir, "error": result.get("error"),
        })
        if item.status == "succeeded" and item.output_dir is not None:
            succeeded[item.date] = item.output_dir

    combined = combine_results(succeeded, results_root(cfg)) if succeeded else []
    for p in combined:
        progress("", f"combined -> {p}")
    return {"dates": per_date, "combined": combined}
