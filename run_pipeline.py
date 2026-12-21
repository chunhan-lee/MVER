"""
run_pipeline.py — MVER (Multispectral Vegetation Index Extractor from Raw images)
===============================================================
Main entry point for the full analysis pipeline.

Usage examples:
    # Full pipeline for a single date (default: includes figures + report + log)
    python run_pipeline.py --config config.yaml --date 20250506

    # Run specific steps only
    python run_pipeline.py --config config.yaml --date 20250506 --steps 1,2,3

    # Override output directory
    python run_pipeline.py --config config.yaml --date 20250506 --output ./my_results

    # Batch processing multiple dates
    python run_pipeline.py --config config.yaml --date 20250506,20250510

    # Dry-run to verify configuration without executing
    python run_pipeline.py --config config.yaml --date 20250506 --dry-run

    # Verbose logging
    python run_pipeline.py --config config.yaml --date 20250506 --log-level DEBUG

    # Pipeline + figures only (no report)
    python run_pipeline.py --config config.yaml --date 20250506 --no-report

    # Pipeline only (no figures, no report)
    python run_pipeline.py --config config.yaml --date 20250506 --no-report --no-figures

Pipeline Steps
--------------
    1. Metadata extraction (EXIF/XMP parsing)
    2. Radiometric calibration (Dewarp → Vignette → DLS → Empirical Line)
    3. Geolocation (Footprint + VZA filter + GeoDataFrame)
    4. Plot selection (Spatial match + Representative selection)
    5. Plot extraction (Pixel extraction + Vegetation masking + Output A)
    6. Vegetation index calculation
    7. Quality control (Image + Plot level)
    8. Output assembly (CSV + GeoPackage + Run log)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Valid pipeline step numbers
ALL_STEPS = [1, 2, 3, 4, 5, 6, 7, 8]

STEP_NAMES = {
    1: "Metadata Extraction",
    2: "Radiometric Calibration",
    3: "Geolocation & Filtering",
    4: "Plot Selection",
    5: "Plot Extraction & Masking",
    6: "Vegetation Index Calculation",
    7: "Quality Control",
    8: "Output Assembly",
}


# ======================================================================
# CLI Argument Parsing
# ======================================================================

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed namespace with config, date, steps, output, etc.
    """
    parser = argparse.ArgumentParser(
        description="MVER: Multispectral Vegetation Index Extractor from Raw images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Steps:\n"
            "  1  Metadata extraction\n"
            "  2  Radiometric calibration\n"
            "  3  Geolocation & filtering\n"
            "  4  Plot selection\n"
            "  5  Plot extraction & masking\n"
            "  6  Vegetation index calculation\n"
            "  7  Quality control\n"
            "  8  Output assembly\n"
        ),
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="Path to config YAML file (default: config.yaml)",
    )
    parser.add_argument(
        "--date", type=str, default=None,
        help=(
            "Flight date(s) in YYYYMMDD format. "
            "Multiple dates separated by commas (e.g. 20250506,20250510). "
            "Use --all-dates to run all known flight dates."
        ),
    )
    parser.add_argument(
        "--steps", type=str, default=",".join(str(s) for s in ALL_STEPS),
        help="Comma-separated step numbers to run (default: all 1-8)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Override output directory from config",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate configuration and print plan without executing",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    parser.add_argument(
        "--no-figures", action="store_true", dest="no_figures",
        help=(
            "Suppress diagnostic figure generation. "
            "By default figures are always generated."
        ),
    )
    parser.add_argument(
        "--no-report", action="store_true", dest="no_report",
        help=(
            "Suppress HTML quality report generation. "
            "By default a report (with figures) is always generated. "
            "Implies --no-figures unless --no-figures is explicitly omitted."
        ),
    )
    parser.add_argument(
        "--plot-ids", type=str, default="",
        help=(
            "Optional comma-separated plot IDs for focused extraction "
            "verification (e.g. 1017,1018,1024). "
            "When provided, Step 5/6 uses only these plots."
        ),
    )
    parser.add_argument(
        "--camera", choices=["auto", "dji_m3m", "micasense_altum"], default="auto",
        help=(
            "Camera of the raw images. 'auto' (default) reads it from the file names and the "
            "EXIF Make of the first image of each date folder."
        ),
    )
    parser.add_argument(
        "--no-sam2", action="store_true", dest="no_sam2",
        help=(
            "Disable YOLO-rotation v5 + SAM2 ML canopy segmentation. "
            "Falls back to geometry-only polygon projection (original Step 5/6). "
            "By default, ML canopy extraction is the primary method."
        ),
    )
    parser.add_argument(
        "--panel-capture", type=str, default=None, dest="panel_capture",
        help=(
            "Calibrate with this panel capture, given as its filename prefix "
            "(e.g. DJI_20260416150345_0005). Default: the capture whose DLS "
            "irradiance sits closest to the flight's."
        ),
    )
    parser.add_argument(
        "--panel-dls-from-flight", action="store_true", dest="panel_dls_from_flight",
        help=(
            "Calibrate the panel using the flight captures' median DLS irradiance "
            "instead of the panel image's own reading. Use when the DLS was "
            "shadowed or covered during the panel capture (the pipeline logs a "
            "DLS irradiance mismatch). Writes DLS_OVERRIDE_WARNING.txt into the "
            "date's output folder."
        ),
    )
    parser.add_argument(
        "--all-dates", action="store_true", dest="all_dates",
        help="Run all known flight dates (overrides --date).",
    )
    parser.add_argument(
        "--export-crops", action="store_true", dest="export_crops",
        help=(
            "Export representative per-plot band/VI crop PNGs with SAM2 mask "
            "overlay to ml_canopy_segment/plot_crops/ during Step 5/6."
        ),
    )
    parser.add_argument(
        "--crop-bands", type=str, default=None,
        help=(
            "Comma-separated bands to export (default from config, e.g. NIR,Red). "
            "Pass 'none' to export no bands (VI-only)."
        ),
    )
    parser.add_argument(
        "--crop-vis", type=str, default=None,
        help="Comma-separated vegetation indices to export (default from config, e.g. NDVI,GNDVI).",
    )
    parser.add_argument(
        "--only-crops", action="store_true", dest="only_crops",
        help=(
            "Post-hoc mode: run only what's needed to produce plot crop exports "
            "(Steps 1-6, --export-crops, no figures/report/QC/CSV output)."
        ),
    )
    return parser.parse_args(argv)


ALL_FLIGHT_DATES = [
    "20250425", "20250428", "20250506", "20250512", "20250520",
    "20250603", "20250610", "20250618", "20250625", "20250701",
]


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate config YAML.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Config dictionary.

    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If YAML parsing fails.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file is empty: {config_path}")
    return cfg


def _parse_steps(steps_str: str) -> list[int]:
    """Parse comma-separated step string into sorted list of integers.

    Args:
        steps_str: e.g. "1,2,3" or "1-5" or "1,3-5,8".

    Returns:
        Sorted list of unique step numbers.

    Raises:
        ValueError: If any step number is invalid.
    """
    result: set[int] = set()
    for part in steps_str.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            for s in range(int(lo), int(hi) + 1):
                result.add(s)
        else:
            result.add(int(part))
    invalid = result - set(ALL_STEPS)
    if invalid:
        raise ValueError(
            f"Invalid step number(s): {sorted(invalid)}. "
            f"Valid steps: {ALL_STEPS}"
        )
    return sorted(result)


def _parse_dates(date_str: str) -> list[str]:
    """Parse comma-separated date string into list of date strings.

    Args:
        date_str: e.g. "20250506" or "20250506,20250510".

    Returns:
        List of date strings.
    """
    return [d.strip() for d in date_str.split(",") if d.strip()]


def _parse_plot_ids(plot_ids_str: str) -> set[str]:
    """Parse comma-separated plot ids into a normalized string set."""
    if not plot_ids_str:
        return set()
    return {
        token.strip() for token in plot_ids_str.split(",")
        if token.strip()
    }


def _date_to_folder_name(date_str: str) -> str:
    """Convert YYYYMMDD to folder name YYYY-MM-DD.

    Args:
        date_str: Date in YYYYMMDD format.

    Returns:
        Date in YYYY-MM-DD format.
    """
    if len(date_str) == 8 and date_str.isdigit():
        return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    return date_str


def _resolve_raw_dir(cfg: dict, date_str: str) -> Path:
    """Resolve raw image directory for a flight date.

    Args:
        cfg: Config dictionary.
        date_str: YYYYMMDD date string.

    Returns:
        Path to raw images folder.
    """
    base = Path(cfg["paths"]["raw_images_dir"])
    folder_name = _date_to_folder_name(date_str)
    return base / folder_name


def _resolve_output_dir(cfg: dict, override: Optional[Path] = None) -> Path:
    """Resolve output directory.

    Args:
        cfg: Config dictionary.
        override: CLI override path.

    Returns:
        Output directory Path.
    """
    if override is not None:
        return override
    return Path(cfg["paths"]["output_dir"])


# ======================================================================
# Panel & Basemap Auto-Resolution (Multi-Date Support)
# ======================================================================

_BAND_SUFFIX_MAP = {
    "Green": "MS_G", "Red": "MS_R",
    "RedEdge": "MS_RE", "NIR": "MS_NIR",
}


def _scan_band_tifs(directory: Path) -> dict[str, Path]:
    """Find one TIF per band in *directory*.

    Returns:
        {band_name: Path} for bands found.
    """
    band_paths: dict[str, Path] = {}
    if not directory.is_dir():
        return band_paths
    for band, suffix in _BAND_SUFFIX_MAP.items():
        files = list(directory.glob(f"DJI_*_{suffix}.TIF"))
        if files:
            band_paths[band] = files[0]
    return band_paths


@dataclass
class PanelInfo:
    """The panel captures found for a flight date, and which one is in use."""

    candidates: tuple["PanelCapture", ...]
    """Every usable panel capture, in time order (see panel_selection)."""
    selected: Optional["PanelCapture"]
    """The capture calibration will use. None when there is no panel."""
    albedo_csv: Path
    """Path to the panel albedo CSV used."""
    has_panel: bool
    """True if at least one complete panel capture was found."""
    rejected: tuple[str, ...] = ()
    """Human-readable reasons for panel files that were dropped."""

    @property
    def summary(self) -> str:
        """One line for the log, dry-run banner and report."""
        if not self.has_panel or self.selected is None:
            return "No panel images - reflectance correction skipped"
        extra = (f" (selected from {len(self.candidates)} candidates)"
                 if len(self.candidates) > 1 else "")
        return f"{self.selected.describe()}{extra}"


ALBEDO_PATTERNS = ("panel_albedo.csv", "serial_data_*.csv")


def find_nearest_albedo(raw_dir: Path) -> Optional[Path]:
    """The panel albedo CSV closest to this date's images, or None.

    Looks in the date folder, then the raw root one level up, and stops there:
    any higher could reach a sibling dataset's panel. Before this, a single
    tool-level UI setting served every dataset, and HAL 2025 ran with the BBG
    2026 panel's albedo (2026-09-25, ~6 % low in every band, invisible in NDVI).

    Raises:
        ValueError: more than one candidate in the same folder -- ambiguous,
            so it is refused rather than guessed.
    """
    for folder in (raw_dir, raw_dir.parent):
        hits = sorted({p for pat in ALBEDO_PATTERNS for p in folder.glob(pat) if p.is_file()})
        if len(hits) > 1:
            raise ValueError(
                f"More than one panel albedo CSV in {folder}: "
                f"{', '.join(h.name for h in hits)} -- keep exactly one."
            )
        if hits:
            return hits[0]
    return None


def _resolve_panel_for_date(
    cfg: dict,
    raw_dir: Path,
    metadata_df: Optional[pd.DataFrame] = None,
    capture_key: Optional[str] = None,
) -> PanelInfo:
    """Find this date's panel captures and choose the one to calibrate with.

    Folder layout under ``refl_panel/`` is irrelevant — before/after/between
    come from each capture's timestamp against the flight. See
    ``panel_selection`` for why (folder names have been wrong in practice).

    Args:
        cfg: Pipeline configuration.
        raw_dir: Raw image directory for this date.
        metadata_df: Step 1 output, for the flight's median DLS irradiance.
            Without it candidates are listed but not scored, and the first
            non-between candidate is selected (the dry-run path).
        capture_key: Force this capture (filename prefix) instead of the
            scored default. Unknown keys fall back to the default with a
            warning rather than failing the run.

    Returns:
        PanelInfo with the candidates, the selection and the albedo CSV.
    """
    from pipeline.calibration import panel_selection as ps

    candidates, rejected = ps.discover_candidates(raw_dir)

    if metadata_df is not None and candidates:
        flight_median = {
            band: float(pd.to_numeric(metadata_df[col], errors="coerce").median())
            for band, col in (("Green", "green_Irradiance"), ("Red", "red_Irradiance"),
                              ("RedEdge", "re_Irradiance"), ("NIR", "nir_Irradiance"))
            if col in metadata_df.columns
        }
        if len(flight_median) == 4:
            candidates = ps.score_candidates(candidates, flight_median)

    selected = ps.pick_default(candidates, ps._capture_times(raw_dir))
    if capture_key:
        forced = next((c for c in candidates if c.key == capture_key), None)
        if forced is None:
            logger.warning(
                "Requested panel capture %r not found; using %s instead. "
                "Available: %s", capture_key,
                selected.key if selected else "none",
                ", ".join(c.key for c in candidates) or "(none)",
            )
        else:
            selected = forced

    has_panel = selected is not None

    # Albedo CSV: nearest to the data first, then the shared (config/UI) fallback
    shared_csv = Path(cfg["paths"].get("panel_albedo_csv", ""))
    albedo_csv = find_nearest_albedo(raw_dir) or shared_csv

    if has_panel and not albedo_csv.is_file():
        logger.warning(
            "Panel images found but no albedo CSV in %s, %s or at %s - "
            "reflectance correction will be skipped.",
            raw_dir, raw_dir.parent, shared_csv,
        )
        has_panel = False
        selected = None

    return PanelInfo(
        candidates=tuple(candidates),
        selected=selected,
        albedo_csv=albedo_csv,
        has_panel=has_panel,
        rejected=tuple(rejected),
    )


def _resolve_panel_paths_from_info(
    panel_info: PanelInfo,
) -> Optional[dict[str, dict[str, Path]]]:
    """Selected capture's band paths, in the shape the diagnostic figures want."""
    if not panel_info.has_panel or panel_info.selected is None:
        return None
    return {panel_info.selected.label: dict(panel_info.selected.band_paths)}


def _resolve_basemap(cfg: dict, date_str: str) -> Optional[Path]:
    """Smart basemap selection for a flight date.

    Rules:
        1. Single basemap in directory → use it for all dates.
        2. Multiple basemaps with dates in filenames → pick same date
           or nearest date.
        3. Multiple basemaps without dates → pick alphabetically first
           RGB image (3-band preferred over multispectral).

    Args:
        cfg: Pipeline config.
        date_str: YYYYMMDD date string.

    Returns:
        Path to basemap GeoTIFF or None.
    """
    import re

    basemap_dir = cfg["paths"].get("basemap_dir", "")
    if not basemap_dir:
        return None
    basemap_dir_path = Path(basemap_dir)
    if not basemap_dir_path.is_dir():
        return None

    candidates = sorted(basemap_dir_path.glob("*.tif"))
    if not candidates:
        return None

    # Single basemap → use it directly
    if len(candidates) == 1:
        return candidates[0]

    # Multiple basemaps — try date matching first
    date_pattern = re.compile(r"(\d{4})-?(\d{2})-?(\d{2})")
    dated: list[tuple[str, Path]] = []  # (YYYYMMDD, path)
    undated: list[Path] = []

    for p in candidates:
        m = date_pattern.search(p.stem)
        if m:
            d = m.group(1) + m.group(2) + m.group(3)
            dated.append((d, p))
        else:
            undated.append(p)

    if dated:
        # Exact match
        for d, p in dated:
            if d == date_str:
                return p
        # Nearest date
        try:
            target = int(date_str)
            nearest = min(dated, key=lambda x: abs(int(x[0]) - target))
            logger.info(
                "No exact basemap for %s - using nearest date: %s",
                date_str, nearest[1].name,
            )
            return nearest[1]
        except (ValueError, TypeError):
            pass

    # Undated or fallback: prefer 3-band (RGB) images
    all_remaining = undated if undated else [p for _, p in dated]
    rgb_candidates: list[Path] = []
    other_candidates: list[Path] = []

    for p in all_remaining:
        try:
            import rasterio
            with rasterio.open(p) as ds:
                if ds.count == 3:
                    rgb_candidates.append(p)
                else:
                    other_candidates.append(p)
        except Exception:
            other_candidates.append(p)

    pick = (rgb_candidates or other_candidates or all_remaining)[0]
    logger.info("Using basemap (alphabetical pick): %s", pick.name)
    return pick


# ======================================================================
# Image Loading Helpers
# ======================================================================

def _load_raw_image(path: Path) -> np.ndarray:
    """Load a single-band raw TIF as uint16 array.

    Args:
        path: Path to TIF file.

    Returns:
        2D uint16 ndarray.
    """
    import PIL.Image as PilImage
    return np.array(PilImage.open(path)).astype(np.uint16)


def _group_captures_from_metadata(
    metadata_df: pd.DataFrame,
    raw_dir: Path,
) -> dict[str, dict[str, Path]]:
    """Group raw image paths by capture index from metadata DataFrame.

    Args:
        metadata_df: Metadata with capture_idx column.
        raw_dir: Directory containing TIF files.

    Returns:
        {capture_idx: {band_name: Path}}.
    """
    from pipeline.metadata.parser import band_key_from_filename

    tif_files = sorted(raw_dir.glob("DJI_*_MS_*.TIF"))
    captures: dict[str, dict[str, Path]] = defaultdict(dict)

    for fp in tif_files:
        band_key = band_key_from_filename(fp.name)
        if band_key is None:
            continue
        parts = fp.stem.split("_")
        cap_idx = parts[2] if len(parts) >= 4 else fp.stem
        captures[cap_idx][band_key] = fp

    return dict(captures)


def _build_camera_params_for_capture(
    row: pd.Series,
    cfg: dict,
) -> "CameraParams":
    """Build CameraParams from a metadata row + config.

    Args:
        row: One row from metadata_df (Series).
        cfg: Config dict.

    Returns:
        CameraParams frozen dataclass instance.
    """
    from pipeline.plot_extraction import CameraParams, grid_yaw_deg

    # Dewarp-corrected intrinsics (if available)
    principal_cx = row.get("dewarp_cx")
    principal_cy = row.get("dewarp_cy")
    focal_length_x = row.get("dewarp_fx")
    focal_length_y = row.get("dewarp_fy")

    # Adjust for CalibratedOpticalCenter offset
    nir_ocx = row.get("nir_CalibratedOpticalCenterX")
    nir_ocy = row.get("nir_CalibratedOpticalCenterY")
    if principal_cx is not None and nir_ocx is not None:
        principal_cx = principal_cx + nir_ocx
    if principal_cy is not None and nir_ocy is not None:
        principal_cy = principal_cy + nir_ocy

    # Convert None / NaN to None
    def _none_if_nan(v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            if np.isnan(float(v)):
                return None
        except (TypeError, ValueError):
            return None
        return float(v)

    def _build_h_matrix(prefix: str = "nir_hmat_") -> Optional[np.ndarray]:
        vals = [_none_if_nan(row.get(f"{prefix}{i}")) for i in range(9)]
        if not any(v is not None for v in vals):
            return None
        if any(v is None for v in vals):
            logger.warning(
                "Capture %s: incomplete CalibratedHMatrix (%s*) - ignored.",
                row.get("capture_idx", ""), prefix,
            )
            return None
        return np.asarray(vals, dtype=np.float64).reshape(3, 3)

    h_matrix = _build_h_matrix("nir_hmat_")

    return CameraParams(
        cam_e=float(row["center_easting"]) if "center_easting" in row.index else 0.0,
        cam_n=float(row["center_northing"]) if "center_northing" in row.index else 0.0,
        altitude_agl=float(
            row.get("RelativeAltitude", cfg["flight"]["altitude_m"])
        ),
        gimbal_pitch=float(row.get("GimbalPitchDegree", -90.0)),
        gimbal_yaw=grid_yaw_deg(
            float(row.get("GimbalYawDegree", 0.0)),
            float(row.get("GpsLatitude", np.nan)), float(row.get("GpsLongitude", np.nan)),
        ),
        gimbal_roll=float(row.get("GimbalRollDegree", 0.0)),
        image_width=cfg["sensor"]["image_width_px"],
        image_height=cfg["sensor"]["image_height_px"],
        focal_length_px=float(
            row.get("nir_CalibratedFocalLength",
                     row.get("CalibratedFocalLength",
                             cfg["sensor"]["focal_length_px"]))
        ),
        principal_cx=_none_if_nan(principal_cx),
        principal_cy=_none_if_nan(principal_cy),
        focal_length_x=_none_if_nan(focal_length_x),
        focal_length_y=_none_if_nan(focal_length_y),
        h_matrix=h_matrix,
    )


# ======================================================================
# Pipeline Step Implementations
# ======================================================================

def camera_backend(camera: Any):
    """The backend module of a non-M3M camera (see ``pipeline.cameras``)."""
    import importlib

    return importlib.import_module(camera.module)


def run_step_1(
    cfg: dict,
    raw_dir: Path,
    output_dir: Path,
    progress: "Callable[[int, int], None] | None" = None,
) -> pd.DataFrame:
    """Step 1: Extract EXIF/XMP metadata from all captures.

    Args:
        cfg: Config dictionary.
        raw_dir: Path to raw images folder.
        output_dir: Output directory for metadata CSV.
        progress: Optional (done, total) callback for per-capture progress.

    Returns:
        Metadata DataFrame (one row per capture).
    """
    from pipeline.cameras import camera_for, set_active

    camera = camera_for(cfg, raw_dir)
    set_active(camera)
    if camera.module:
        return camera_backend(camera).step1(cfg, raw_dir, output_dir, progress)

    from pipeline.metadata.batch import extract_metadata

    metadata_df = extract_metadata(
        raw_dir=raw_dir,
        output_dir=output_dir,
        rtk_flag_required=cfg["processing"].get("rtk_flag_required", 50),
        progress=progress,
    )
    logger.info(
        "Step 1 complete: %d captures extracted", len(metadata_df)
    )
    return metadata_df


def _panel_irradiance_report(
    panel_info: "PanelInfo",
) -> dict[str, dict[str, float]]:
    """Flag a selected panel capture whose DLS reading disagrees with the flight.

    The empirical line divides panel DN by the panel capture's own DLS
    irradiance, so a bad reading there (sensor shadowed, covered, or still
    settling on the ground) rescales every plot's reflectance by
    ``E_flight / E_panel`` per band -- silently, because the panel DN itself
    still looks perfectly normal. On BBG 2026-05-26 every panel capture read
    ~317 W/m2/nm in Green against a flight median of 19297, and every
    reflectance came out ~60x too low with all QC flags green.

    Returns:
        ``{band: {"panel", "flight_median", "ratio", "suspect"}}``; empty when
        nothing is selected or the candidate was never scored.
    """
    from pipeline.calibration.panel_selection import IRRADIANCE_RATIO_MAX

    cap = panel_info.selected
    if cap is None or not cap.ratio:
        return {}

    report: dict[str, dict[str, float]] = {}
    for band, ratio in cap.ratio.items():
        suspect = ratio > IRRADIANCE_RATIO_MAX or ratio < 1.0 / IRRADIANCE_RATIO_MAX
        e_panel = cap.irradiance[band]
        if suspect:
            logger.error(
                "DLS irradiance mismatch: panel capture %s band %s reads %.1f but "
                "the flight median is %.1f (%.1fx). Reflectance for this band will "
                "be off by about that factor -- check whether the DLS was shadowed "
                "or covered during the panel capture. Re-run with "
                "--panel-dls-from-flight to substitute the flight median.",
                cap.key, band, e_panel, e_panel * ratio, ratio,
            )
        report[band] = {
            "panel": e_panel, "flight_median": e_panel * ratio,
            "ratio": ratio, "suspect": float(suspect),
            "capture_key": cap.key, "n_candidates": float(len(panel_info.candidates)),
        }
    return report


def _write_dls_override_warning(
    date_output_dir: Path,
    date_str: str,
    report: dict[str, dict[str, float]],
) -> Path:
    """Record, next to the CSVs, that the panel DLS reading was substituted."""
    lines = [
        "DLS IRRADIANCE OVERRIDE - THESE RESULTS ARE NOT RAW PIPELINE OUTPUT",
        "=" * 68,
        f"Flight date      : {date_str}",
        f"Written          : {datetime.now():%Y-%m-%d %H:%M:%S}",
        "Flag             : --panel-dls-from-flight",
        f"Panel capture    : {next((str(r.get('capture_key','')) for r in report.values()), '')}",
        "",
        "The reflectance panel image's own DLS irradiance was REPLACED by the",
        "median DLS irradiance of this date's flight captures, per band, before",
        "fitting the empirical line. Every reflectance and vegetation index in",
        "this folder is affected.",
        "",
        "Why: the empirical line divides panel DN by the panel capture's DLS",
        "irradiance, so a bad reading there (DLS shadowed, covered, or still",
        "settling while the aircraft sat on the ground) rescales every plot's",
        "reflectance by E_flight / E_panel, per band, with no visible symptom -",
        "the panel DN itself stays perfectly normal.",
        "",
        f"{'Band':<10}{'panel E':>12}{'flight median':>16}{'ratio':>9}",
        "-" * 68,
    ]
    for band in ("Green", "Red", "RedEdge", "NIR"):
        r = report.get(band)
        if r is None:
            continue
        lines.append(
            f"{band:<10}{r['panel']:>12.1f}{r['flight_median']:>16.1f}"
            f"{r['ratio']:>9.2f}"
        )
    lines += [
        "-" * 68,
        "",
        "'ratio' is how much this band's reflectance would have been understated",
        "(or, below 1.0, overstated) had the panel's own reading been used.",
        "",
        "This substitution assumes the sky was stable between the panel capture",
        "and the flight. Check the flight DLS trace in figures/dls_irradiance.png",
        "before trusting it: a flat trace supports the assumption, a varying one",
        "does not.",
        "",
    ]
    out_path = date_output_dir / "DLS_OVERRIDE_WARNING.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.warning("Wrote %s", out_path)
    return out_path


def run_step_2(
    cfg: dict,
    metadata_df: pd.DataFrame,
    raw_dir: Path,
    panel_info: Optional[PanelInfo] = None,
    override_masks: Optional[dict[str, np.ndarray]] = None,
    timing_summary: Optional[dict[str, float]] = None,
    panel_dls_from_flight: bool = False,
    irradiance_report: Optional[dict[str, dict[str, float]]] = None,
) -> tuple[dict[str, dict[str, np.ndarray]], Optional[dict[str, "PanelCalibResult"]]]:
    """Step 2: Radiometric calibration for all retained captures.

    Pipeline per band: Dewarp → Vignette → DLS → Empirical Line → float32 reflectance.
    If *panel_info* indicates no panel, empirical-line correction is skipped
    and DLS-normalised relative reflectance is returned instead.

    Args:
        cfg: Config dictionary.
        metadata_df: Metadata DataFrame from Step 1.
        raw_dir: Raw images directory.
        panel_info: Auto-detected panel information (from _resolve_panel_for_date).
            If None, a legacy lookup is attempted.

    Returns:
        Tuple of:
            - reflectance_dict: {capture_idx: {band_name: float32 reflectance array}}
            - calib_coeffs: {band_name: PanelCalibResult} or None if no panel
    """
    from pipeline.cameras import camera_for

    camera = camera_for(cfg, raw_dir)
    if camera.module:
        return camera_backend(camera).step2(
            cfg, metadata_df, raw_dir, panel_info, override_masks, timing_summary,
            panel_dls_from_flight, irradiance_report,
        )

    from pipeline.calibration import (
        build_empirical_line_coeffs,
        calibrate_single_band,
    )
    from pipeline.calibration.panel_calibration import PanelCalibResult
    from pipeline.band_align import (
        align_capture_bands,
        check_alignment_quality,
    )

    # Resolve panel info if not provided (legacy compatibility)
    if panel_info is None:
        panel_info = _resolve_panel_for_date(cfg, raw_dir, metadata_df=metadata_df)

    panel_cfg = cfg["panel"]
    calib_coeffs: Optional[dict[str, PanelCalibResult]] = None

    if panel_info.has_panel:
        report = _panel_irradiance_report(panel_info)
        if irradiance_report is not None:
            irradiance_report.update(report)
        irradiance_override = (
            {b: r["flight_median"] for b, r in report.items()}
            if panel_dls_from_flight else None
        )
        for entry in report.values():
            entry["overridden"] = float(bool(irradiance_override))

        logger.info("Building empirical line from panel capture %s",
                    panel_info.selected.describe())
        calib_coeffs = build_empirical_line_coeffs(
            band_paths=panel_info.selected.band_paths,
            panel_albedo_csv=str(panel_info.albedo_csv),
            band_wavelength_ranges={
                k: tuple(v) for k, v in panel_cfg["band_wavelength_ranges"].items()
            },
            override_masks=override_masks,
            irradiance_override=irradiance_override,
            capture_key=panel_info.selected.key,
        )
        logger.info(
            "Panel calibration coefficients computed for %d bands", len(calib_coeffs),
        )
    else:
        logger.warning(
            "No panel images available for %s - empirical-line reflectance "
            "correction will be SKIPPED. DLS-normalised relative values only.",
            raw_dir.name,
        )

    # Group raw image files by capture
    captures = _group_captures_from_metadata(metadata_df, raw_dir)

    # Parse per-band metadata from the parsed capture structure
    from pipeline.metadata.parser import parse_capture

    band_names = list(cfg["sensor"]["bands"].keys())
    reflectance_dict: dict[str, dict[str, np.ndarray]] = {}
    band_align_nmi_values: list[float] = []
    capture_durations_s: list[float] = []
    alignment_durations_s: list[float] = []
    failed_capture_durations_s: list[float] = []
    qc_pass_count = 0
    qc_total = 0

    n_workers = int(cfg.get("processing", {}).get("n_workers", 4)) or 4
    logger.info(
        "Starting band alignment for %d captures (QC: nmi_min=%.2f, gain_min=%.2f, workers=%d)",
        len(metadata_df), 0.02, 0.90, n_workers,
    )

    # ------------------------------------------------------------------
    # Per-capture worker (runs in one thread per capture)
    # cv2.setNumThreads(0) disables OpenCV's internal thread pool so that
    # N outer worker threads × M cv2 threads does not cause contention.
    # PIL and numpy both release the GIL → ThreadPoolExecutor gives true
    # parallelism for the I/O-bound TIF reads and the GIL-releasing ops.
    # ------------------------------------------------------------------
    def _calibrate_capture(
        cap_idx: str,
        meta_row: "pd.Series",
        band_paths: dict[str, Path],
    ) -> tuple[str, dict[str, np.ndarray], float, dict, float, float]:
        import cv2 as _cv2
        _cv2.setNumThreads(0)

        capture_started = time.perf_counter()
        cap_meta = parse_capture(band_paths)
        capture_refl: dict[str, np.ndarray] = {}

        for band_name in band_names:
            if band_name not in band_paths:
                continue
            raw_img = _load_raw_image(band_paths[band_name])
            band_meta = cap_meta["bands"].get(band_name, {})

            if calib_coeffs:
                coeff = calib_coeffs.get(band_name)
                if coeff is None:
                    logger.warning(
                        "Capture %s band %s: no calib coeff — using slope=1.0",
                        cap_idx, band_name,
                    )
                    slope, intercept = 1.0, 0.0
                else:
                    slope, intercept = coeff.slope, coeff.intercept
            else:
                slope, intercept = 1.0, 0.0

            refl = calibrate_single_band(
                raw_image=raw_img,
                band_meta=band_meta,
                calib_slope=slope,
                calib_intercept=intercept,
                capture_id=cap_idx,
            )
            capture_refl[band_name] = refl

        qc_res: dict = {}
        mean_nmi = float("nan")
        alignment_started = time.perf_counter()
        try:
            # H-matrix only (DJI guide Step 3). ORB fallback was evaluated and
            # dropped (see _archived/band_align_orb/) — visual + numeric
            # comparison across two datasets found no alignment benefit over
            # plain H-matrix. check_alignment_quality is still run for QC
            # reporting (band_align_nmi / pass-rate) but no longer gates a
            # refinement step.
            aligned = align_capture_bands(capture_refl, cap_meta["bands"])
            # Baseline = calibrated-but-unaligned (capture_refl, pre-warp) —
            # NOT raw uncalibrated DN. Comparing against raw DN confounds the
            # alignment's own effect with vignette/DLS/empirical-line's effect
            # on NMI (radiometric calibration removes shared vignetting
            # correlation between bands, which alone can drop NMI ~44% with
            # zero geometric misalignment — see _archived/band_align_orb/).
            # Both sides of the comparison must be in the same calibration
            # state so "gain" isolates only what the H-matrix warp changed.
            qc_res = check_alignment_quality(aligned, capture_refl, "NIR", 0.02, 0.90)
            nmi_vals = [v.get("nmi_aligned") for v in qc_res.values()
                        if v.get("nmi_aligned") is not None and not np.isnan(v.get("nmi_aligned", float("nan")))]
            if nmi_vals:
                mean_nmi = float(np.mean(nmi_vals))
            capture_refl = aligned
        except Exception as exc:
            logger.warning("Band alignment failed for capture %s: %s", cap_idx, exc)

        return (
            cap_idx,
            capture_refl,
            mean_nmi,
            qc_res,
            time.perf_counter() - capture_started,
            time.perf_counter() - alignment_started,
        )

    # Build task list (skip incomplete captures before submitting)
    tasks: list[tuple[str, "pd.Series", dict[str, Path]]] = []
    for _, meta_row in metadata_df.iterrows():
        cap_idx = str(meta_row["capture_idx"])
        if cap_idx not in captures:
            logger.warning("Capture %s not found in raw files, skipping", cap_idx)
            continue
        band_paths = captures[cap_idx]
        if len(band_paths) < 4:
            logger.warning("Capture %s incomplete (%d/4 bands), skipping", cap_idx, len(band_paths))
            continue
        tasks.append((cap_idx, meta_row, band_paths))

    from concurrent.futures import ThreadPoolExecutor, as_completed as _as_completed
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {}
        for cap_idx, meta_row, band_paths in tasks:
            submitted_at = time.perf_counter()
            future = pool.submit(_calibrate_capture, cap_idx, meta_row, band_paths)
            futures[future] = (cap_idx, submitted_at)
        done = 0
        n_submitted = len(futures)
        for future in _as_completed(futures):
            cap_idx_done, submitted_at = futures[future]
            done += 1
            try:
                (cap_idx_r, capture_refl, mean_nmi, qc_res,
                 capture_duration_s, alignment_duration_s) = future.result()
                if capture_refl:
                    reflectance_dict[cap_idx_r] = capture_refl
                band_align_nmi_values.append(mean_nmi)
                capture_durations_s.append(capture_duration_s)
                alignment_durations_s.append(alignment_duration_s)
                qc_pass_count += sum(int(r.get("pass", False)) for r in qc_res.values())
                qc_total += len(qc_res)
            except Exception as exc:
                logger.warning("Calibration worker failed for %s: %s", cap_idx_done, exc)
                band_align_nmi_values.append(float("nan"))
                failed_capture_durations_s.append(time.perf_counter() - submitted_at)

            if done % 10 == 0 or done == n_submitted:
                logger.info("  Calibrated %d/%d captures", done, n_submitted)

    logger.info(
        "Step 2 complete: %d captures calibrated (%d bands each)",
        len(reflectance_dict),
        len(band_names),
    )
    if timing_summary is not None:
        timing_summary.update({
            "calibration_successful_captures": float(len(capture_durations_s)),
            "calibration_failed_captures": float(len(failed_capture_durations_s)),
        })
    if capture_durations_s:
        calibration_timing = {
            "calibration_capture_median_s": float(np.median(capture_durations_s)),
            "calibration_capture_p95_s": float(np.percentile(capture_durations_s, 95)),
            "alignment_median_s": float(np.median(alignment_durations_s)),
            "alignment_p95_s": float(np.percentile(alignment_durations_s, 95)),
            # Sums + worker count: captures run on a thread pool, so Step 2 wall
            # time is not the sum of per-capture times. These give the
            # calibration-vs-alignment split (alignment is inside capture time).
            "calibration_sum_capture_s": float(np.sum(capture_durations_s)),
            "calibration_sum_alignment_s": float(np.sum(alignment_durations_s)),
            "calibration_n_workers": float(n_workers),
        }
        if timing_summary is not None:
            timing_summary.update(calibration_timing)
        logger.info(
            "Calibration timing per successful capture (%d/%d): total median=%.2fs p95=%.2fs; "
            "alignment median=%.2fs p95=%.2fs",
            len(capture_durations_s),
            n_submitted,
            float(np.median(capture_durations_s)),
            float(np.percentile(capture_durations_s, 95)),
            float(np.median(alignment_durations_s)),
            float(np.percentile(alignment_durations_s, 95)),
        )
    if failed_capture_durations_s:
        if timing_summary is not None:
            timing_summary["calibration_failed_median_s"] = float(
                np.median(failed_capture_durations_s))
        logger.warning(
            "Calibration timing: %d failed captures (median wall time=%.2fs)",
            len(failed_capture_durations_s),
            float(np.median(failed_capture_durations_s)),
        )

    if qc_total > 0:
        pass_pct = qc_pass_count / qc_total * 100.0
        logger.info(
            "Alignment QC summary: %d/%d bands passed (%.1f%%)",
            qc_pass_count, qc_total, pass_pct,
        )

    # Persist alignment quality for downstream QC
    if band_align_nmi_values:
        metadata_df.loc[:, "band_align_nmi"] = band_align_nmi_values

    return reflectance_dict, calib_coeffs


def run_step_3(
    cfg: dict,
    metadata_df: pd.DataFrame,
    output_dir: Path,
) -> tuple[pd.DataFrame, "gpd.GeoDataFrame", list, list]:
    """Step 3: Compute footprints, filter by VZA, build GeoDataFrame.

    Args:
        cfg: Config dictionary.
        metadata_df: Metadata DataFrame.
        output_dir: Output directory.

    Returns:
        Tuple of (retained_metadata_df, captures_gdf, retained_footprints,
        all_footprints).
    """
    from pipeline.geolocation import (
        batch_compute_footprints,
        build_capture_geodataframe,
        filter_captures_by_vza,
        save_geodataframe,
    )

    sensor = cfg["sensor"]
    epsg = cfg["crs"]["epsg"]

    # Compute footprints
    footprint_results = batch_compute_footprints(
        metadata_df=metadata_df,
        image_width=sensor["image_width_px"],
        image_height=sensor["image_height_px"],
        focal_length_px=sensor["focal_length_px"],
        pixel_size_m=sensor["pixel_size_um"] * 1e-6,
        epsg=epsg,
    )
    logger.info("Computed %d footprints", len(footprint_results))

    # Add VZA from footprint results to metadata for filtering
    vza_values = [fr.vza_deg for fr in footprint_results]
    metadata_df = metadata_df.copy()
    metadata_df["VZA_deg"] = vza_values[:len(metadata_df)]

    # Filter by VZA
    vza_max = cfg["processing"].get("vza_max_deg", 10.0)
    filter_report = filter_captures_by_vza(
        metadata_df=metadata_df,
        vza_max_deg=vza_max,
    )
    retained_idx = filter_report.retained_idx
    logger.info(
        "VZA filter: %d retained / %d excluded (threshold=%.1fdeg)",
        len(filter_report.retained_idx),
        len(filter_report.excluded_idx),
        vza_max,
    )

    # Build GeoDataFrame for retained captures
    retained_footprints = [footprint_results[i] for i in retained_idx]
    captures_gdf = build_capture_geodataframe(
        metadata_df=metadata_df,
        footprint_results=retained_footprints,
        retained_idx=retained_idx,
        epsg=epsg,
    )

    # Save GeoPackage
    gpkg_path = output_dir / "captures.gpkg"
    save_geodataframe(captures_gdf, gpkg_path)
    logger.info("Saved capture GeoDataFrame: %s", gpkg_path)

    # Filter metadata to retained only
    retained_metadata = metadata_df.iloc[retained_idx].reset_index(drop=True)

    # Enrich with UTM easting/northing from footprint results (needed by Step 5)
    retained_metadata["center_easting"] = [
        fp.center_e for fp in retained_footprints
    ]
    retained_metadata["center_northing"] = [
        fp.center_n for fp in retained_footprints
    ]

    logger.info("Step 3 complete: %d retained captures", len(retained_metadata))
    return retained_metadata, captures_gdf, retained_footprints, footprint_results


def run_step_4(
    cfg: dict,
    captures_gdf: "gpd.GeoDataFrame",
    output_dir: Path,
) -> tuple["gpd.GeoDataFrame", pd.DataFrame, pd.DataFrame]:
    """Step 4: Spatial match plots to captures and select representatives.

    Args:
        cfg: Config dictionary.
        captures_gdf: Capture GeoDataFrame from Step 3.
        output_dir: Output directory.

    Returns:
        Tuple of (plots_gdf, matches_df, assignment_df).
    """
    from pipeline.plot_selection import (
        build_coverage_report,
        compute_spatial_matches,
        load_plot_boundaries,
        select_representative_captures,
    )

    shapefile_path = cfg["paths"]["shapefile"]
    epsg = cfg["crs"]["epsg"]
    min_cov = cfg["processing"].get("min_coverage_ratio", 0.80)

    # Load plot boundaries
    plots_gdf = load_plot_boundaries(shapefile_path, epsg=epsg)
    logger.info("Loaded %d plot boundaries", len(plots_gdf))

    # Spatial matching
    matches_df = compute_spatial_matches(
        captures_gdf=captures_gdf,
        plots_gdf=plots_gdf,
        min_coverage_ratio=min_cov,
    )
    logger.info("Found %d qualified (capture, plot) pairs", len(matches_df))

    # Select representatives
    assignment_df = select_representative_captures(matches_df)
    logger.info("Selected representatives for %d plots", len(assignment_df))

    # Coverage report
    report = build_coverage_report(matches_df, plots_gdf["plot_id"])
    mean_q = (
        float(report.qualified_counts.mean())
        if len(report.qualified_counts) > 0
        else 0.0
    )
    logger.info(
        "Coverage: %d/%d plots matched, mean %.1f qualified per plot",
        report.n_plots_matched,
        report.n_plots_total,
        mean_q,
    )

    # Save CSVs
    matches_df.to_csv(output_dir / "all_matches.csv", index=False)
    assignment_df.to_csv(output_dir / "plot_assignment.csv", index=False)

    logger.info("Step 4 complete")
    return plots_gdf, matches_df, assignment_df


def run_step_5_and_6(
    cfg: dict,
    metadata_df: pd.DataFrame,
    reflectance_dict: dict[str, dict[str, np.ndarray]],
    plots_gdf: "gpd.GeoDataFrame",
    matches_df: pd.DataFrame,
    assignment_df: pd.DataFrame,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list,
           pd.DataFrame, pd.DataFrame, pd.DataFrame, list]:
    """Step 5+6: Extract plot pixels, compute VIs, build Output B/C/D.

    VI computation is integrated into the extraction loop because
    PlotExtractionResult only stores statistics, not raw pixel arrays.
    Computing VIs while pixels are in memory avoids redundant re-extraction.

    Args:
        cfg: Config dictionary.
        metadata_df: Retained metadata DataFrame.
        reflectance_dict: {capture_idx: {band: refl_array}}.
        plots_gdf: Plot boundaries GeoDataFrame.
        matches_df: All qualified matches from Step 4.
        assignment_df: Representative assignments from Step 4.
        output_dir: Output directory.

    Returns:
        Tuple of (refl_b, refl_c, refl_d, all_extraction_results,
                  vi_b, vi_c, vi_d, vi_results).
    """
    from pipeline.plot_extraction import (
        CameraParams,
        extract_plot_crop,
        extract_plot_reflectance,
        scale_polygon_by_centroid,
        project_polygon_to_pixels,
        rasterize_polygon_mask,
        build_output_b_representative,
        build_output_c_all_captures,
        build_output_d_weighted_average,
        save_plot_crop_png,
    )
    from pipeline.plot_extraction.alignment_refine import refine_projected_polygon
    from pipeline.plot_extraction.alignment_refine import (
        lock_polygon_to_canopy_from_ndvi,
        inset_polygon_by_distance,
    )
    from pipeline.plot_extraction.extractor import (
        PlotExtractionResult,
        _compute_ndvi,
        _create_vegetation_mask,
    )
    from pipeline.vi_calculation import (
        PlotVIResult,
        compute_vi_for_plot_pixels,
        aggregate_vi_stats,
        build_vi_output_b,
        build_vi_output_c,
        build_vi_output_d,
    )

    proc = cfg["processing"]
    scale_factor = 0.8
    ndvi_threshold = proc.get("ndvi_vegetation_threshold", 0.20)
    min_veg_cov = proc.get("min_vegetation_coverage", 0.30)
    boundary_inset_m = float(proc.get("plot_buffer_m", 0.25))
    canopy_inset_m = float(proc.get("canopy_inset_m", boundary_inset_m))
    raw_canopy_lock_flag = proc.get(
        "enable_false_color_canopy_lock",
        proc.get("enable_ndvi_canopy_lock", False),
    )
    raw_method4_flag = proc.get("enable_method4_prior_adjustment", True)
    raw_rigid_refine_off_canopy_flag = proc.get(
        "enable_rigid_refine_when_canopy_off", True,
    )
    if isinstance(raw_canopy_lock_flag, str):
        enable_canopy_lock = raw_canopy_lock_flag.strip().lower() in {
            "1", "true", "yes", "y", "on",
        }
    else:
        enable_canopy_lock = bool(raw_canopy_lock_flag)
    if isinstance(raw_method4_flag, str):
        enable_method4_prior_adjustment = raw_method4_flag.strip().lower() in {
            "1", "true", "yes", "y", "on",
        }
    else:
        enable_method4_prior_adjustment = bool(raw_method4_flag)
    if isinstance(raw_rigid_refine_off_canopy_flag, str):
        enable_rigid_refine_when_canopy_off = (
            raw_rigid_refine_off_canopy_flag.strip().lower() in {
                "1", "true", "yes", "y", "on",
            }
        )
    else:
        enable_rigid_refine_when_canopy_off = bool(
            raw_rigid_refine_off_canopy_flag,
        )

    method4_center_drift_scale = float(proc.get("method4_center_drift_scale", 0.90))
    method4_center_prior_weight = float(proc.get("method4_center_prior_weight", 0.35))
    method4_area_min_ratio = float(proc.get("method4_area_min_ratio", 0.65))
    method4_area_max_ratio = float(proc.get("method4_area_max_ratio", 1.30))
    vi_names = cfg["output"].get("vegetation_indices", [])
    band_names = list(cfg["sensor"]["bands"].keys())

    all_extraction_results: list[PlotExtractionResult] = []
    all_vi_results: list[PlotVIResult] = []

    # Build lookups
    meta_lookup: dict[str, pd.Series] = {}
    uuid_to_idx: dict[str, str] = {}
    for _, row in metadata_df.iterrows():
        meta_lookup[str(row["capture_idx"])] = row
        uuid_to_idx[str(row["CaptureUUID"])] = str(row["capture_idx"])

    representative_uuid_by_plot = {
        str(row["plot_id"]): str(row["representative_capture_uuid"])
        for _, row in assignment_df.iterrows()
    }

    def _transfer_polygon_by_rect_normalization(
        reference_anchor_px: np.ndarray,
        reference_target_px: np.ndarray,
        target_anchor_px: np.ndarray,
    ) -> np.ndarray | None:
        ref_valid = reference_anchor_px[~np.isnan(reference_anchor_px).any(axis=1)]
        ref_tgt_valid = reference_target_px[~np.isnan(reference_target_px).any(axis=1)]
        tgt_valid = target_anchor_px[~np.isnan(target_anchor_px).any(axis=1)]
        if len(ref_valid) < 3 or len(ref_tgt_valid) < 3 or len(tgt_valid) < 3:
            return None

        ref_rect = cv2.minAreaRect(ref_valid.astype(np.float32).reshape(-1, 1, 2))
        tgt_rect = cv2.minAreaRect(tgt_valid.astype(np.float32).reshape(-1, 1, 2))

        def _frame_from_rect(rect: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            (cx, cy), (w, h), _angle = rect
            long_axis_angle = _angle + 90.0 if w < h else _angle
            long_angle = np.radians(long_axis_angle)
            axis_u = np.array([np.cos(long_angle), np.sin(long_angle)], dtype=np.float64)
            axis_v = np.array([-axis_u[1], axis_u[0]], dtype=np.float64)
            half_long = max(float(max(w, h)) / 2.0, 1.0)
            half_short = max(float(min(w, h)) / 2.0, 1.0)
            center = np.array([cx, cy], dtype=np.float64)
            half_axes = np.array([half_long, half_short], dtype=np.float64)
            return center, np.column_stack([axis_u, axis_v]), half_axes

        ref_center, ref_basis, ref_half_axes = _frame_from_rect(ref_rect)
        tgt_center, tgt_basis, tgt_half_axes = _frame_from_rect(tgt_rect)

        rel = ref_tgt_valid - ref_center
        local = rel @ ref_basis
        norm_local = local / ref_half_axes

        transferred = tgt_center + (norm_local * tgt_half_axes) @ tgt_basis.T

        out = target_anchor_px.copy()
        valid_mask = ~np.isnan(target_anchor_px).any(axis=1)
        if int(np.count_nonzero(valid_mask)) != len(transferred):
            return None
        out[valid_mask] = transferred
        return out

    def _rect_props(poly_px: np.ndarray) -> tuple[np.ndarray, float, float, float] | None:
        valid = poly_px[~np.isnan(poly_px).any(axis=1)]
        if len(valid) < 3:
            return None
        rect = cv2.minAreaRect(valid.astype(np.float32).reshape(-1, 1, 2))
        center = np.array(rect[0], dtype=np.float64)
        long_side = float(max(rect[1][0], rect[1][1]))
        short_side = float(min(rect[1][0], rect[1][1]))
        angle = float(rect[2])
        if rect[1][0] < rect[1][1]:
            angle += 90.0
        return center, long_side, short_side, angle

    def _build_rect_from_props(
        center: np.ndarray,
        long_side: float,
        short_side: float,
        angle_deg: float,
    ) -> np.ndarray:
        theta = np.radians(angle_deg)
        c = np.cos(theta)
        s = np.sin(theta)
        axis_u = np.array([c, s], dtype=np.float64)
        axis_v = np.array([-s, c], dtype=np.float64)
        hu = max(long_side, 1.0) / 2.0
        hv = max(short_side, 1.0) / 2.0
        return np.array([
            center - hu * axis_u - hv * axis_v,
            center + hu * axis_u - hv * axis_v,
            center + hu * axis_u + hv * axis_v,
            center - hu * axis_u + hv * axis_v,
        ], dtype=np.float64)

    def _apply_method4_prior_loose(corr_px: np.ndarray, prior_px: np.ndarray) -> np.ndarray:
        corr_props = _rect_props(corr_px)
        prior_props = _rect_props(prior_px)
        if corr_props is None or prior_props is None:
            return corr_px

        corr_center, corr_long, corr_short, corr_angle = corr_props
        prior_center, prior_long, prior_short, _prior_angle = prior_props

        new_center = corr_center.copy()
        center_dist = float(np.linalg.norm(corr_center - prior_center))
        prior_diag = float(np.hypot(prior_long, prior_short))
        if prior_diag > 0 and center_dist > prior_diag * method4_center_drift_scale:
            w = float(np.clip(method4_center_prior_weight, 0.0, 1.0))
            new_center = (1.0 - w) * corr_center + w * prior_center

        new_long = float(np.clip(corr_long, prior_long * method4_area_min_ratio, prior_long * method4_area_max_ratio))
        new_short = float(np.clip(corr_short, prior_short * method4_area_min_ratio, prior_short * method4_area_max_ratio))
        return _build_rect_from_props(new_center, new_long, new_short, corr_angle)

    representative_mask_map: dict[str, dict[str, np.ndarray | str]] = {}
    if enable_canopy_lock:
        for plot_id, rep_uuid in representative_uuid_by_plot.items():
            rep_idx = uuid_to_idx.get(rep_uuid)
            if rep_idx is None or rep_idx not in reflectance_dict:
                continue

            rep_meta_row = meta_lookup.get(rep_idx)
            if rep_meta_row is None:
                continue

            plot_geom = plots_gdf.loc[plots_gdf["plot_id"] == plot_id, "geometry"]
            if plot_geom.empty:
                continue

            rep_camera = _build_camera_params_for_capture(rep_meta_row, cfg)
            rep_scaled = scale_polygon_by_centroid(plot_geom.iloc[0], scale_factor)
            if rep_scaled.is_empty or rep_scaled.area <= 0:
                continue

            rep_anchor_px = project_polygon_to_pixels(rep_scaled, rep_camera)
            try:
                rep_anchor_px, _rep_rigid_meta = refine_projected_polygon(
                    reflectance_bands=reflectance_dict[rep_idx],
                    polygon_px=rep_anchor_px,
                    ndvi_threshold=ndvi_threshold,
                )
            except Exception:
                pass

            try:
                rep_inset_px, rep_lock_meta = lock_polygon_to_canopy_from_ndvi(
                    reflectance_bands=reflectance_dict[rep_idx],
                    polygon_px=rep_anchor_px,
                    polygon_area_m2=float(rep_scaled.area),
                    inset_distance_m=canopy_inset_m,
                    ndvi_threshold=ndvi_threshold,
                    detection_source="false_color",
                )
            except Exception:
                rep_lock_meta = None
                continue

            if rep_lock_meta and rep_lock_meta.get("applied", False):
                representative_mask_map[plot_id] = {
                    "anchor_px": rep_anchor_px,
                    "inset_px": rep_inset_px,
                    "rep_uuid": rep_uuid,
                }

    # Process each capture: extract pixels + compute VIs together
    capture_uuids = matches_df["CaptureUUID"].unique()
    n_captures = len(capture_uuids)

    for ci, cap_uuid in enumerate(capture_uuids):
        cap_idx = uuid_to_idx.get(cap_uuid)
        if cap_idx is None or cap_idx not in reflectance_dict:
            logger.debug("Skipping capture %s (no reflectance data)", cap_uuid)
            continue

        refl_bands = reflectance_dict[cap_idx]
        meta_row = meta_lookup.get(cap_idx)
        if meta_row is None:
            continue

        camera_params = _build_camera_params_for_capture(meta_row, cfg)
        cap_matches = matches_df[matches_df["CaptureUUID"] == cap_uuid]

        # Per-capture bookkeeping for dead canopy interpolation
        cap_live_centroids: dict[str, np.ndarray] = {}
        cap_shapefile_centroids: dict[str, np.ndarray] = {}
        cap_dead_records: list = []
        cap_overlay_polys: list[tuple[str, np.ndarray]] = []

        # For each matched plot in this capture
        for _, match_row in cap_matches.iterrows():
            plot_id = str(match_row["plot_id"])
            obs_angle = float(match_row.get("view_zenith_deg", 0.0))
            view_azimuth = float(match_row.get("view_azimuth_deg", float("nan")))
            solar_zenith = float(match_row.get("solar_zenith_deg", float("nan")))
            solar_azimuth = float(match_row.get("solar_azimuth_deg", float("nan")))
            relative_azimuth = float(match_row.get("relative_azimuth_deg", float("nan")))

            plot_geom = plots_gdf.loc[
                plots_gdf["plot_id"] == plot_id, "geometry"
            ]
            if plot_geom.empty:
                continue
            polygon = plot_geom.iloc[0]

            # --- Extraction (mirrors extract_plot_reflectance logic) ---
            scaled = scale_polygon_by_centroid(polygon, scale_factor)
            if scaled.is_empty or scaled.area <= 0:
                continue

            pixel_coords = project_polygon_to_pixels(scaled, camera_params)

            # CV alignment refinement
            refine_meta = None
            should_run_rigid_refine = (
                enable_canopy_lock
                or enable_rigid_refine_when_canopy_off
            )
            if should_run_rigid_refine:
                try:
                    pixel_coords, refine_meta = refine_projected_polygon(
                        reflectance_bands=refl_bands,
                        polygon_px=pixel_coords,
                        ndvi_threshold=ndvi_threshold,
                    )
                except Exception as exc:
                    logger.debug(
                        "Rigid alignment refine failed for plot %s (capture %s): %s",
                        plot_id,
                        cap_uuid,
                        exc,
                    )

            boundary_meta = None
            canopy_meta = None
            sam2_meta = None  # only read below; `or` short-circuits unless all are None
            canopy_applied = False

            old_refine_anchor = pixel_coords.copy()
            rep_uuid_for_plot = representative_uuid_by_plot.get(plot_id)
            rep_mask_payload = representative_mask_map.get(plot_id)

            if not canopy_applied and enable_canopy_lock and rep_uuid_for_plot == cap_uuid:
                try:
                    pixel_coords, canopy_meta = lock_polygon_to_canopy_from_ndvi(
                        reflectance_bands=refl_bands,
                        polygon_px=pixel_coords,
                        polygon_area_m2=float(scaled.area),
                        inset_distance_m=canopy_inset_m,
                        ndvi_threshold=ndvi_threshold,
                        detection_source="false_color",
                    )
                    canopy_applied = bool(
                        canopy_meta and canopy_meta.get("applied", False)
                    )
                except Exception as exc:
                    canopy_meta = {
                        "applied": False,
                        "reason": f"false-color canopy lock exception: {exc}",
                    }

            elif not canopy_applied and enable_canopy_lock and rep_mask_payload is not None:
                transferred = _transfer_polygon_by_rect_normalization(
                    reference_anchor_px=np.asarray(rep_mask_payload["anchor_px"]),
                    reference_target_px=np.asarray(rep_mask_payload["inset_px"]),
                    target_anchor_px=pixel_coords,
                )
                if transferred is not None:
                    pixel_coords = transferred
                    canopy_applied = True
                    canopy_meta = {
                        "applied": True,
                        "reason": "representative inset mask transferred",
                        "source_index": "FALSE_COLOR_REP_TRANSFER",
                    }
                else:
                    canopy_meta = {
                        "applied": False,
                        "reason": "representative inset mask transfer failed",
                    }

            if enable_canopy_lock:
                if not canopy_applied:
                    pixel_coords, fallback_inset_meta = inset_polygon_by_distance(
                        polygon_px=old_refine_anchor,
                        polygon_area_m2=float(scaled.area),
                        inset_distance_m=canopy_inset_m,
                    )
                    boundary_meta = {
                        "applied": True,
                        "reason": "fallback old refine (reproject + micro-rotation + inset)",
                        "inset_meta": fallback_inset_meta,
                    }
            elif not canopy_applied:
                pixel_coords, direct_inset_meta = inset_polygon_by_distance(
                    polygon_px=old_refine_anchor,
                    polygon_area_m2=float(scaled.area),
                    inset_distance_m=boundary_inset_m,
                )
                boundary_meta = {
                    "applied": True,
                    "reason": (
                        "direct inset after rigid refine"
                        if should_run_rigid_refine
                        else "direct inset from projected shapefile (rigid refine disabled)"
                    ),
                    "inset_meta": direct_inset_meta,
                }

            if enable_method4_prior_adjustment and enable_canopy_lock:
                pixel_coords = _apply_method4_prior_loose(
                    corr_px=pixel_coords,
                    prior_px=old_refine_anchor,
                )
                if canopy_meta is None:
                    canopy_meta = {}
                canopy_meta["method4_prior_adjusted"] = True

            if (
                refine_meta is not None
                or boundary_meta is not None
                or canopy_meta is not None
                or sam2_meta is not None
            ):
                refine_meta = {
                    "rigid_refine": refine_meta,
                    "boundary_correction": boundary_meta,
                    "canopy_lock": canopy_meta,
                    "sam2_lock": sam2_meta,
                }

            H = camera_params.image_height
            W = camera_params.image_width
            plot_mask = rasterize_polygon_mask(pixel_coords, W, H)
            n_total = int(plot_mask.sum())
            if n_total == 0:
                continue
            cap_overlay_polys.append((plot_id, pixel_coords.copy()))

            rows_in, cols_in = np.where(plot_mask)
            crop_bbox = (
                int(rows_in.min()), int(rows_in.max()) + 1,
                int(cols_in.min()), int(cols_in.max()) + 1,
            )

            # Exclude NaN pixels
            valid_mask = plot_mask.copy()
            for band_img in refl_bands.values():
                valid_mask &= ~np.isnan(band_img)

            # Vegetation mask (NDVI)
            if "NIR" in refl_bands and "Red" in refl_bands:
                ndvi = _compute_ndvi(refl_bands["NIR"], refl_bands["Red"])
                veg_mask = valid_mask & _create_vegetation_mask(ndvi, ndvi_threshold)
            else:
                veg_mask = valid_mask

            n_veg = int(veg_mask.sum())
            veg_coverage = n_veg / n_total if n_total > 0 else 0.0

            if veg_coverage < min_veg_cov:
                logger.debug(
                    "Plot '%s' (capture %s): veg %.1f%% < %.1f%%",
                    plot_id, cap_uuid,
                    veg_coverage * 100, min_veg_cov * 100,
                )

            # Extract band statistics + raw pixels for VI
            band_means: dict[str, float] = {}
            band_stds: dict[str, float] = {}
            band_medians: dict[str, float] = {}
            band_pixels: dict[str, np.ndarray] = {}

            if n_veg > 0:
                for band_name, band_img in refl_bands.items():
                    pixels = band_img[veg_mask]
                    band_means[band_name] = float(np.nanmean(pixels))
                    band_stds[band_name] = float(np.nanstd(pixels))
                    band_medians[band_name] = float(np.nanmedian(pixels))
                    band_pixels[band_name] = pixels
            else:
                for band_name in refl_bands:
                    band_means[band_name] = np.nan
                    band_stds[band_name] = np.nan
                    band_medians[band_name] = np.nan

            # Store extraction result
            ext_result = PlotExtractionResult(
                plot_id=plot_id,
                capture_uuid=cap_uuid,
                view_zenith_deg=obs_angle,
                view_azimuth_deg=view_azimuth,
                solar_zenith_deg=solar_zenith,
                solar_azimuth_deg=solar_azimuth,
                relative_azimuth_deg=relative_azimuth,
                band_means=band_means,
                band_stds=band_stds,
                band_medians=band_medians,
                n_total_pixels=n_total,
                n_vegetation_pixels=n_veg,
                vegetation_coverage=veg_coverage,
                crop_bbox=crop_bbox,
                refine_meta=refine_meta,
            )
            all_extraction_results.append(ext_result)

            # Dead canopy detection: flag + schedule interpolation pass
            # old_refine_anchor = shapefile projection (post-rigid-refine, pre-SAM2)
            from pipeline.plot_extraction.dead_canopy_interp import (
                DeadCanopyRecord,
                is_dead_canopy,
                collect_live_centroid,
            )
            result_idx = len(all_extraction_results) - 1
            if is_dead_canopy(veg_coverage):
                ext_result.dead_canopy = True
                cap_dead_records.append(DeadCanopyRecord(
                    plot_id=plot_id,
                    shapefile_centroid_px=old_refine_anchor[
                        ~np.isnan(old_refine_anchor).any(axis=1)
                    ].mean(axis=0),
                    shapefile_polygon_px=old_refine_anchor,
                    polygon_area_m2=float(scaled.area),
                    result_index=result_idx,
                ))
            else:
                collect_live_centroid(
                    plot_id=plot_id,
                    final_polygon_px=pixel_coords,
                    shapefile_polygon_px=old_refine_anchor,
                    cap_live_centroids=cap_live_centroids,
                    cap_shapefile_centroids=cap_shapefile_centroids,
                )

            # --- VI computation (while pixels are in memory) ---
            if band_pixels and vi_names:
                vi_arrays = compute_vi_for_plot_pixels(
                    band_pixels=band_pixels,
                    vi_names=vi_names,
                )
                vi_result = aggregate_vi_stats(
                    vi_arrays=vi_arrays,
                    band_pixels=band_pixels,
                    plot_id=plot_id,
                    capture_uuid=cap_uuid,
                    view_zenith_deg=obs_angle,
                    view_azimuth_deg=view_azimuth,
                    solar_zenith_deg=solar_zenith,
                    solar_azimuth_deg=solar_azimuth,
                    relative_azimuth_deg=relative_azimuth,
                )
                all_vi_results.append(vi_result)

        # Dead canopy interpolation pass (second pass for this capture)
        if cap_dead_records:
            from pipeline.plot_extraction.dead_canopy_interp import (
                interpolate_dead_canopy,
                apply_dead_canopy_extraction,
            )
            n_interpolated = 0
            for record in cap_dead_records:
                corrected_px, n_nb, corr_mag = interpolate_dead_canopy(
                    record=record,
                    plots_gdf=plots_gdf,
                    cap_live_centroids=cap_live_centroids,
                    cap_shapefile_centroids=cap_shapefile_centroids,
                )
                if corrected_px is not None:
                    apply_dead_canopy_extraction(
                        record=record,
                        corrected_polygon_px=corrected_px,
                        reflectance_bands=refl_bands,
                        camera_params=camera_params,
                        inset_distance_m=canopy_inset_m,
                        ndvi_threshold=ndvi_threshold,
                        n_neighbours=n_nb,
                        correction_magnitude_px=corr_mag,
                        all_extraction_results=all_extraction_results,
                    )
                    n_interpolated += 1
                else:
                    # No valid neighbours — mark dead but not interpolated
                    dead_res = all_extraction_results[record.result_index]
                    dead_res.dead_canopy = True
                    dead_res.position_interpolated = False
            if cap_dead_records:
                logger.info(
                    "  Capture %s: %d dead canopy plots detected, %d position-interpolated.",
                    cap_uuid, len(cap_dead_records), n_interpolated,
                )

        if cap_overlay_polys and bool(proc.get("enable_per_image_overlay", True)):
            from pipeline.plot_extraction.per_image_overlay import draw_capture_overlay
            overlay_dir = output_dir / "image_overlays"
            try:
                draw_capture_overlay(
                    capture_label=f"capture_{cap_idx}",
                    refl_bands=refl_bands,
                    plot_polygons_px=cap_overlay_polys,
                    output_path=overlay_dir / f"capture_{cap_idx}_overlay.jpg",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Overlay draw failed for capture %s: %s", cap_idx, exc)

        if (ci + 1) % 10 == 0 or (ci + 1) == n_captures:
            logger.info(
                "  Processed %d/%d captures (%d extractions, %d VIs)",
                ci + 1, n_captures,
                len(all_extraction_results), len(all_vi_results),
            )

    logger.info(
        "Extraction: %d results, VI: %d results",
        len(all_extraction_results), len(all_vi_results),
    )

    # Build Output A: crop PNGs for representative captures
    crop_dir = output_dir / "plot_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    n_crops = 0
    crop_attempts = len(assignment_df)
    crop_failures = 0
    logger.info(
        "Saving representative plot crops for %d assignments...",
        crop_attempts,
    )
    for _, arow in assignment_df.iterrows():
        plot_id = arow["plot_id"]
        rep_uuid = arow["representative_capture_uuid"]
        rep_idx = uuid_to_idx.get(rep_uuid)
        if rep_idx is None or rep_idx not in reflectance_dict:
            crop_failures += 1
            logger.warning(
                "Plot %s: missing reflectance for representative capture %s",
                plot_id, rep_uuid,
            )
            continue
        refl_bands = reflectance_dict[rep_idx]
        meta_row = meta_lookup.get(rep_idx)
        if meta_row is None:
            crop_failures += 1
            logger.warning(
                "Plot %s: missing metadata for representative capture %s",
                plot_id, rep_uuid,
            )
            continue
        plot_geom = plots_gdf.loc[plots_gdf["plot_id"] == plot_id, "geometry"]
        if plot_geom.empty:
            crop_failures += 1
            logger.warning("Plot %s: geometry not found for crop", plot_id)
            continue
        camera_params = _build_camera_params_for_capture(meta_row, cfg)
        crop_data = extract_plot_crop(
            reflectance_bands=refl_bands,
            plot_polygon=plot_geom.iloc[0],
            camera_params=camera_params,
            boundary_inset_m=boundary_inset_m,
            enable_canopy_lock=enable_canopy_lock,
            enable_rigid_refine_when_canopy_off=enable_rigid_refine_when_canopy_off,
            canopy_inset_m=canopy_inset_m,
            ndvi_threshold=ndvi_threshold,
        )
        if crop_data is not None:
            png_path = crop_dir / f"plot_{plot_id}_crop.png"
            save_plot_crop_png(crop_data, png_path)
            n_crops += 1
        else:
            crop_failures += 1
            logger.warning(
                "Plot %s (capture %s): crop skipped (polygon outside image or empty)",
                plot_id, rep_uuid,
            )
    logger.info(
        "Output A crops: saved %d/%d (failed %d) -> %s",
        n_crops, crop_attempts, crop_failures, crop_dir,
    )

    # Build reflectance Output B/C/D
    refl_b = build_output_b_representative(all_extraction_results, assignment_df)
    refl_c = build_output_c_all_captures(all_extraction_results)
    refl_d = build_output_d_weighted_average(
        all_extraction_results, band_names=band_names,
    )

    # Build VI Output B/C/D
    vi_b = build_vi_output_b(all_vi_results, assignment_df)
    vi_c = build_vi_output_c(all_vi_results)
    vi_d = build_vi_output_d(all_vi_results, vi_names=vi_names, band_names=band_names)

    logger.info(
        "Step 5+6 complete: Refl B=%d C=%d D=%d, VI B=%d C=%d D=%d",
        len(refl_b), len(refl_c), len(refl_d),
        len(vi_b), len(vi_c), len(vi_d),
    )
    return (refl_b, refl_c, refl_d, all_extraction_results,
            vi_b, vi_c, vi_d, all_vi_results)


def run_step_7(
    cfg: dict,
    metadata_df: pd.DataFrame,
    refl_d: pd.DataFrame,
    captures_gdf: "gpd.GeoDataFrame",
    plots_gdf: "gpd.GeoDataFrame",
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 7: Image and plot level quality control.

    Args:
        cfg: Config dictionary.
        metadata_df: Retained metadata DataFrame.
        refl_d: Output D reflectance DataFrame.
        captures_gdf: Capture GeoDataFrame.
        plots_gdf: Plot boundaries GeoDataFrame.
        output_dir: Output directory.

    Returns:
        Tuple of (image_qc_summary, plot_qc_summary).
    """
    from pipeline.qc import (
        evaluate_all_captures,
        build_image_qc_summary,
        evaluate_all_plots,
        build_plot_qc_summary,
        plot_ndvi_heatmap,
        plot_qc_problem_map,
        plot_reflectance_quality,
        plot_qc_summary_dashboard,
    )

    # Image-level QC
    image_qc_results = evaluate_all_captures(captures_gdf)
    image_qc_summary = build_image_qc_summary(image_qc_results)
    image_qc_summary.to_csv(output_dir / "image_qc_summary.csv", index=False)
    n_img_passed = (
        int(image_qc_summary["passed"].sum())
        if "passed" in image_qc_summary.columns else 0
    )
    logger.info(
        "Image QC: %d captures evaluated, %d passed",
        len(image_qc_summary), n_img_passed,
    )

    # Plot-level QC
    plot_qc_results = evaluate_all_plots(refl_d)
    plot_qc_summary = build_plot_qc_summary(plot_qc_results)
    plot_qc_summary.to_csv(output_dir / "plot_qc_summary.csv", index=False)
    n_plot_passed = (
        int(plot_qc_summary["passed"].sum())
        if "passed" in plot_qc_summary.columns else 0
    )
    logger.info(
        "Plot QC: %d plots evaluated, %d passed",
        len(plot_qc_summary), n_plot_passed,
    )

    # Visualisation — write to qc_figures/ using correct API signatures
    try:
        qc_fig_dir = output_dir / "qc_figures"
        qc_fig_dir.mkdir(parents=True, exist_ok=True)

        has_geometry = (
            plots_gdf is not None
            and hasattr(plots_gdf, "geometry")
            and "geometry" in plots_gdf.columns
        )

        # NDVI heatmap — merge NDVI onto plots_gdf
        if has_geometry and "plot_id" in refl_d.columns:
            plot_gdf_ndvi = plots_gdf.copy()
            plot_gdf_ndvi["plot_id"] = plot_gdf_ndvi["plot_id"].astype(str)
            ndvi_col = None
            for c in ("NDVI_weighted_mean", "NDVI_mean"):
                if c in refl_d.columns:
                    ndvi_col = c
                    break
            if ndvi_col:
                vi_tmp = refl_d[["plot_id", ndvi_col]].copy()
                vi_tmp["plot_id"] = vi_tmp["plot_id"].astype(str)
                vi_tmp = vi_tmp.rename(columns={ndvi_col: "NDVI_mean"})
                plot_gdf_ndvi = plot_gdf_ndvi.merge(
                    vi_tmp, on="plot_id", how="left",
                )
            plot_ndvi_heatmap(
                plot_gdf=plot_gdf_ndvi,
                ndvi_col="NDVI_mean",
                out_dir=qc_fig_dir,
                filename="qc_ndvi_heatmap.png",
            )

        # QC problem map
        if has_geometry:
            plot_qc_problem_map(
                plot_gdf=plots_gdf,
                qc_summary_df=plot_qc_summary,
                out_dir=qc_fig_dir,
                filename="qc_problem_map.png",
            )

        # Reflectance quality chart
        if len(refl_d) > 0:
            plot_reflectance_quality(
                plot_df=refl_d,
                out_dir=qc_fig_dir,
                filename="qc_reflectance_quality.png",
            )

        # QC dashboard
        plot_qc_summary_dashboard(
            image_qc_df=image_qc_summary,
            plot_qc_df=plot_qc_summary,
            out_dir=qc_fig_dir,
            filename="qc_summary_dashboard.png",
        )

        logger.info("QC visualisations saved to %s", qc_fig_dir)
    except Exception as exc:
        logger.warning("QC visualisation failed (non-fatal): %s", exc)

    logger.info("Step 7 complete")
    return image_qc_summary, plot_qc_summary


def run_step_8(
    cfg: dict,
    refl_b: pd.DataFrame,
    refl_c: pd.DataFrame,
    refl_d: pd.DataFrame,
    vi_b: pd.DataFrame,
    vi_c: pd.DataFrame,
    vi_d: pd.DataFrame,
    plot_qc_summary: Optional[pd.DataFrame],
    image_qc_summary: Optional[pd.DataFrame],
    plots_gdf: Optional["gpd.GeoDataFrame"],
    output_dir: Path,
    date_tag: str,
    run_log: "PipelineRunLog",
) -> dict[str, Path]:
    """Step 8: Assemble all outputs and export.

    Args:
        cfg: Config dictionary.
        refl_b, refl_c, refl_d: Reflectance Output B/C/D.
        vi_b, vi_c, vi_d: VI Output B/C/D.
        plot_qc_summary: Plot QC summary.
        image_qc_summary: Image QC summary.
        plots_gdf: Plot GeoDataFrame for GeoPackage.
        output_dir: Output directory.
        date_tag: Date string for filenames.
        run_log: Pipeline run log.

    Returns:
        Dict of output_name → file path.
    """
    from pipeline.output import assemble_and_export_all

    out_cfg = cfg.get("output", {})

    exported = assemble_and_export_all(
        refl_b=refl_b,
        refl_c=refl_c,
        refl_d=refl_d,
        vi_b=vi_b,
        vi_c=vi_c,
        vi_d=vi_d,
        plot_qc_summary=plot_qc_summary,
        image_qc_summary=image_qc_summary,
        plots_gdf=plots_gdf,
        output_dir=output_dir,
        csv_prefix=out_cfg.get("csv_prefix", "results"),
        gpkg_prefix=out_cfg.get("gpkg_prefix", "results"),
        date_tag=date_tag,
    )

    # Save pipeline run log
    run_log.finalise()
    log_path = run_log.save(output_dir=output_dir)
    exported["run_log"] = log_path

    logger.info("Step 8 complete: %d files exported", len(exported))
    for name, path in exported.items():
        logger.info("  %s -> %s", name, path)

    return exported


# ======================================================================
# Main Pipeline Orchestrator
# ======================================================================

def run_pipeline_for_date(
    cfg: dict,
    date_str: str,
    steps: list[int],
    output_dir: Path,
    dry_run: bool = False,
    no_figures: bool = False,
    selected_plot_ids: Optional[set[str]] = None,
    use_ml_canopy: bool = True,
    panel_override_masks: Optional[dict[str, np.ndarray]] = None,
    panel_capture: Optional[str] = None,
    metadata_df: Optional[pd.DataFrame] = None,
    date_output_dir: Optional[Path] = None,
    raw_dir_override: Optional[Path] = None,
    panel_dls_from_flight: bool = False,
    _height_scout: bool = False,
) -> dict[str, Any]:
    """Execute the pipeline for a single flight date.

    Args:
        cfg: Config dictionary.
        date_str: Flight date string (YYYYMMDD).
        steps: List of step numbers to execute.
        output_dir: Output directory.
        dry_run: If True, only print plan without executing.
        no_figures: If True, suppress diagnostic figure generation.
        selected_plot_ids: Optional set of plot IDs to keep for Step 5/6.
        panel_dls_from_flight: Calibrate the panel with the flight captures'
            median DLS irradiance instead of the panel image's own reading.

    Returns:
        Dict with pipeline results and intermediate data.
    """
    from pipeline.output import PipelineRunLog
    from pipeline.vi_calculation import load_custom_vis_from_csv

    # Custom VIs authored via the UI's VI Catalog live only in indice_list.csv.
    # A UI-spawned worker process (pipeline_worker.py) starts with a fresh
    # VI_REGISTRY that never saw the UI process's own registration, so this
    # must be (re-)loaded here — the one place every entry point (CLI, UI
    # single-date, UI batch) routes through. Idempotent; never touches builtins.
    load_custom_vis_from_csv(
        Path(cfg["paths"].get("indice_list_csv", "pipeline/06_vi_calculation/indice_list.csv"))
    )

    raw_dir = raw_dir_override or _resolve_raw_dir(cfg, date_str)
    # date_output_dir may be an explicit folder (UI custom output) — else default
    # to <output_dir>/<date>.
    if date_output_dir is None:
        date_output_dir = output_dir / date_str
    date_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("Pipeline for date: %s", date_str)
    logger.info("  Raw images : %s", raw_dir)
    logger.info("  Output     : %s", date_output_dir)
    logger.info("  Steps      : %s", steps)
    if selected_plot_ids:
        logger.info("  Plot scope : %d selected plots", len(selected_plot_ids))
    logger.info("=" * 70)

    if not raw_dir.exists():
        logger.error("Raw image directory not found: %s", raw_dir)
        return {"error": f"Raw directory not found: {raw_dir}"}

    from pipeline.cameras import CameraDetectionError, camera_for, set_active

    try:
        camera = camera_for(cfg, raw_dir)
    except CameraDetectionError as exc:
        logger.error("%s", exc)
        return {"error": str(exc)}
    set_active(camera)
    logger.info("  Camera     : %s", camera.label)

    if dry_run:
        panel_info = _resolve_panel_for_date(cfg, raw_dir)
        basemap_path = _resolve_basemap(cfg, date_str)
        logger.info("[DRY RUN] Would execute steps %s for %s", steps, date_str)
        logger.info(
            "  Panel     : %s (albedo: %s)",
            panel_info.summary,
            panel_info.albedo_csv.name if panel_info.albedo_csv.is_file() else "N/A",
        )
        for c in panel_info.candidates:
            logger.info("    candidate %-11s %s  (scores need Step 1)",
                        c.label, c.key)
        logger.info(
            "  Basemap   : %s",
            basemap_path.name if basemap_path else "None",
        )
        for s in steps:
            logger.info("  Step %d: %s", s, STEP_NAMES[s])
        return {"dry_run": True, "steps": steps}

    # Initialise run log
    run_log = PipelineRunLog(
        config_path=str(cfg.get("_config_path_", "")),
        flight_date=date_str,
    )
    run_log.snapshot_config(cfg)

    # Pipeline state — intermediate results passed between steps
    state: dict[str, Any] = {}

    # A camera without a height record measures the flight height with a first pass up to Step 6
    if camera.module:
        def _scout(folder: Path) -> None:
            result = run_pipeline_for_date(
                cfg, date_str, [s for s in steps if s <= 6], output_dir, no_figures=True,
                selected_plot_ids=selected_plot_ids, use_ml_canopy=use_ml_canopy,
                panel_capture=panel_capture, date_output_dir=folder, raw_dir_override=raw_dir,
                panel_dls_from_flight=panel_dls_from_flight, _height_scout=True,
            )
            if "error" in result:
                raise RuntimeError(f"flight-height pass failed: {result['error']}")

        can_scout = (not _height_scout and use_ml_canopy and {1, 2, 5} <= set(steps))
        camera_backend(camera).prepare(cfg, raw_dir, date_output_dir, _scout if can_scout else None)

    # ------------------------------------------------------------------
    # Step 1: Metadata extraction
    # ------------------------------------------------------------------
    if 1 in steps:
        t0 = time.time()
        logger.info("[Step 1] %s", STEP_NAMES[1])
        try:
            if metadata_df is not None and not metadata_df.empty and not camera.module:
                logger.info("Step 1: reusing metadata from preview (%d captures)",
                            len(metadata_df))
            else:
                metadata_df = run_step_1(cfg, raw_dir, date_output_dir)
            state["metadata_df"] = metadata_df
            run_log.log_step("metadata", duration_s=time.time() - t0,
                             n_captures=len(metadata_df))
        except Exception as exc:
            logger.error("Step 1 failed: %s", exc, exc_info=True)
            run_log.add_error(f"Step 1 failed: {exc}")
            run_log.log_step("metadata", status="failed",
                             duration_s=time.time() - t0)
            return {"error": str(exc), "run_log": run_log}

    # ------------------------------------------------------------------
    # Step 1.5: Flight-line classification (ML canopy mode only)
    # Turn-around captures are excluded before calibration to save time.
    # ------------------------------------------------------------------
    if use_ml_canopy and "metadata_df" in state:
        try:
            from pipeline.ml_canopy.flight_classify import classify_captures
            _fcfg = cfg.get("flight", {})
            _classified = classify_captures(
                state["metadata_df"],
                line_heading_deg=_fcfg.get("line_heading_deg"),
                inline_threshold_deg=float(_fcfg.get("inline_angle_threshold_deg", 10.0)),
                min_stable_inline_run=int(_fcfg.get("min_stable_inline_run", 3)),
            )
            _inline_df = _classified[_classified["is_inline"]].copy().reset_index(drop=True)
            state["inline_metadata_df"] = _inline_df
            _n_turn = len(_classified) - len(_inline_df)
            logger.info(
                "Flight-line classify: %d in-line / %d turn-around (total %d)",
                len(_inline_df), _n_turn, len(_classified),
            )
        except Exception as exc:
            logger.warning("Flight-line classification failed (non-fatal): %s", exc)
            state["inline_metadata_df"] = state["metadata_df"]

    # ------------------------------------------------------------------
    # Step 2: Radiometric calibration
    # ------------------------------------------------------------------
    # Resolve panel info (used by Step 2 and report)
    panel_info = _resolve_panel_for_date(
        cfg, raw_dir, metadata_df=state.get("metadata_df"),
        capture_key=panel_capture,
    )
    state["panel_info"] = panel_info
    logger.info(
        "Panel for %s: %s (albedo CSV: %s)",
        date_str, panel_info.summary,
        panel_info.albedo_csv.name if panel_info.albedo_csv.is_file() else "N/A",
    )
    for c in panel_info.candidates:
        logger.info("  %s candidate %-11s %s",
                    "*" if panel_info.selected and c.key == panel_info.selected.key
                    else " ", c.label, c.describe())
    for reason in panel_info.rejected:
        run_log.add_warning(f"Panel capture dropped - {reason}")

    if 2 in steps:
        if "metadata_df" not in state:
            logger.error("Step 2 requires Step 1 (metadata). Aborting.")
            return {"error": "Step 2 requires metadata_df from Step 1"}

        t0 = time.time()
        logger.info("[Step 2] %s", STEP_NAMES[2])
        try:
            # In ML mode, calibrate only in-line captures (flight-line classified)
            _meta_for_step2 = (
                state.get("inline_metadata_df", state["metadata_df"])
                if use_ml_canopy
                else state["metadata_df"]
            )
            calibration_timing: dict[str, float] = {}
            irradiance_report: dict[str, dict[str, float]] = {}
            reflectance_dict, calib_coeffs = run_step_2(
                cfg, _meta_for_step2, raw_dir,
                panel_info=panel_info,
                override_masks=panel_override_masks,
                timing_summary=calibration_timing,
                panel_dls_from_flight=panel_dls_from_flight,
                irradiance_report=irradiance_report,
            )
            state["reflectance_dict"] = reflectance_dict
            state["calib_coeffs"] = calib_coeffs
            state["panel_irradiance"] = irradiance_report
            if panel_info.selected is not None:
                logger.info("Panel capture used: %s", panel_info.summary)
            if panel_dls_from_flight and irradiance_report:
                _write_dls_override_warning(
                    date_output_dir, date_str, irradiance_report
                )
                run_log.add_warning(
                    "Panel DLS irradiance replaced by the flight median "
                    "(--panel-dls-from-flight); see DLS_OVERRIDE_WARNING.txt."
                )

            # Store panel image paths for diagnostic figures
            _panel_paths = _resolve_panel_paths_from_info(panel_info)
            if _panel_paths:
                state["panel_paths"] = _panel_paths
            # So the report's panel figure draws the user's confirmed box (no re-erosion)
            if panel_override_masks:
                state["panel_override_masks"] = dict(panel_override_masks)

            if not panel_info.has_panel and not camera.module:
                run_log.add_warning(
                    "No panel images - reflectance correction skipped; "
                    "values are DLS-normalised relative reflectance only."
                )

            run_log.log_step(
                "calibration", duration_s=time.time() - t0,
                n_calibrated=len(reflectance_dict),
                panel_capture=(panel_info.selected.key
                               if panel_info.selected else "none"),
                panel_candidates="; ".join(
                    c.describe() for c in panel_info.candidates) or "none",
                **calibration_timing,
            )
        except Exception as exc:
            logger.error("Step 2 failed: %s", exc, exc_info=True)
            run_log.add_error(f"Step 2 failed: {exc}")
            run_log.log_step("calibration", status="failed",
                             duration_s=time.time() - t0)
            return {"error": str(exc), "run_log": run_log}

    # ------------------------------------------------------------------
    # Step 3: Geolocation & Filtering
    # ------------------------------------------------------------------
    if 3 in steps:
        if "metadata_df" not in state:
            logger.error("Step 3 requires Step 1 (metadata). Aborting.")
            return {"error": "Step 3 requires metadata_df from Step 1"}

        t0 = time.time()
        logger.info("[Step 3] %s", STEP_NAMES[3])
        try:
            _meta_for_step3 = (
                state.get("inline_metadata_df", state["metadata_df"])
                if use_ml_canopy
                else state["metadata_df"]
            )
            retained_meta, captures_gdf, footprints, all_footprints = run_step_3(
                cfg, _meta_for_step3, date_output_dir,
            )
            state["retained_metadata_df"] = retained_meta
            state["captures_gdf"] = captures_gdf
            state["footprints"] = footprints
            state["all_footprints"] = all_footprints
            run_log.log_step("geolocation", duration_s=time.time() - t0,
                             n_retained=len(retained_meta))
        except Exception as exc:
            logger.error("Step 3 failed: %s", exc, exc_info=True)
            run_log.add_error(f"Step 3 failed: {exc}")
            run_log.log_step("geolocation", status="failed",
                             duration_s=time.time() - t0)
            return {"error": str(exc), "run_log": run_log}

    # ------------------------------------------------------------------
    # Step 4: Plot selection
    # ------------------------------------------------------------------
    if 4 in steps:
        if "captures_gdf" not in state:
            logger.error("Step 4 requires Step 3 (captures_gdf). Aborting.")
            return {"error": "Step 4 requires captures_gdf from Step 3"}

        t0 = time.time()
        logger.info("[Step 4] %s", STEP_NAMES[4])
        try:
            plots_gdf, matches_df, assignment_df = run_step_4(
                cfg, state["captures_gdf"], date_output_dir,
            )
            state["plots_gdf"] = plots_gdf
            state["matches_df"] = matches_df
            state["assignment_df"] = assignment_df

            if selected_plot_ids:
                before_matches = len(state["matches_df"])
                before_assign = len(state["assignment_df"])
                before_plots = len(state["plots_gdf"])

                state["plots_gdf"] = state["plots_gdf"][
                    state["plots_gdf"]["plot_id"].astype(str).isin(selected_plot_ids)
                ].copy()
                state["matches_df"] = state["matches_df"][
                    state["matches_df"]["plot_id"].astype(str).isin(selected_plot_ids)
                ].copy()
                state["assignment_df"] = state["assignment_df"][
                    state["assignment_df"]["plot_id"].astype(str).isin(selected_plot_ids)
                ].copy()

                logger.info(
                    "Plot filter applied: plots %d->%d, matches %d->%d, assignments %d->%d",
                    before_plots,
                    len(state["plots_gdf"]),
                    before_matches,
                    len(state["matches_df"]),
                    before_assign,
                    len(state["assignment_df"]),
                )

                if len(state["assignment_df"]) == 0:
                    logger.warning(
                        "No representative assignments left after --plot-ids filter. "
                        "Check plot IDs and coverage matches.",
                    )

            run_log.log_step("plot_selection", duration_s=time.time() - t0,
                             n_matches=len(matches_df),
                             n_plots=len(assignment_df))
        except Exception as exc:
            logger.error("Step 4 failed: %s", exc, exc_info=True)
            run_log.add_error(f"Step 4 failed: {exc}")
            run_log.log_step("plot_selection", status="failed",
                             duration_s=time.time() - t0)
            return {"error": str(exc), "run_log": run_log}

    # ------------------------------------------------------------------
    # Step 5+6: Plot extraction + Vegetation index calculation
    # ------------------------------------------------------------------
    if 5 in steps or 6 in steps:
        required = {"retained_metadata_df", "reflectance_dict",
                     "plots_gdf", "matches_df"}
        missing = required - set(state.keys())
        if missing:
            logger.error("Step 5/6 requires: %s. Aborting.", missing)
            return {"error": f"Step 5/6 missing prerequisites: {missing}"}

        t0 = time.time()
        logger.info("[Step 5+6] %s + %s", STEP_NAMES[5], STEP_NAMES[6])

        if use_ml_canopy:
            # --- ML canopy path: YOLO-rotation v5 + SAM2 box-prompt ---
            try:
                from pipeline.ml_canopy.ml_step56 import run_ml_canopy_step_5_and_6
                (refl_b, refl_c, refl_d, all_results,
                 vi_b, vi_c, vi_d, vi_results,
                 ml_artifacts, analysis_md) = run_ml_canopy_step_5_and_6(
                    cfg=cfg,
                    raw_dir=raw_dir,
                    metadata_df=state["retained_metadata_df"],
                    reflectance_dict=state["reflectance_dict"],
                    plots_gdf=state["plots_gdf"],
                    matches_df=state["matches_df"],
                    output_dir=date_output_dir,
                    date_tag=date_str,
                )
                state["refl_b"] = refl_b
                state["refl_c"] = refl_c
                state["refl_d"] = refl_d
                state["all_extraction_results"] = all_results
                state["vi_b"] = vi_b
                state["vi_c"] = vi_c
                state["vi_d"] = vi_d
                state["vi_results"] = vi_results
                state["assignment_df"] = ml_artifacts.assignment_df
                state["ml_canopy_artifacts"] = ml_artifacts
                state["analysis_md"] = analysis_md
                elapsed = time.time() - t0
                run_log.log_step(
                    "extraction", duration_s=elapsed,
                    n_results=len(all_results), **ml_artifacts.timing_summary,
                )
                run_log.log_step("vi_calculation", duration_s=0.0,
                                 note="computed together with ML extraction")
            except Exception as exc:
                logger.error("ML Step 5+6 failed: %s", exc, exc_info=True)
                run_log.add_error(f"ML Step 5+6 failed: {exc}")
                run_log.log_step("extraction", status="failed",
                                 duration_s=time.time() - t0)
                return {"error": str(exc), "run_log": run_log}
        else:
            # --- Geometry-only path (original polygon projection) ---
            try:
                (refl_b, refl_c, refl_d, all_results,
                 vi_b, vi_c, vi_d, vi_results) = run_step_5_and_6(
                    cfg,
                    state["retained_metadata_df"],
                    state["reflectance_dict"],
                    state["plots_gdf"],
                    state["matches_df"],
                    state.get("assignment_df", None) or state["matches_df"],
                    date_output_dir,
                )
                state["refl_b"] = refl_b
                state["refl_c"] = refl_c
                state["refl_d"] = refl_d
                state["all_extraction_results"] = all_results
                state["vi_b"] = vi_b
                state["vi_c"] = vi_c
                state["vi_d"] = vi_d
                state["vi_results"] = vi_results
                elapsed = time.time() - t0
                run_log.log_step("extraction", duration_s=elapsed,
                                 n_results=len(all_results))
                run_log.log_step("vi_calculation", duration_s=0.0,
                                 note="computed together with extraction")
            except Exception as exc:
                logger.error("Step 5+6 failed: %s", exc, exc_info=True)
                run_log.add_error(f"Step 5+6 failed: {exc}")
                run_log.log_step("extraction", status="failed",
                                 duration_s=time.time() - t0)
                return {"error": str(exc), "run_log": run_log}

    # ------------------------------------------------------------------
    # Step 7: Quality control
    # ------------------------------------------------------------------
    if 7 in steps:
        t0 = time.time()
        logger.info("[Step 7] %s", STEP_NAMES[7])
        try:
            image_qc_summary, plot_qc_summary = run_step_7(
                cfg,
                state.get("retained_metadata_df", pd.DataFrame()),
                state.get("refl_d", pd.DataFrame()),
                state.get("captures_gdf"),
                state.get("plots_gdf"),
                date_output_dir,
            )
            state["image_qc_summary"] = image_qc_summary
            state["plot_qc_summary"] = plot_qc_summary
            run_log.log_step("qc", duration_s=time.time() - t0)
        except Exception as exc:
            logger.error("Step 7 failed: %s", exc, exc_info=True)
            run_log.add_error(f"Step 7 failed: {exc}")
            run_log.log_step("qc", status="failed",
                             duration_s=time.time() - t0)
            return {"error": str(exc), "run_log": run_log}

    # ------------------------------------------------------------------
    # Step 8: Output assembly
    # ------------------------------------------------------------------
    if 8 in steps:
        t0 = time.time()
        logger.info("[Step 8] %s", STEP_NAMES[8])
        try:
            exported = run_step_8(
                cfg,
                refl_b=state.get("refl_b", pd.DataFrame()),
                refl_c=state.get("refl_c", pd.DataFrame()),
                refl_d=state.get("refl_d", pd.DataFrame()),
                vi_b=state.get("vi_b", pd.DataFrame()),
                vi_c=state.get("vi_c", pd.DataFrame()),
                vi_d=state.get("vi_d", pd.DataFrame()),
                plot_qc_summary=state.get("plot_qc_summary"),
                image_qc_summary=state.get("image_qc_summary"),
                plots_gdf=state.get("plots_gdf"),
                output_dir=date_output_dir,
                date_tag=date_str,
                run_log=run_log,
            )
            state["exported"] = exported
            run_log.log_step("output", duration_s=time.time() - t0)
        except Exception as exc:
            logger.error("Step 8 failed: %s", exc, exc_info=True)
            run_log.add_error(f"Step 8 failed: {exc}")
            run_log.log_step("output", status="failed",
                             duration_s=time.time() - t0)
            return {"error": str(exc), "run_log": run_log}

    # ------------------------------------------------------------------
    # Visualization (default; suppressed by --no-figures)
    # ------------------------------------------------------------------
    do_report = cfg.get('_report_flag_', True) and not _height_scout
    generate_figures = not no_figures
    if generate_figures and not dry_run:
        logger.info("[Visualize] Generating diagnostic figures...")
        try:
            from pipeline.visualization import generate_all_figures

            # Resolve basemap path (smart per-date selection)
            basemap_path = _resolve_basemap(cfg, date_str)
            if basemap_path:
                logger.info("Using basemap: %s", basemap_path)

            fig_dir = date_output_dir / "figures"
            fig_results = generate_all_figures(
                state, fig_dir, basemap_path=basemap_path,
                diagnostic_vi=str(cfg["processing"].get("diagnostic_vi", "NDVI")),
            )
            state["figure_results"] = fig_results
            total_figs = sum(len(v) for v in fig_results.values())
            logger.info(
                "Visualization: %d figures saved to %s", total_figs, fig_dir,
            )
        except Exception as exc:
            logger.warning("Visualization generation failed (non-fatal): %s", exc)

    # ------------------------------------------------------------------
    # Quality Report (default; suppressed by --no-report)
    # ------------------------------------------------------------------
    if do_report and not dry_run:
        logger.info("[Report] Generating quality report...")
        try:
            from pipeline.report import (
                collect_report_data,
                generate_quality_report,
            )

            report_data = collect_report_data(
                results_dir=date_output_dir,
                cfg=cfg,
                run_log=run_log,
                state=state,
            )
            report_path = generate_quality_report(
                report_data,
                output_dir=date_output_dir,
            )
            state["report_path"] = report_path
            logger.info("Quality report: %s", report_path)
        except Exception as exc:
            logger.warning("Report generation failed (non-fatal): %s", exc)

    # ------------------------------------------------------------------
    # Always save run log (even when Step 8 is skipped)
    # ------------------------------------------------------------------
    if not dry_run and "run_log" not in state.get("exported", {}):
        try:
            run_log.finalise()
            log_path = run_log.save(output_dir=date_output_dir)
            logger.info("Run log saved: %s", log_path)
        except Exception as exc:
            logger.warning("Run log save failed (non-fatal): %s", exc)

    if camera.module and not _height_scout:
        camera_backend(camera).finish(cfg, raw_dir, date_output_dir)

    logger.info("Pipeline completed for date %s", date_str)
    return state


def _load_panel_override_masks(
    cfg: dict, date_folder: Path
) -> tuple[Optional[dict[str, np.ndarray]], Optional[str]]:
    """Load a UI-saved panel_override.json for this date, if any.

    The Review page persists confirmed panel edits to
    ``<date_folder>/panel_override.json``, but only the UI's own Run button
    ever read it back — a CLI run against the same output folder silently
    ignored it and fell back to auto-detection. This is the one place the
    CLI applies it, mirroring ui/services/pipeline_runner.py::run_date.

    Returns:
        ``(masks, capture_key)`` — both None when there is no usable override.
    """
    from ui.services.panel_override import load_override, polygons_to_mask
    from ui.state import PanelPolygon

    override = load_override(date_folder.name, results_root=date_folder.parent,
                             output_dir=date_folder)
    if override is None or not override.polygons:
        return None, None

    sensor = cfg.get("sensor", {})
    shape = (int(sensor.get("image_height_px", 1944)),
             int(sensor.get("image_width_px", 2592)))
    masks = {
        band: polygons_to_mask(PanelPolygon(band, tuple(map(tuple, verts))), shape)
        for band, verts in override.polygons.items()
    }
    return masks, override.capture_key


# ======================================================================
# Entry Point
# ======================================================================

def main(argv: Optional[list[str]] = None) -> int:
    """Main entry point.

    Args:
        argv: Command-line arguments (for testing). Defaults to sys.argv.

    Returns:
        Exit code (0 = success, 1 = error).
    """
    args = parse_args(argv)

    # UI runs route through pipeline_worker.py's child process, which pins
    # itself to P-cores (see pipeline_worker._set_high_priority docstring —
    # Windows hybrid scheduler demotes a background window to E-cores). CLI
    # runs bypass that process and never got the pin, so a terminal losing
    # focus hit the same 4x slowdown. Same fix, applied at the one place all
    # CLI invocations route through.
    from pipeline_worker import _set_high_priority
    _set_high_priority()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        return 1

    if args.camera != "auto":
        cfg.setdefault("sensor", {})["camera"] = args.camera

    # Store config path for run log
    cfg["_config_path_"] = str(args.config)

    # Post-hoc plot crop export: CLI overrides + --only-crops convenience mode
    if getattr(args, "only_crops", False):
        args.export_crops = True
        args.steps = "1,2,3,4,5,6"
        args.no_figures = True
        args.no_report = True
        logger.info("--only-crops: restricting to Steps 1-6, crops only, no figures/report/CSV output")
    if getattr(args, "export_crops", False):
        cfg["processing"]["export_plot_crops"] = True
    if args.crop_bands is not None:
        cfg["processing"]["export_plot_crops_bands"] = (
            [] if args.crop_bands.strip().lower() == "none"
            else [b.strip() for b in args.crop_bands.split(",") if b.strip()]
        )
    if args.crop_vis is not None:
        cfg["processing"]["export_plot_crops_vis"] = [v.strip() for v in args.crop_vis.split(",") if v.strip()]

    # Parse steps and dates
    try:
        steps = _parse_steps(args.steps)
    except ValueError as exc:
        logger.error(str(exc))
        return 1

    if getattr(args, "all_dates", False):
        dates = list(ALL_FLIGHT_DATES)
    else:
        if not args.date:
            logger.error("Provide --date YYYYMMDD or --all-dates.")
            return 1
        dates = _parse_dates(args.date)
    if not dates:
        logger.error("No valid dates provided.")
        return 1

    use_ml_canopy = not getattr(args, "no_sam2", False)
    if use_ml_canopy:
        logger.info("Extraction mode: YOLO-rotation v5 + SAM2 ML canopy (--no-sam2 to disable)")
    else:
        logger.info("Extraction mode: geometry-only polygon projection (--no-sam2 active)")

    selected_plot_ids = _parse_plot_ids(args.plot_ids)
    if selected_plot_ids:
        logger.info(
            "Focused plot verification enabled for %d plot(s): %s",
            len(selected_plot_ids),
            sorted(selected_plot_ids),
        )

    output_dir = _resolve_output_dir(cfg, args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("MVER - %d date(s), steps %s", len(dates), steps)
    logger.info("Output directory: %s", output_dir)

    if args.dry_run:
        logger.info("[DRY RUN MODE]")

    # Process each date
    all_ok = True
    for date_str in dates:
        # Report is generated by default; suppressed by --no-report
        do_report = not getattr(args, "no_report", False)
        cfg["_report_flag_"] = do_report

        masks, saved_capture = _load_panel_override_masks(cfg, output_dir / date_str)
        if masks:
            logger.info("Loaded saved panel override for %s (capture %s)",
                        date_str, saved_capture)

        result = run_pipeline_for_date(
            cfg=cfg,
            date_str=date_str,
            steps=steps,
            output_dir=output_dir,
            dry_run=args.dry_run,
            no_figures=getattr(args, "no_figures", False),
            selected_plot_ids=selected_plot_ids or None,
            use_ml_canopy=use_ml_canopy,
            panel_override_masks=masks,
            panel_capture=getattr(args, "panel_capture", None) or saved_capture,
            panel_dls_from_flight=getattr(args, "panel_dls_from_flight", False),
        )
        if "error" in result:
            logger.error("Pipeline failed for %s: %s", date_str, result["error"])
            all_ok = False

    if all_ok:
        logger.info("All dates processed successfully.")
        return 0
    else:
        logger.error("Some dates failed. Check logs for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

