"""
01_metadata/batch.py
====================
Batch EXIF/XMP metadata extraction over all DJI M3M images in a flight folder.

Produces:
    - In-memory  :  list of capture dicts  +  flat pandas.DataFrame
    - On disk    :  <output_dir>/metadata_all.csv

Typical usage
-------------
    from pipeline.metadata.batch import extract_metadata

    metadata_df = extract_metadata(
        raw_dir    = Path("data/raw_images/2025-05-06"),
        output_dir = Path("results"),
    )
"""

from __future__ import annotations

import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# Adjust path so we can import without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import parent package to trigger submodule registration
import pipeline  # noqa: F401
from pipeline.metadata.parser import parse_capture, band_key_from_filename

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Group image files into captures
# ---------------------------------------------------------------------------

def _group_captures(raw_dir: Path) -> dict[str, dict[str, Path]]:
    """
    Scan *raw_dir* for DJI M3M TIF files and group them by capture number
    (the 4-digit sequence in the filename, e.g. 0001 in DJI_*_0001_MS_G.TIF).

    Falls back to CaptureUUID later; here we group by filename index so we can
    pass all 4 paths to parse_capture() at once.

    Returns
    -------
    dict: { capture_index_str → { band_key → Path } }
    """
    tif_files = sorted(raw_dir.glob("DJI_*_MS_*.TIF"))
    captures: dict[str, dict[str, Path]] = defaultdict(dict)  # type: ignore[arg-type]

    for fp in tif_files:
        band_key = band_key_from_filename(fp.name)
        if band_key is None:
            logger.debug("Skipping (unknown band): %s", fp.name)
            continue
        # Extract capture sequence index: DJI_YYYYMMDDHHMMSS_XXXX_MS_*.TIF → XXXX
        parts = fp.stem.split("_")
        cap_idx = parts[2] if len(parts) >= 4 else fp.stem
        captures[cap_idx][band_key] = fp

    return dict(captures)


# ---------------------------------------------------------------------------
# Flatten a single capture dict → one DataFrame row
# ---------------------------------------------------------------------------

EXPECTED_BANDS = ["Green", "Red", "RedEdge", "NIR"]


def _flatten_capture(cap: dict) -> dict:
    """
    Convert a capture dict (from parse_capture) into a flat dict
    suitable for a single DataFrame row.
    """
    row: dict = {}

    # Common fields
    common = cap.get("common", {})
    for k, v in common.items():
        if isinstance(v, dict):       # e.g. DewarpData
            for dk, dv in v.items():
                row[f"dewarp_{dk}"] = dv
        else:
            row[k] = v

    # Per-band radiometric fields
    bands = cap.get("bands", {})
    for band in EXPECTED_BANDS:
        bm = bands.get(band, {})
        prefix = band.lower().replace("rededge", "re")
        for field in [
            "SensorGain", "SensorGainAdjustment", "ExposureTime",
            "Irradiance", "BlackLevel", "VignettingData",
            "CalibratedOpticalCenterX", "CalibratedOpticalCenterY",
            "CalibratedFocalLength", "LS_status",
            "RelativeOpticalCenterX", "RelativeOpticalCenterY",
        ]:
            val = bm.get(field)
            # VignettingData is a list → store as individual coefficients
            if field == "VignettingData" and isinstance(val, list):
                for i, coef in enumerate(val):
                    row[f"{prefix}_vignette_k{i}"] = coef
            elif field == "CalibratedHMatrix":
                pass  # stored separately — too large for a flat row
            else:
                row[f"{prefix}_{field}"] = val

        # HMatrix stored as flat 9 elements
        hmat = bm.get("CalibratedHMatrix")
        if hmat is not None:
            flat = hmat.flatten() if hasattr(hmat, "flatten") else hmat
            for i, v in enumerate(flat):
                row[f"{prefix}_hmat_{i}"] = v

        # Parse errors
        if "error" in bm:
            row[f"{prefix}_parse_error"] = bm["error"]

    return row


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def extract_metadata(
    raw_dir: Path,
    output_dir: Path | None = None,
    rtk_flag_required: int | None = 50,
    progress: "Callable[[int, int], None] | None" = None,
) -> pd.DataFrame:
    """
    Batch-extract metadata from all M3M captures in *raw_dir*.

    Parameters
    ----------
    raw_dir : Path
        Date folder containing DJI_*_MS_*.TIF files.
    output_dir : Path, optional
        If provided, writes ``metadata_all.csv`` there.
    rtk_flag_required : int or None
        If set, captures with RtkFlag != this value are flagged (not removed).

    Returns
    -------
    pd.DataFrame
        One row per capture. Key columns include CaptureUUID, GPS,
        VZA_deg, per-band SensorGain / ExposureTime / Irradiance, etc.
    """
    raw_dir = Path(raw_dir)
    captures_map = _group_captures(raw_dir)

    if not captures_map:
        logger.warning("No DJI M3M TIF files found in %s", raw_dir)
        return pd.DataFrame()

    logger.info("Found %d capture groups in %s", len(captures_map), raw_dir)

    rows = []
    parse_errors = []
    total = len(captures_map)
    for i, (cap_idx, band_paths) in enumerate(captures_map.items(), start=1):
        if progress is not None:
            progress(i, total)
        missing = [b for b in EXPECTED_BANDS if b not in band_paths]
        if missing:
            logger.warning("Capture %s missing bands: %s — skipping", cap_idx, missing)
            continue

        try:
            cap = parse_capture(band_paths)
        except Exception as exc:
            logger.error("parse_capture failed for %s: %s", cap_idx, exc)
            parse_errors.append({"capture_idx": cap_idx, "error": str(exc)})
            continue

        row = _flatten_capture(cap)
        row["capture_idx"] = cap_idx

        # RTK quality flag
        if rtk_flag_required is not None:
            row["FLAG_RTK"] = int(
                row.get("RtkFlag") != rtk_flag_required
            )
        else:
            row["FLAG_RTK"] = 0

        row["FLAG_SURVEY"] = int(row.get("SurveyingMode") != 1)

        rows.append(row)

    if parse_errors:
        logger.warning("%d captures failed to parse; see log for details.", len(parse_errors))

    df = pd.DataFrame(rows)

    if df.empty:
        logger.warning("metadata DataFrame is empty — check image folder.")
        return df

    # Sort by capture index (filename order ≈ time order)
    df = df.sort_values("capture_idx").reset_index(drop=True)

    logger.info(
        "Metadata extracted: %d captures, %d flagged (RTK), %d flagged (Survey mode)",
        len(df),
        int(df["FLAG_RTK"].sum()) if "FLAG_RTK" in df.columns else 0,
        int(df["FLAG_SURVEY"].sum()) if "FLAG_SURVEY" in df.columns else 0,
    )

    # Write CSV
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "metadata_all.csv"
        df.to_csv(out_path, index=False)
        logger.info("Saved: %s", out_path)

    return df


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if len(sys.argv) < 3:
        print("Usage: python batch.py <raw_dir> <output_dir>")
        sys.exit(1)

    df = extract_metadata(
        raw_dir    = Path(sys.argv[1]),
        output_dir = Path(sys.argv[2]),
    )
    print(f"\n{'='*60}")
    print(f"Result: {len(df)} rows × {len(df.columns)} columns")
    if not df.empty:
        print(df[["capture_idx", "CaptureUUID", "GpsLatitude",
                   "GpsLongitude", "VZA_deg", "FLAG_RTK"]].to_string())
