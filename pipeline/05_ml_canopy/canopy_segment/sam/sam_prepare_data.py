"""
Prepare NIR-R-G composite images for SAM fine-tuning.

Preprocessing chain (per band):
    Raw DN -> Dewarp (cv2.undistort) -> Vignette correction
           -> CalibratedHMatrix band alignment -> percentile stretch -> uint8

Border handling:
    Any pixel where at least one band is NaN (from Dewarp or band-alignment
    out-of-bounds regions) is set to pure black (0,0,0) in the composite.
    This prevents the model from learning noise at image boundaries.

Edge crop:
    EDGE_CROP_RATIO fraction is removed from each of the four edges to eliminate
    the low-resolution border and NaN black margins introduced by dewarp /
    band-alignment. Default = 0.10 (10% per side).

Output:
    canopy_segment/data/
        train/{date}_{capture}_nir_r_g.png   (overwrites existing)
        test/{date}_{capture}_nir_r_g.png    (overwrites existing)
        split_info.json
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.metadata.parser import _parse_single_band
from pipeline.calibration.dewarp import apply_dewarp_from_meta
from pipeline.calibration.vignette import (
    build_vignette_map_from_meta,
    apply_vignette_correction,
)
from pipeline.band_align.registration import apply_band_alignment_from_meta

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
RAW_ROOT = Path("data/raw_images")
OUT_ROOT = Path("canopy_segment/data")

TRAIN_CAPTURE_IDS = ["0015", "0028", "0041", "0055", "0068"]
TEST_CAPTURE_IDS  = ["0008", "0022", "0034", "0048", "0075"]

PLOW, PHIGH = 1, 99
BAND_KEY = {"G": "Green", "R": "Red", "NIR": "NIR"}
EDGE_CROP_RATIO = 0.10  # fraction to remove from each of the four edges


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_band_file(date_dir: Path, capture_id: str, band: str) -> Path | None:
    matches = glob.glob(str(date_dir / f"DJI_*_{capture_id}_MS_{band}.TIF"))
    return Path(matches[0]) if matches else None


def read_band(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def stretch_to_uint8(arr: np.ndarray, bounds: tuple[float, float] | None = None) -> np.ndarray:
    """Percentile stretch ignoring NaN and zero-border pixels.

    `bounds`, if given, overrides the per-image [p1, p99] with a shared
    (lo, hi) so multiple images stretch onto the same scale — see
    compute_reference_band_bounds. Default (None) keeps the original
    per-image behaviour used for SAM training-data prep.
    """
    if bounds is not None:
        lo, hi = bounds
    else:
        finite_pos = arr[np.isfinite(arr) & (arr > 0)]
        if finite_pos.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        lo, hi = np.percentile(finite_pos, [PLOW, PHIGH])
        if hi <= lo:
            hi = lo + 1.0
    stretched = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0)
    return np.nan_to_num(stretched, nan=0.0).astype(np.uint8)


def compose_nir_r_g(
    nir: np.ndarray,
    r: np.ndarray,
    g: np.ndarray,
    band_bounds: dict[str, tuple[float, float]] | None = None,
) -> np.ndarray:
    """Stack NIR/R/G into uint8 RGB. Pixels where ANY band is NaN -> black.

    `band_bounds` (keys "NIR"/"Red"/"Green"), if given, is forwarded to
    stretch_to_uint8 for a shared, cross-capture-consistent stretch.
    """
    nan_mask = np.isnan(nir) | np.isnan(r) | np.isnan(g)
    bb = band_bounds or {}
    out = np.stack([
        stretch_to_uint8(nir, bb.get("NIR")),
        stretch_to_uint8(r, bb.get("Red")),
        stretch_to_uint8(g, bb.get("Green")),
    ], axis=2)
    out[nan_mask] = 0  # black out any border region with missing band data
    return out


def crop_edges(img: np.ndarray, ratio: float = EDGE_CROP_RATIO) -> np.ndarray:
    """Remove `ratio` fraction from each of the four edges."""
    H, W = img.shape[:2]
    cy = int(H * ratio)
    cx = int(W * ratio)
    return img[cy : H - cy, cx : W - cx]


# --------------------------------------------------------------------------- #
# Per-capture processing
# --------------------------------------------------------------------------- #
def _load_aligned_bands(date_dir: Path, capture_id: str) -> dict[str, np.ndarray] | None:
    """Dewarp + vignette + band-align each of G/R/NIR. None if unusable."""
    from pipeline.cameras import active_backend

    backend = active_backend()
    if backend is not None:
        return backend.aligned_bands(date_dir, capture_id)
    band_paths = {s: find_band_file(date_dir, capture_id, s) for s in ("G", "R", "NIR")}
    missing = [b for b, p in band_paths.items() if p is None]
    if missing:
        print(f"    SKIP cap{capture_id}: missing bands {missing}")
        return None

    band_metas = {}
    for short, path in band_paths.items():
        meta = _parse_single_band(path)
        if meta.get("CalibratedHMatrix") is None:
            print(f"    SKIP cap{capture_id}: CalibratedHMatrix missing for {short}")
            return None
        band_metas[BAND_KEY[short]] = meta

    aligned = {}
    for short, path in band_paths.items():
        name = BAND_KEY[short]
        meta = band_metas[name]

        raw = read_band(path)

        # Step 1: Dewarp (lens distortion correction)
        dewarped = apply_dewarp_from_meta(raw, meta)

        # Step 2: Vignette correction
        H, W = dewarped.shape
        vmap = build_vignette_map_from_meta(meta, height=H, width=W)
        corrected = apply_vignette_correction(dewarped, vmap)

        # Step 3: CalibratedHMatrix band alignment
        aligned[name] = apply_band_alignment_from_meta(corrected, meta)

    return aligned


def band_percentiles(aligned: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """Per-band (p1, p99) from already-aligned arrays (same rule as
    stretch_to_uint8's default), for building a shared cross-capture bound.
    """
    bounds: dict[str, tuple[float, float]] = {}
    for name, arr in aligned.items():
        finite_pos = arr[np.isfinite(arr) & (arr > 0)]
        if finite_pos.size == 0:
            bounds[name] = (0.0, 1.0)
            continue
        lo, hi = np.percentile(finite_pos, [PLOW, PHIGH])
        bounds[name] = (float(lo), float(hi) if hi > lo else float(lo) + 1.0)
    return bounds


def compute_reference_band_bounds(
    date_dir: Path, capture_ids: list[str],
) -> dict[str, tuple[float, float]] | None:
    """Median per-band (p1, p99) across a handful of sample captures.

    stretch_to_uint8's default independently re-stretches every image's own
    histogram to [0, 255], which drifts the overall colour cast from capture
    to capture even when the underlying scene is similar (some captures'
    false-colour composites come out noticeably redder than their
    neighbours). Passing this result as `band_bounds` to compose_nir_r_g puts
    every capture in a flight on the same scale instead. None if no sample
    capture could be loaded.
    """
    per_capture = []
    for cap_id in capture_ids:
        aligned = _load_aligned_bands(date_dir, cap_id)
        if aligned is not None:
            per_capture.append(band_percentiles(aligned))
    if not per_capture:
        return None
    return {
        name: (
            float(np.median([b[name][0] for b in per_capture])),
            float(np.median([b[name][1] for b in per_capture])),
        )
        for name in per_capture[0]
    }


def process_capture(
    date_dir: Path,
    capture_id: str,
    band_bounds: dict[str, tuple[float, float]] | None = None,
):
    aligned = _load_aligned_bands(date_dir, capture_id)
    if aligned is None:
        return None
    composite = compose_nir_r_g(aligned["NIR"], aligned["Red"], aligned["Green"], band_bounds)
    return crop_edges(composite)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    date_dirs = sorted(
        d for d in RAW_ROOT.iterdir()
        if d.is_dir() and d.name[0].isdigit()
    )
    if not date_dirs:
        print(f"No date directories found under {RAW_ROOT}")
        return

    all_dates = [d.name for d in date_dirs]
    print(f"Dates found  : {all_dates}")
    print(f"Train caps   : {TRAIN_CAPTURE_IDS}")
    print(f"Test  caps   : {TEST_CAPTURE_IDS}")
    print(f"Preprocessing: Raw DN -> Dewarp -> Vignette -> BandAlign -> uint8 -> EdgeCrop")
    print(f"Border fix   : union NaN mask -> black (0,0,0)")
    print(f"Edge crop    : {EDGE_CROP_RATIO*100:.0f}% per side (EDGE_CROP_RATIO={EDGE_CROP_RATIO})")
    print()

    train_dir = OUT_ROOT / "train"
    test_dir  = OUT_ROOT / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        ("train", train_dir, TRAIN_CAPTURE_IDS),
        ("test",  test_dir,  TEST_CAPTURE_IDS),
    ]
    saved = {"train": 0, "test": 0}

    for split, out_dir, cap_ids in splits:
        print(f"=== {split.upper()} ===")
        for date_dir in date_dirs:
            date_tag = date_dir.name
            print(f"  [{date_tag}]")
            for cap_id in cap_ids:
                print(f"    cap{cap_id} ...", end="", flush=True)
                img = process_capture(date_dir, cap_id)
                if img is None:
                    continue
                fname = f"{date_tag}_{cap_id}_nir_r_g.png"
                Image.fromarray(img).save(out_dir / fname)
                saved[split] += 1
                print(f" saved.")

    # Update split_info.json
    split_info = {
        "train_capture_ids": TRAIN_CAPTURE_IDS,
        "test_capture_ids":  TEST_CAPTURE_IDS,
        "split_by": "capture_id (same dates in train and test)",
        "preprocessing": "Dewarp + Vignette + BandAlign + percentile_stretch + EdgeCrop",
        "border_fill": "black (0,0,0) where any band is NaN",
        "edge_crop_ratio": EDGE_CROP_RATIO,
        "train": sorted(p.name for p in train_dir.glob("*.png")),
        "test":  sorted(p.name for p in test_dir.glob("*.png")),
        "val":   "(not generated - all remaining captures)",
    }
    (OUT_ROOT / "split_info.json").write_text(
        json.dumps(split_info, indent=2), encoding="utf-8"
    )

    print(f"\nDone.")
    print(f"  Train: {saved['train']} images -> {train_dir}/")
    print(f"  Test : {saved['test']}  images -> {test_dir}/")


if __name__ == "__main__":
    main()

