"""Offline geometric and photometric augmentation for canopy training images.

Reads PNG + LabelMe JSON pairs from dataset/images/train/, skips validation-date
images (2025-06-25, 2025-07-01), and writes 10 augmented variants per base image
into dataset/images_aug/train/.

Augmentations:
  orig       – identity (copy)
  hflip      – horizontal flip
  vflip      – vertical flip
  rot90      – 90° CW rotation
  rot90_hf   – 90° CW + horizontal flip
  rot180     – 180° rotation
  rot270     – 270° CW rotation
  rot270_hf  – 270° CW + horizontal flip
  bright     – brightness +20 %
  dark       – brightness −20 %

Polygon coordinates in JSON are transformed to match each augmentation so
that the resulting label files are consistent with the augmented image geometry.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = REPO_ROOT / "canopy_segment" / "data_v2" / "train"
OUTPUT_DIR = REPO_ROOT / "canopy_segment" / "yolo26" / "dataset" / "images_aug" / "train"
VAL_DATES = ("2025-06-25", "2025-07-01")


def _progress_interval(total_items: int, max_updates: int = 20) -> int:
    if total_items <= 0:
        return 1
    return max(1, (total_items + max_updates - 1) // max_updates)


def _log_progress(
    label: str,
    current: int,
    total: int,
    start_time: float,
    extra: str = "",
) -> None:
    elapsed = max(time.time() - start_time, 1e-6)
    rate = current / elapsed
    remaining = max(total - current, 0)
    eta = remaining / rate if rate > 0 else float("inf")
    percent = (current / total * 100.0) if total > 0 else 100.0
    eta_text = f" ETA {eta:6.1f}s" if np.isfinite(eta) else " ETA   inf"
    suffix = f" | {extra}" if extra else ""
    logger.info(
        "%s: %d/%d (%.1f%%) | elapsed %.1fs%s%s",
        label,
        current,
        total,
        percent,
        elapsed,
        eta_text,
        suffix,
    )


# ---------------------------------------------------------------------------
# Point-transform helpers
# ---------------------------------------------------------------------------

PointList = list[list[float]]


def _transform_points_hflip(points: PointList, W: int, _H: int) -> PointList:
    return [[W - 1 - p[0], p[1]] for p in points]


def _transform_points_vflip(points: PointList, _W: int, H: int) -> PointList:
    return [[p[0], H - 1 - p[1]] for p in points]


def _transform_points_rot90(points: PointList, W: int, H: int) -> PointList:
    # 90° CW: (x, y) → (H-1-y, x); new size becomes (H, W)
    return [[H - 1 - p[1], p[0]] for p in points]


def _transform_points_rot180(points: PointList, W: int, H: int) -> PointList:
    return [[W - 1 - p[0], H - 1 - p[1]] for p in points]


def _transform_points_rot270(points: PointList, W: int, H: int) -> PointList:
    # 270° CW (= 90° CCW): (x, y) → (y, W-1-x); new size becomes (H, W)
    return [[p[1], W - 1 - p[0]] for p in points]


def _transform_points_rot90_hf(points: PointList, W: int, H: int) -> PointList:
    # rot90 CW then hflip in new coordinate space (new W = H)
    pts = _transform_points_rot90(points, W, H)
    return _transform_points_hflip(pts, H, W)


def _transform_points_rot270_hf(points: PointList, W: int, H: int) -> PointList:
    # rot270 CW then hflip in new coordinate space (new W = H)
    pts = _transform_points_rot270(points, W, H)
    return _transform_points_hflip(pts, H, W)


# ---------------------------------------------------------------------------
# Image-transform helpers (operate on H×W×C numpy arrays)
# ---------------------------------------------------------------------------

def _img_hflip(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.fliplr(img))


def _img_vflip(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.flipud(img))


def _img_rot90(img: np.ndarray) -> np.ndarray:
    # k=-1 → 90° CW
    return np.ascontiguousarray(np.rot90(img, k=-1))


def _img_rot180(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, k=2))


def _img_rot270(img: np.ndarray) -> np.ndarray:
    # k=1 → 90° CCW = 270° CW
    return np.ascontiguousarray(np.rot90(img, k=1))


def _img_rot90_hf(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.fliplr(_img_rot90(img)))


def _img_rot270_hf(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.fliplr(_img_rot270(img)))


def _img_bright(img: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=1.2, beta=0)


def _img_dark(img: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=0.8, beta=0)


# ---------------------------------------------------------------------------
# Augmentation registry
# Each entry: (aug_id, img_fn, pts_fn, new_size_swap)
#   new_size_swap=True  → after transform imageWidth and imageHeight are swapped
# ---------------------------------------------------------------------------

AugSpec = tuple[
    str,
    Callable[[np.ndarray], np.ndarray],
    Callable[[PointList, int, int], PointList] | None,
    bool,
]

AUGMENTATIONS: list[AugSpec] = [
    ("orig",     lambda x: x.copy(),   None,                        False),
    ("hflip",    _img_hflip,            _transform_points_hflip,     False),
    ("vflip",    _img_vflip,            _transform_points_vflip,     False),
    ("rot90",    _img_rot90,            _transform_points_rot90,     True),
    ("rot90_hf", _img_rot90_hf,         _transform_points_rot90_hf,  True),
    ("rot180",   _img_rot180,           _transform_points_rot180,    False),
    ("rot270",   _img_rot270,           _transform_points_rot270,    True),
    ("rot270_hf",_img_rot270_hf,        _transform_points_rot270_hf, True),
    ("bright",   _img_bright,           None,                        False),
    ("dark",     _img_dark,             None,                        False),
]


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def _is_val_image(stem: str, val_dates: tuple[str, ...] = VAL_DATES) -> bool:
    return any(date in stem for date in val_dates)


def _apply_augmentation(
    png_path: Path,
    json_path: Path,
    out_dir: Path,
) -> int:
    img_bgr = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if img_bgr is None:
        logger.warning("Cannot read image: %s", png_path)
        return 0

    data = json.loads(json_path.read_text(encoding="utf-8"))
    W: int = int(data.get("imageWidth") or img_bgr.shape[1])
    H: int = int(data.get("imageHeight") or img_bgr.shape[0])

    written = 0
    for aug_id, img_fn, pts_fn, size_swap in AUGMENTATIONS:
        aug_img = img_fn(img_bgr)
        new_W = H if size_swap else W
        new_H = W if size_swap else H

        aug_data = {k: v for k, v in data.items()}  # shallow copy
        aug_data["imageWidth"] = new_W
        aug_data["imageHeight"] = new_H
        aug_data["imagePath"] = f"{png_path.stem}__{aug_id}.png"

        if pts_fn is not None:
            new_shapes = []
            for shape in data.get("shapes", []):
                new_shape = {k: v for k, v in shape.items()}
                new_shape["points"] = pts_fn(
                    [list(p) for p in shape["points"]], W, H
                )
                new_shapes.append(new_shape)
            aug_data["shapes"] = new_shapes

        out_png = out_dir / f"{png_path.stem}__{aug_id}.png"
        out_json = out_dir / f"{png_path.stem}__{aug_id}.json"
        cv2.imwrite(str(out_png), aug_img)
        out_json.write_text(json.dumps(aug_data, ensure_ascii=False, indent=2), encoding="utf-8")
        written += 1

    return written


def augment_dataset(
    source_dir: Path = SOURCE_DIR,
    output_dir: Path = OUTPUT_DIR,
    clean: bool = False,
    val_dates: tuple[str, ...] = VAL_DATES,
) -> dict[str, int]:
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {"base_images": 0, "skipped_val": 0, "variants_written": 0}
    candidate_pngs = sorted(source_dir.glob("*.png"))
    total_candidates = len(candidate_pngs)
    progress_step = _progress_interval(total_candidates)
    start_time = time.time()

    for index, png_path in enumerate(candidate_pngs, start=1):
        stem = png_path.stem
        json_path = png_path.with_suffix(".json")
        if not json_path.exists():
            logger.warning("No JSON for %s — skipping", stem)
            if index == 1 or index == total_candidates or index % progress_step == 0:
                _log_progress("Augmentation", index, total_candidates, start_time, extra=f"last={stem} skipped")
            continue

        if _is_val_image(stem, val_dates):
            stats["skipped_val"] += 1
            if index == 1 or index == total_candidates or index % progress_step == 0:
                _log_progress(
                    "Augmentation",
                    index,
                    total_candidates,
                    start_time,
                    extra=f"last={stem} val_skipped={stats['skipped_val']}",
                )
            continue

        stats["base_images"] += 1
        n = _apply_augmentation(png_path, json_path, output_dir)
        stats["variants_written"] += n
        logger.debug("  %s → %d variants", stem, n)
        if index == 1 or index == total_candidates or index % progress_step == 0:
            _log_progress(
                "Augmentation",
                index,
                total_candidates,
                start_time,
                extra=f"last={stem} variants={stats['variants_written']}",
            )

    logger.info(
        "Augmentation complete: %d base images × %d augmentations = %d files written "
        "(%d val-date images skipped)",
        stats["base_images"],
        len(AUGMENTATIONS),
        stats["variants_written"],
        stats["skipped_val"],
    )
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline augmentation for canopy training images."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=SOURCE_DIR,
        help="Source directory containing PNG + JSON pairs (default: dataset/images/train/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory for augmented pairs (default: dataset/images_aug/train/).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove and recreate the output directory before writing.",
    )
    parser.add_argument(
        "--val-dates",
        nargs="*",
        default=list(VAL_DATES),
        help="Date strings to exclude from augmentation and keep for validation.",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_parser().parse_args()
    stats = augment_dataset(
        source_dir=args.source,
        output_dir=args.output,
        clean=args.clean,
        val_dates=tuple(args.val_dates),
    )
    logger.info(
        "Output: %s  (%d PNG+JSON pairs)",
        args.output.resolve(),
        stats["variants_written"],
    )


if __name__ == "__main__":
    main()
