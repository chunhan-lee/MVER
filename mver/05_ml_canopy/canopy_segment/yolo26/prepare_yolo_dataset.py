"""Prepare a YOLO detection dataset from canopy LabelMe annotations.

This script supports both the original full dataset and a smaller inline-only
pilot subset for fast iteration. It converts polygon annotations into a
single-class YOLO dataset under canopy_segment/yolo26/yolo_dataset.
"""

from __future__ import annotations

import json
import logging
import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, cast

from PIL import Image

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
# Legacy annotation sources — used by full_dataset / inline_only_pilot experiments
TRAIN_SOURCE = REPO_ROOT / "canopy_segment" / "data_v1" / "train"
TEST_SOURCE = REPO_ROOT / "canopy_segment" / "data_v1" / "test"
OUTPUT_ROOT = REPO_ROOT / "canopy_segment" / "yolo26" / "yolo_dataset"
VAL_DATES = ("2025-06-25", "2025-07-01")
CLASS_NAME = "canopy"
MIN_BOX_SIZE = 4.0
INLINE_LABEL_SOURCE = REPO_ROOT / "canopy_segment" / "data_v1" / "205-05-06_lineandtrun" / "in_line"

# New annotation sources — used by new_full / new_full_aug experiments
NEW_ANNO_TRAIN = REPO_ROOT / "canopy_segment" / "data_v2" / "train"
NEW_ANNO_TEST = REPO_ROOT / "canopy_segment" / "data_v2" / "test"
NEW_ANNO_AUG = REPO_ROOT / "canopy_segment" / "yolo26" / "dataset" / "images_aug" / "train"
NEW_VAL_DATES = ("2025-06-25", "2025-07-01")

DEFAULT_EXPERIMENT = "new_full_aug"
FULL_DATASET_EXPERIMENT = "full_dataset"
INLINE_ONLY_EXPERIMENT = "inline_only_pilot"
INLINE_TRAIN_CAPTURE = "0022"
INLINE_TEST_STEMS = (
    "2025-05-06_0001_nir_r_g",
    "2025-05-06_0002_nir_r_g",
    "2025-05-06_0003_nir_r_g",
    "2025-05-06_0004_nir_r_g",
    "2025-05-06_0005_nir_r_g",
)
INLINE_TRAIN_STEMS = tuple(
    f"{date}_{INLINE_TRAIN_CAPTURE}_nir_r_g"
    for date in (
        "2025-04-25",
        "2025-04-28",
        "2025-05-06",
        "2025-05-12",
        "2025-05-20",
        "2025-06-03",
        "2025-06-10",
        "2025-06-18",
        "2025-06-25",
        "2025-07-01",
    )
)


@dataclass(frozen=True)
class SampleAnnotation:
    """Single image annotation bundle."""

    image_path: Path
    boxes: tuple[tuple[float, float, float, float], ...]
    width: int
    height: int


@dataclass(frozen=True)
class DatasetExperiment:
    """Explicit dataset experiment definition."""

    name: str
    train_samples: tuple[tuple[Path, str], ...]
    val_samples: tuple[tuple[Path, str], ...]
    test_samples: tuple[tuple[Path, str], ...]
    description: str


def _sample_refs(source_root: Path, stems: tuple[str, ...]) -> tuple[tuple[Path, str], ...]:
    return tuple((source_root, stem) for stem in stems)


INLINE_VAL_STEMS = (
    "2025-04-25_0022_nir_r_g",
    "2025-05-06_0022_nir_r_g",
    "2025-05-20_0022_nir_r_g",
    "2025-06-18_0022_nir_r_g",
    "2025-07-01_0022_nir_r_g",
)


def _scan_new_anno_dir(
    source_root: Path,
    val_dates: tuple[str, ...],
    split: str,
) -> tuple[tuple[Path, str], ...]:
    """Collect (source_root, stem) pairs from a flat annotation directory.

    split='train'  → exclude val-date images
    split='val'    → include only val-date images
    split='test'   → include all images (test directory has no val split)

    Returns an empty tuple if the directory does not yet exist so that the
    module can be imported before augment_dataset.py has been run.
    """
    if not source_root.exists():
        return ()
    refs: list[tuple[Path, str]] = []
    for json_path in sorted(source_root.glob("*.json")):
        stem = json_path.stem
        is_val = any(date in stem for date in val_dates)
        if split == "train" and is_val:
            continue
        if split == "val" and not is_val:
            continue
        refs.append((source_root, stem))
    return tuple(refs)


EXPERIMENTS: dict[str, DatasetExperiment] = {
    INLINE_ONLY_EXPERIMENT: DatasetExperiment(
        name=INLINE_ONLY_EXPERIMENT,
        train_samples=_sample_refs(TEST_SOURCE, INLINE_TRAIN_STEMS),
        val_samples=_sample_refs(TEST_SOURCE, INLINE_VAL_STEMS),
        test_samples=_sample_refs(INLINE_LABEL_SOURCE, INLINE_TEST_STEMS),
        description=(
            "Inline-only pilot subset. Train uses the existing inline capture 0022 "
            "across all 10 dates. Validation uses five held-in-train dates from the same "
            "capture ID, while test uses five separate inline-only 2025-05-06 captures."
        ),
    ),
    "new_full": DatasetExperiment(
        name="new_full",
        train_samples=_scan_new_anno_dir(NEW_ANNO_TRAIN, NEW_VAL_DATES, "train"),
        val_samples=_scan_new_anno_dir(NEW_ANNO_TRAIN, NEW_VAL_DATES, "val"),
        test_samples=_scan_new_anno_dir(NEW_ANNO_TEST, NEW_VAL_DATES, "test"),
        description=(
            "Full new annotation set without offline augmentation. "
            "Train: 80 images (8 earliest dates × 10 captures). "
            "Val: 20 images (2025-06-25 + 2025-07-01). "
            "Test: 50 images from dataset/images/test/."
        ),
    ),
    "new_full_aug": DatasetExperiment(
        name="new_full_aug",
        train_samples=_scan_new_anno_dir(NEW_ANNO_AUG, NEW_VAL_DATES, "train"),
        val_samples=_scan_new_anno_dir(NEW_ANNO_TRAIN, NEW_VAL_DATES, "val"),
        test_samples=_scan_new_anno_dir(NEW_ANNO_TEST, NEW_VAL_DATES, "test"),
        description=(
            "Full new annotation set with offline augmentation (10 variants per base image). "
            "Train: ~800 augmented images from dataset/images_aug/train/. "
            "Val: 20 original images (2025-06-25 + 2025-07-01). "
            "Test: 50 images from dataset/images/test/. "
            "Run augment_dataset.py before using this experiment."
        ),
    ),
}


def _ensure_logging() -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _iter_json_files(directory: Path) -> Iterable[Path]:
    return sorted(directory.glob("*.json"))


def _load_image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def _extract_boxes(json_path: Path) -> SampleAnnotation | None:
    image_path = json_path.with_suffix(".png")
    if not image_path.exists():
        logger.warning("Skip %s: missing image", json_path.name)
        return None

    data = json.loads(json_path.read_text(encoding="utf-8"))
    width = int(data.get("imageWidth") or 0)
    height = int(data.get("imageHeight") or 0)
    if width <= 0 or height <= 0:
        width, height = _load_image_size(image_path)

    boxes: list[tuple[float, float, float, float]] = []
    for shape in data.get("shapes", []):
        if shape.get("label") != CLASS_NAME:
            continue
        points = shape.get("points", [])
        if len(points) < 3:
            continue
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        x1, x2 = max(0.0, min(xs)), min(float(width), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(height), max(ys))
        if x2 - x1 < MIN_BOX_SIZE or y2 - y1 < MIN_BOX_SIZE:
            continue
        boxes.append((x1, y1, x2, y2))

    if not boxes:
        logger.warning("Skip %s: no usable canopy annotations", json_path.name)
        return None

    return SampleAnnotation(
        image_path=image_path,
        boxes=tuple(boxes),
        width=width,
        height=height,
    )


def _resolve_sample(sample_ref: tuple[Path, str]) -> SampleAnnotation:
    source_root, stem = sample_ref
    json_path = source_root / f"{stem}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Unable to resolve configured sample stem: {json_path}")
    sample = _extract_boxes(json_path)
    if sample is None:
        raise RuntimeError(f"Configured sample has no usable annotation: {json_path}")
    return sample


def _to_yolo_row(box: tuple[float, float, float, float], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    x_center = ((x1 + x2) * 0.5) / width
    y_center = ((y1 + y2) * 0.5) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def _split_name(sample: SampleAnnotation, source_root: Path) -> str:
    if source_root == TEST_SOURCE:
        return "test"
    if any(date in sample.image_path.name for date in VAL_DATES):
        return "val"
    return "train"


def _write_sample(sample: SampleAnnotation, split: str) -> int:
    image_dir = OUTPUT_ROOT / "images" / split
    label_dir = OUTPUT_ROOT / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    target_image = image_dir / sample.image_path.name
    target_label = label_dir / f"{sample.image_path.stem}.txt"

    shutil.copy2(sample.image_path, target_image)
    rows = [_to_yolo_row(box, sample.width, sample.height) for box in sample.boxes]
    target_label.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def _clear_previous_output() -> None:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)


def _write_dataset_yaml() -> None:
    yaml_path = OUTPUT_ROOT / "dataset.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {OUTPUT_ROOT.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                f"  0: {CLASS_NAME}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _validate_sources(experiment_name: str = "") -> None:
    for source_root in (TRAIN_SOURCE, TEST_SOURCE):
        if not source_root.exists():
            raise FileNotFoundError(f"Missing source directory: {source_root}")
    if not INLINE_LABEL_SOURCE.exists():
        logger.warning("Inline label source not found: %s", INLINE_LABEL_SOURCE)
    if "new_full" in experiment_name:
        for src in (NEW_ANNO_TRAIN, NEW_ANNO_TEST):
            if not src.exists():
                raise FileNotFoundError(f"Missing new annotation source: {src}")
    if experiment_name == "new_full_aug" and not NEW_ANNO_AUG.exists():
        raise FileNotFoundError(
            f"Augmented source not found: {NEW_ANNO_AUG}\n"
            "Run `python canopy_segment/yolo26/augment_dataset.py` first."
        )


def _validate_summary(summary: dict[str, dict[str, int]]) -> None:
    required_splits = ("train", "val", "test")
    empty_splits = [split for split in required_splits if summary[split]["images"] <= 0]
    if empty_splits:
        joined = ", ".join(empty_splits)
        raise RuntimeError(f"YOLO dataset preparation produced empty splits: {joined}")


def _prepare_full_dataset() -> tuple[dict[str, dict[str, int]], dict[str, list[SampleAnnotation]]]:
    _ensure_logging()
    _validate_sources()

    summary = {
        "train": {"images": 0, "boxes": 0},
        "val": {"images": 0, "boxes": 0},
        "test": {"images": 0, "boxes": 0},
    }
    grouped_samples: dict[str, list[SampleAnnotation]] = {"train": [], "val": [], "test": []}

    for source_root in (TRAIN_SOURCE, TEST_SOURCE):
        for json_path in _iter_json_files(source_root):
            sample = _extract_boxes(json_path)
            if sample is None:
                continue
            split = _split_name(sample, source_root)
            grouped_samples[split].append(sample)
            summary[split]["images"] += 1
            summary[split]["boxes"] += len(sample.boxes)

    return summary, grouped_samples


def _prepare_explicit_experiment(experiment: DatasetExperiment) -> tuple[dict[str, dict[str, int]], dict[str, list[SampleAnnotation]]]:
    summary = {
        "train": {"images": 0, "boxes": 0},
        "val": {"images": 0, "boxes": 0},
        "test": {"images": 0, "boxes": 0},
    }
    grouped_samples: dict[str, list[SampleAnnotation]] = {"train": [], "val": [], "test": []}
    split_lookup = {
        "train": experiment.train_samples,
        "val": experiment.val_samples,
        "test": experiment.test_samples,
    }
    for split, sample_refs in split_lookup.items():
        for sample_ref in sample_refs:
            sample = _resolve_sample(sample_ref)
            grouped_samples[split].append(sample)
            summary[split]["images"] += 1
            summary[split]["boxes"] += len(sample.boxes)

    return summary, grouped_samples


def prepare_dataset(experiment_name: str = DEFAULT_EXPERIMENT) -> dict[str, object]:
    _ensure_logging()
    _validate_sources(experiment_name)

    if experiment_name == FULL_DATASET_EXPERIMENT:
        summary, grouped_samples = _prepare_full_dataset()
        description = "Original full train/val/test dataset built from canopy_segment/data_v1/{train,test}."
    else:
        experiment = EXPERIMENTS.get(experiment_name)
        if experiment is None:
            valid = ", ".join([FULL_DATASET_EXPERIMENT, *sorted(EXPERIMENTS)])
            raise KeyError(f"Unknown experiment '{experiment_name}'. Valid options: {valid}")
        summary, grouped_samples = _prepare_explicit_experiment(experiment)
        description = experiment.description

    _validate_summary(summary)
    _clear_previous_output()
    for split, samples in grouped_samples.items():
        for sample in samples:
            _write_sample(sample, split)

    _write_dataset_yaml()
    payload: dict[str, object] = {
        "experiment": experiment_name,
        "description": description,
        "splits": summary,
    }
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare a YOLO detection dataset for canopy boxes.")
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help="Dataset experiment to prepare. Use 'full_dataset' for the original split.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = prepare_dataset(args.experiment)
    split_stats = cast(dict[str, dict[str, int]], summary["splits"])
    logger.info("Prepared YOLO dataset '%s' at %s", summary["experiment"], OUTPUT_ROOT.resolve())
    for split, stats in split_stats.items():
        logger.info("%s: %s images, %s boxes", split, stats["images"], stats["boxes"])


if __name__ == "__main__":
    main()