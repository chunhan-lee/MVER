"""Build an inline-only annotation dataset under canopy_segment/yolo26/dataset.

This creates false-colour NIR-R-G images for a fixed set of inline capture IDs
across all available dates, then copies any existing LabelMe JSON annotations
into the same image folders to make manual annotation easier.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_prepare_module() -> ModuleType:
    module_path = ROOT / "canopy_segment" / "sam" / "sam_prepare_data.py"
    spec = importlib.util.spec_from_file_location("sam_prepare_data", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sam_prepare_data = _load_prepare_module()

RAW_ROOT = ROOT / "data" / "raw_images"
OUTPUT_ROOT = ROOT / "canopy_segment" / "yolo26" / "dataset"
CLASSIFICATION_SUMMARY = ROOT / "canopy_segment" / "data" / "205-05-06_lineandtrun" / "classification_summary.csv"
SOURCE_DATE = "2025-05-06"
TRAIN_ID_COUNT = 10
TEST_ID_COUNT = 5
RANDOM_SEED = 20260518
JSON_SOURCES = (
    ROOT / "canopy_segment" / "data" / "205-05-06_lineandtrun" / "in_line",
    ROOT / "canopy_segment" / "data" / "test",
    ROOT / "canopy_segment" / "data" / "train",
)


def _date_dirs() -> list[Path]:
    return sorted(path for path in RAW_ROOT.iterdir() if path.is_dir() and path.name[:4].isdigit())


def _annotated_stems() -> set[str]:
    stems: set[str] = set()
    for source_dir in JSON_SOURCES:
        stems.update(path.stem for path in source_dir.glob("*.json"))
    return stems


def _line_runs() -> list[list[str]]:
    rows: list[str] = []
    with CLASSIFICATION_SUMMARY.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["final_group"] == "in_line":
                rows.append(str(row["capture_idx"]).zfill(4))

    runs: list[list[str]] = []
    current: list[str] = []
    for capture_id in rows:
        if not current or int(capture_id) == int(current[-1]) + 1:
            current.append(capture_id)
            continue
        runs.append(current)
        current = [capture_id]
    if current:
        runs.append(current)
    return runs


def _select_capture_ids() -> tuple[list[str], list[str], list[dict[str, Any]]]:
    rng = random.Random(RANDOM_SEED)
    annotated = _annotated_stems()
    runs = _line_runs()

    per_line_selected: list[list[str]] = []
    for run in runs:
        annotated_ids = [capture_id for capture_id in run if f"{SOURCE_DATE}_{capture_id}_nir_r_g" in annotated]
        available = annotated_ids or run
        per_line_selected.append([rng.choice(available)])

    total_required = TRAIN_ID_COUNT + TEST_ID_COUNT
    while sum(len(ids) for ids in per_line_selected) < total_required:
        eligible_lines = [index for index, run in enumerate(runs) if len(per_line_selected[index]) < len(run)]
        if not eligible_lines:
            raise RuntimeError("Not enough inline captures to satisfy requested train/test counts")
        line_index = rng.choice(eligible_lines)
        remaining = [capture_id for capture_id in runs[line_index] if capture_id not in per_line_selected[line_index]]
        per_line_selected[line_index].append(rng.choice(remaining))

    selected_items: list[tuple[int, str]] = []
    for line_index, capture_ids in enumerate(per_line_selected):
        for capture_id in capture_ids:
            selected_items.append((line_index, capture_id))

    non_annotated = [item for item in selected_items if f"{SOURCE_DATE}_{item[1]}_nir_r_g" not in annotated]
    annotated_items = [item for item in selected_items if f"{SOURCE_DATE}_{item[1]}_nir_r_g" in annotated]
    rng.shuffle(non_annotated)
    rng.shuffle(annotated_items)

    test_items: list[tuple[int, str]] = []
    used_test_lines: set[int] = set()
    for item in non_annotated + annotated_items:
        if item[0] in used_test_lines:
            continue
        test_items.append(item)
        used_test_lines.add(item[0])
        if len(test_items) == TEST_ID_COUNT:
            break

    if len(test_items) < TEST_ID_COUNT:
        raise RuntimeError("Unable to select enough test IDs across distinct lines")

    test_ids = [capture_id for _line_index, capture_id in sorted(test_items, key=lambda item: int(item[1]))]
    test_id_set = set(test_ids)
    train_ids = sorted(
        [capture_id for _line_index, capture_id in selected_items if capture_id not in test_id_set],
        key=int,
    )
    if len(train_ids) != TRAIN_ID_COUNT:
        raise RuntimeError(f"Expected {TRAIN_ID_COUNT} train IDs, found {len(train_ids)}")

    line_summary = [
        {
            "line_index": index + 1,
            "captures": run,
            "selected": sorted(per_line_selected[index], key=int),
        }
        for index, run in enumerate(runs)
    ]
    return train_ids, test_ids, line_summary


def _copy_existing_json(stem: str, destination_dir: Path) -> bool:
    for source_dir in JSON_SOURCES:
        src_json = source_dir / f"{stem}.json"
        if not src_json.exists():
            continue
        payload = json.loads(src_json.read_text(encoding="utf-8"))
        payload["imagePath"] = f"{stem}.png"
        (destination_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return True
    return False


def _reset_output() -> tuple[Path, Path]:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    train_dir = OUTPUT_ROOT / "images" / "train"
    test_dir = OUTPUT_ROOT / "images" / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    return train_dir, test_dir


def build_dataset() -> dict[str, Any]:
    train_dir, test_dir = _reset_output()
    dates = _date_dirs()
    train_ids, test_ids, line_summary = _select_capture_ids()
    train_images = 0
    test_images = 0
    train_json = 0
    test_json = 0

    for date_dir in dates:
        date_tag = date_dir.name
        for capture_id in train_ids:
            image = sam_prepare_data.process_capture(date_dir, capture_id)
            if image is None:
                raise RuntimeError(f"Failed to build train image for {date_tag}_{capture_id}")
            stem = f"{date_tag}_{capture_id}_nir_r_g"
            sam_prepare_data.Image.fromarray(image).save(train_dir / f"{stem}.png")
            train_images += 1
            if _copy_existing_json(stem, train_dir):
                train_json += 1

        for capture_id in test_ids:
            image = sam_prepare_data.process_capture(date_dir, capture_id)
            if image is None:
                raise RuntimeError(f"Failed to build test image for {date_tag}_{capture_id}")
            stem = f"{date_tag}_{capture_id}_nir_r_g"
            sam_prepare_data.Image.fromarray(image).save(test_dir / f"{stem}.png")
            test_images += 1
            if _copy_existing_json(stem, test_dir):
                test_json += 1

    summary = {
        "seed": RANDOM_SEED,
        "source_date": SOURCE_DATE,
        "dates": [path.name for path in dates],
        "train_ids": train_ids,
        "test_ids": test_ids,
        "line_sampling": line_summary,
        "train_images": train_images,
        "test_images": test_images,
        "train_json": train_json,
        "test_json": test_json,
    }

    (OUTPUT_ROOT / "selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = build_dataset()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()