"""Fine-tune a YOLO26 canopy detector on the local canopy dataset."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canopy_segment.yolo26.prepare_yolo_dataset import (
    DEFAULT_EXPERIMENT,
    OUTPUT_ROOT,
    prepare_dataset,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = str(ROOT / "canopy_segment" / "yolo26" / "runs" / "detect" / "yolo26_canopy" / "weights" / "best.pt")
DEFAULT_PROJECT = ROOT / "canopy_segment" / "yolo26" / "runs" / "detect"
DEFAULT_SUMMARY = "training_summary.json"


def _ensure_logging() -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _import_yolo() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed. Run `pip install ultralytics` first."
        ) from exc
    return YOLO


def _ensure_dataset(experiment: str, rebuild_dataset: bool) -> Path:
    dataset_yaml = OUTPUT_ROOT / "dataset.yaml"
    summary_path = OUTPUT_ROOT / "summary.json"
    if dataset_yaml.exists() and summary_path.exists() and not rebuild_dataset:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
        if summary.get("experiment") == experiment:
            return dataset_yaml
    logger.info("Preparing YOLO dataset experiment: %s", experiment)
    prepare_dataset(experiment)
    return dataset_yaml


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _serialise_results(result: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    results_dict = getattr(result, "results_dict", None)
    if isinstance(results_dict, dict):
        for key, value in results_dict.items():
            if isinstance(value, (int, float, str, bool)):
                payload[str(key)] = value
            else:
                payload[str(key)] = str(value)

    speed = getattr(result, "speed", None)
    if isinstance(speed, dict):
        payload["speed"] = {
            str(key): float(value) for key, value in speed.items() if isinstance(value, (int, float))
        }
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune a YOLO26 detector for canopy boxes.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base YOLO checkpoint or model name.")
    parser.add_argument("--epochs", type=int, default=500, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=1280, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--workers", type=int, default=4, help="Number of dataloader workers.")
    parser.add_argument("--device", default="0", help="Training device, e.g. 0, cpu, 0,1.")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT, help="Ultralytics project output directory.")
    parser.add_argument("--name", default=None, help="Ultralytics run name. Defaults to the experiment name.")
    parser.add_argument("--patience", type=int, default=50, help="Early-stopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--lr0", type=float, default=5e-4, help="Initial learning rate (lowered for warm-start fine-tuning).")
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold for test evaluation (lowered for higher recall).")
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help="Dataset experiment to prepare before training.",
    )
    parser.add_argument(
        "--rebuild-dataset",
        action="store_true",
        help="Force rebuilding the YOLO dataset even if the requested experiment already exists.",
    )
    return parser


def main() -> None:
    _ensure_logging()
    args = build_parser().parse_args()
    _set_seed(args.seed)

    dataset_yaml = _ensure_dataset(args.experiment, args.rebuild_dataset)
    run_name = args.name or f"yolo26_{args.experiment}"
    project_dir = args.project.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    YOLO = _import_yolo()
    logger.info("Loading model: %s", args.model)
    model = YOLO(args.model)

    logger.info("Start training with dataset %s", dataset_yaml)
    train_result = model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        single_cls=True,
        seed=args.seed,
        patience=args.patience,
        optimizer="AdamW",
        lr0=args.lr0,
        pretrained=True,
        # extra augmentation: top-down imagery supports all flips/rotations
        flipud=0.5,
        degrees=5.0,
        copy_paste=0.3,
    )

    save_dir = Path(getattr(train_result, "save_dir", project_dir / run_name))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected best weights were not created: {best_weights}")
    model_for_eval = YOLO(str(best_weights))

    logger.info("Running test-set evaluation")
    eval_result = model_for_eval.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf=args.conf,
    )

    summary = {
        "model": args.model,
        "dataset_yaml": str(dataset_yaml),
        "dataset_experiment": args.experiment,
        "run_name": run_name,
        "save_dir": str(save_dir),
        "best_weights": str(best_weights),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "train_metrics": _serialise_results(train_result),
        "test_metrics": _serialise_results(eval_result),
    }
    (save_dir / DEFAULT_SUMMARY).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("Training outputs saved to %s", save_dir.resolve())
    logger.info("Best weights: %s", best_weights.resolve())


if __name__ == "__main__":
    main()