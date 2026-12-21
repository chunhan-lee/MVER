"""Build a full-flight image-space plot lattice for 2025-05-06.

This script supports two annotation sources for the same 2025-05-06
inline/turn-around image set:
1. Ground-truth LabelMe canopy polygons.
2. YOLO26 canopy detections.

For each source, it assigns canopy regions to projected plots, generates
per-image overlays, and builds a north-up, east-right plot matrix labeled by
plot_id.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon, box as shapely_box

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.plot_extraction import CameraParams, grid_yaw_deg, project_polygon_to_pixels
from pipeline.plot_extraction.extractor import scale_polygon_by_centroid

logger = logging.getLogger(__name__)

SOURCE_DATE = "2025-05-06"
SOURCE_DATE_TAG = SOURCE_DATE.replace("-", "")
GROUND_TRUTH_SOURCE = "ground_truth"
YOLO_SOURCE = "yolo26"
YOLO_SAM2_POINT_SOURCE = "yolo_sam2_point"
LEGACY_DATA_ROOT = ROOT / "canopy_segment" / "data_v1" / "205-05-06_lineandtrun"
ALIGNMENT_ROOT = ROOT / "canopy_segment" / "canopy_alignment"
DATA_ROOT = ALIGNMENT_ROOT / "data_v1" / "2025-05-06_inlineandturn"
GROUND_TRUTH_RESULT_ROOT = ALIGNMENT_ROOT / "results" / "2025-05-06_strategy4"
YOLO_RESULT_ROOT = ALIGNMENT_ROOT / "results" / "2025-05-06_strategy4_yolo26"
YOLO_SAM2_POINT_RESULT_ROOT = ALIGNMENT_ROOT / "results" / "2025-05-06_strategy4_yolo_sam2_point"
CONFIG_PATH = ROOT / "config.yaml"
METADATA_CSV = ROOT / "results" / "pipeline_runs" / SOURCE_DATE_TAG / "metadata_all.csv"
MATCHES_CSV = ROOT / "results" / "pipeline_runs" / SOURCE_DATE_TAG / "all_matches.csv"
DEFAULT_SHAPEFILE = ROOT / "data" / "shapefiles" / "dip_plots_c_2025_32632"
DEFAULT_YOLO_WEIGHTS = ROOT / "canopy_segment" / "yolo26" / "runs" / "detect" / "yolo26_new_full_aug" / "weights" / "best.pt"
DEFAULT_SAM2_POINT_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"
DEFAULT_SAM2_POINT_BASE = ROOT / "canopy_segment" / "sam" / "weights" / "sam2.1_hiera_tiny.pt"
DEFAULT_SAM2_POINT_CKPT = ROOT / "canopy_segment" / "sam" / "checkpoints" / "sam2_tiny_canopy_point_best.pt"
LABEL_GROUPS = ("in_line", "turn_around")
CELL_SIZE = 288
CELL_PADDING = 20
MARGIN = 160
HEADER_LINE1_Y = 44
HEADER_LINE2_Y = 86
HEADER_LINE3_Y = 126
COL_LABEL_Y = 148
ARROW_CENTER_Y = 118
OVERLAY_LABEL_FONT_SCALE = 0.70
OVERLAY_META_FONT_SCALE = 0.52
OVERLAY_TEXT_THICKNESS = 2
OVERLAY_TEXT_PADDING = 4
MIN_ASSIGN_SCORE = 0.05
MIN_REPRESENTATIVE_SCORE = 0.55
MIN_FULL_PLOT_VISIBLE_RATIO = 0.98
MIN_FULL_PLOT_EDGE_CLEARANCE_PX = 20.0
MAX_CENTROID_DIST_PX: float = 200.0   # detection > this many px from projection centroid → forbidden match
PREFERRED_REPRESENTATIVE_GROUP = "in_line"
YOLO_CONF_THRESH = 0.20
YOLO_IMGSZ = 1280
MAX_SPARSE_ASSIGNMENTS_FOR_DEAD_PLOT = 1
MIN_STRONG_NEIGHBOR_ASSIGNMENTS = 4
MIN_NEIGHBOR_SUPPORT_COUNT = 2
ROW_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


@dataclass(frozen=True)
class CanopyAnnotation:
    """Polygon annotation extracted from a LabelMe file."""

    index: int
    polygon: Polygon
    centroid_col: float
    centroid_row: float
    bbox: tuple[int, int, int, int]
    confidence: float | None = None
    refined_polygon: Polygon | None = None


@dataclass(frozen=True)
class PlotProjection:
    """Projected plot polygon in cropped image coordinates."""

    plot_id: str
    row: int
    col: int
    polygon: Polygon
    centroid_col: float
    centroid_row: float
    bbox: tuple[int, int, int, int]
    visible_ratio: float
    edge_clearance_px: float


@dataclass(frozen=True)
class AssignmentRecord:
    """Assigned canopy-to-plot relation for one image."""

    image_stem: str
    group_name: str
    capture_idx: str
    plot_id: str
    row: int
    col: int
    annotation_index: int
    score: float
    nadir_distance_m: float | None
    plot_bbox: tuple[int, int, int, int]
    plot_visible_ratio: float
    plot_edge_clearance_px: float
    annotation_confidence: float | None


def _ensure_logging() -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def _load_sam_prepare_data_module() -> ModuleType:
    module_path = ROOT / "canopy_segment" / "sam" / "sam_prepare_data.py"
    spec = importlib.util.spec_from_file_location("sam_prepare_data", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SAM_PREPARE = _load_sam_prepare_data_module()


def _load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _resolve_result_root(annotation_source: str) -> Path:
    if annotation_source == GROUND_TRUTH_SOURCE:
        return GROUND_TRUTH_RESULT_ROOT
    if annotation_source == YOLO_SOURCE:
        return YOLO_RESULT_ROOT
    if annotation_source == YOLO_SAM2_POINT_SOURCE:
        return YOLO_SAM2_POINT_RESULT_ROOT
    raise ValueError(f"Unsupported annotation source: {annotation_source}")


def _annotation_source_label(annotation_source: str) -> str:
    if annotation_source == GROUND_TRUTH_SOURCE:
        return "manual_labelme_canopy_polygons"
    if annotation_source == YOLO_SOURCE:
        return "yolo26_detected_boxes"
    if annotation_source == YOLO_SAM2_POINT_SOURCE:
        return "yolo26_boxes_with_sam2_point_refinement"
    raise ValueError(f"Unsupported annotation source: {annotation_source}")


def _matrix_title(annotation_source: str) -> str:
    if annotation_source == GROUND_TRUTH_SOURCE:
        return "North-up / East-right plot lattice from ground-truth canopy polygons"
    if annotation_source == YOLO_SOURCE:
        return "North-up / East-right plot lattice from YOLO26 canopy detections"
    if annotation_source == YOLO_SAM2_POINT_SOURCE:
        return "North-up / East-right plot lattice from YOLO26 box assignment + SAM2 point refinement"
    raise ValueError(f"Unsupported annotation source: {annotation_source}")


def _load_shapefile(cfg: dict[str, Any]) -> Any:
    import geopandas as gpd

    shapefile_path = cfg.get("paths", {}).get("shapefile", str(DEFAULT_SHAPEFILE))
    if not str(shapefile_path).endswith(".shp"):
        shapefile_path = f"{shapefile_path}.shp"
    gdf = gpd.read_file(shapefile_path)
    if gdf.crs is None or gdf.crs.to_epsg() != 32632:
        gdf = gdf.to_crs(epsg=32632)
    gdf.columns = [
        col.upper() if col.upper() in ("ROW", "COL", "PLOT_ID") else col
        for col in gdf.columns
    ]
    if "plot_id" not in gdf.columns:
        for column in gdf.columns:
            if column.lower() == "plot_id":
                gdf["plot_id"] = gdf[column].astype(str)
                break
        else:
            gdf["plot_id"] = [f"plot_{idx:04d}" for idx in range(len(gdf))]
    gdf["ROW"] = gdf["ROW"].astype(int)
    gdf["COL"] = gdf["COL"].astype(int)
    gdf["plot_id"] = gdf["plot_id"].astype(str)
    return gdf.sort_values(["ROW", "COL", "plot_id"]).reset_index(drop=True)


def _normalize_capture_idx(value: Any) -> str:
    return str(value).strip().lstrip("0").zfill(4)


def _latlon_to_utm32n(latitude: float, longitude: float) -> tuple[float, float]:
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
    return tuple(transformer.transform(longitude, latitude))


def _build_camera_params(row: pd.Series, cfg: dict[str, Any]) -> CameraParams:
    def _optional_float(value: Any) -> float | None:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return None if np.isnan(out) else out

    principal_cx = _optional_float(row.get("dewarp_cx"))
    principal_cy = _optional_float(row.get("dewarp_cy"))
    ocx = _optional_float(row.get("nir_CalibratedOpticalCenterX"))
    ocy = _optional_float(row.get("nir_CalibratedOpticalCenterY"))
    if principal_cx is not None and ocx is not None:
        principal_cx += ocx
    if principal_cy is not None and ocy is not None:
        principal_cy += ocy
    h_values = [_optional_float(row.get(f"nir_hmat_{idx}")) for idx in range(9)]
    h_matrix = None
    if all(value is not None for value in h_values):
        h_matrix = np.asarray(h_values, dtype=np.float64).reshape(3, 3)

    cam_e = _optional_float(row.get("center_easting"))
    cam_n = _optional_float(row.get("center_northing"))
    if cam_e is None or cam_n is None:
        latitude = _optional_float(row.get("GpsLatitude"))
        longitude = _optional_float(row.get("GpsLongitude"))
        if latitude is None or longitude is None:
            raise ValueError("Metadata row is missing both UTM and latitude/longitude coordinates")
        cam_e, cam_n = _latlon_to_utm32n(latitude, longitude)

    return CameraParams(
        cam_e=cam_e,
        cam_n=cam_n,
        altitude_agl=_optional_float(row.get("RelativeAltitude")) or float(cfg["flight"]["altitude_m"]),
        gimbal_pitch=_optional_float(row.get("GimbalPitchDegree")) or -90.0,
        gimbal_yaw=grid_yaw_deg(
            _optional_float(row.get("GimbalYawDegree")) or 0.0,
            _optional_float(row.get("GpsLatitude")) or np.nan,
            _optional_float(row.get("GpsLongitude")) or np.nan,
        ),
        gimbal_roll=_optional_float(row.get("GimbalRollDegree")) or 0.0,
        image_width=int(cfg["sensor"]["image_width_px"]),
        image_height=int(cfg["sensor"]["image_height_px"]),
        focal_length_px=_optional_float(row.get("nir_CalibratedFocalLength")) or float(cfg["sensor"]["focal_length_px"]),
        principal_cx=principal_cx,
        principal_cy=principal_cy,
        focal_length_x=_optional_float(row.get("dewarp_fx")),
        focal_length_y=_optional_float(row.get("dewarp_fy")),
        h_matrix=h_matrix,
    )


def _crop_offsets(cfg: dict[str, Any]) -> tuple[int, int]:
    sensor_height = int(cfg["sensor"]["image_height_px"])
    sensor_width = int(cfg["sensor"]["image_width_px"])
    crop_y = int(sensor_height * SAM_PREPARE.EDGE_CROP_RATIO)
    crop_x = int(sensor_width * SAM_PREPARE.EDGE_CROP_RATIO)
    return crop_x, crop_y


def _materialize_dataset() -> Path:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    source_summary = LEGACY_DATA_ROOT / "classification_summary.json"
    if source_summary.exists():
        payload = json.loads(source_summary.read_text(encoding="utf-8"))
        payload["output_root"] = str(DATA_ROOT)
        (DATA_ROOT / "classification_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    source_csv = LEGACY_DATA_ROOT / "classification_summary.csv"
    if source_csv.exists():
        (DATA_ROOT / "classification_summary.csv").write_text(source_csv.read_text(encoding="utf-8"), encoding="utf-8")

    raw_date_dir = ROOT / "data" / "raw_images" / SOURCE_DATE
    for group_name in LABEL_GROUPS:
        src_group = LEGACY_DATA_ROOT / group_name
        dst_group = DATA_ROOT / group_name
        dst_group.mkdir(parents=True, exist_ok=True)
        for json_path in sorted(src_group.glob("*.json")):
            stem = json_path.stem
            capture_idx = stem.split("_")[1]
            image_path = dst_group / f"{stem}.png"
            if not image_path.exists():
                composite = SAM_PREPARE.process_capture(raw_date_dir, capture_idx)
                if composite is None:
                    raise RuntimeError(f"Failed to materialize {stem}.png")
                Image.fromarray(composite).save(image_path)

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            payload["imagePath"] = image_path.name
            payload["imageData"] = None
            (dst_group / json_path.name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return DATA_ROOT


def _largest_polygon(geometry: Any) -> Polygon | None:
    if geometry.is_empty:
        return None
    if geometry.geom_type == "Polygon":
        return geometry
    if hasattr(geometry, "geoms"):
        polygons = [geom for geom in geometry.geoms if geom.geom_type == "Polygon"]
        if polygons:
            return max(polygons, key=lambda item: item.area)
    return None


def _load_ground_truth_annotations(image_dir: Path) -> tuple[np.ndarray, list[CanopyAnnotation]]:
    json_path = image_dir.with_suffix(".json")
    image = np.array(Image.open(image_dir).convert("RGB"))
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    annotations: list[CanopyAnnotation] = []
    for index, shape in enumerate(payload.get("shapes", [])):
        if shape.get("label") != "canopy":
            continue
        points = np.asarray(shape.get("points", []), dtype=np.float64)
        if len(points) < 3:
            continue
        polygon = _largest_polygon(Polygon(points).buffer(0))
        if polygon is None or polygon.area <= 0:
            continue
        min_x, min_y, max_x, max_y = polygon.bounds
        annotations.append(
            CanopyAnnotation(
                index=index,
                polygon=polygon,
                centroid_col=float(polygon.centroid.x),
                centroid_row=float(polygon.centroid.y),
                bbox=(int(min_x), int(min_y), int(max_x), int(max_y)),
            )
        )
    return image, annotations


def _load_yolo_model(weights_path: Path) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is required to generate YOLO26 lattice outputs") from exc
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO26 weights not found: {weights_path}")
    return YOLO(str(weights_path))


def _load_sam2_point_predictor(
    sam2_cfg: str = DEFAULT_SAM2_POINT_CFG,
    base_checkpoint: Path = DEFAULT_SAM2_POINT_BASE,
    point_checkpoint: Path | None = DEFAULT_SAM2_POINT_CKPT,
    device: str = "cpu",
) -> Any:
    """SAM2 image predictor; ``point_checkpoint=None`` keeps the vanilla mask decoder."""
    try:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise RuntimeError("sam2 and torch are required to generate YOLO+SAM2 point outputs") from exc

    if not base_checkpoint.exists():
        raise FileNotFoundError(f"SAM2 base checkpoint not found: {base_checkpoint}")
    if point_checkpoint is not None and not point_checkpoint.exists():
        raise FileNotFoundError(f"SAM2 point checkpoint not found: {point_checkpoint}")

    sam2_device = _normalize_sam2_device(device)
    model = build_sam2(sam2_cfg, str(base_checkpoint), device=sam2_device)
    predictor = SAM2ImagePredictor(model)
    if point_checkpoint is not None:
        state = torch.load(str(point_checkpoint), map_location=sam2_device, weights_only=True)
        predictor.model.sam_mask_decoder.load_state_dict(state)
    predictor.model.eval()
    return predictor


def _default_yolo_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "0" if torch.cuda.is_available() else "cpu"


def _normalize_sam2_device(device: str) -> str:
    normalized = device.strip()
    if normalized.lower() == "cpu":
        return "cpu"
    if normalized.startswith("cuda"):
        return normalized
    if "," in normalized:
        normalized = normalized.split(",", 1)[0].strip()
    if normalized.isdigit():
        return f"cuda:{normalized}"
    return normalized


def _load_yolo_annotations(
    image_path: Path,
    model: Any,
    yolo_conf: float,
    yolo_imgsz: int,
    yolo_device: str,
) -> tuple[np.ndarray, list[CanopyAnnotation]]:
    image = np.array(Image.open(image_path).convert("RGB"))
    results = model.predict(
        source=str(image_path),
        imgsz=yolo_imgsz,
        conf=yolo_conf,
        device=yolo_device,
        verbose=False,
    )
    annotations: list[CanopyAnnotation] = []
    index = 0
    for result in results:
        xyxy_values = result.boxes.xyxy.cpu().numpy()
        score_values = result.boxes.conf.cpu().numpy()
        for xyxy, score in zip(xyxy_values, score_values):
            x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
            x1 = max(0, min(x1, image.shape[1] - 1))
            y1 = max(0, min(y1, image.shape[0] - 1))
            x2 = max(x1 + 1, min(x2, image.shape[1]))
            y2 = max(y1 + 1, min(y2, image.shape[0]))
            polygon = shapely_box(x1, y1, x2, y2)
            annotations.append(
                CanopyAnnotation(
                    index=index,
                    polygon=polygon,
                    centroid_col=float(polygon.centroid.x),
                    centroid_row=float(polygon.centroid.y),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score),
                )
            )
            index += 1
    return image, annotations


def _mask_to_polygon(mask: np.ndarray, min_area_px: float = 40.0) -> Polygon | None:
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area_px:
        return None
    polygon = _largest_polygon(Polygon(contour[:, 0, :].astype(np.float64)).buffer(0))
    if polygon is None or polygon.area <= 0:
        return None
    return polygon


def _pseudo_ndvi(image_rgb: np.ndarray) -> np.ndarray:
    nir = image_rgb[:, :, 0].astype(np.float32)
    red = image_rgb[:, :, 1].astype(np.float32)
    return np.asarray((nir - red) / np.maximum(nir + red, 1.0), dtype=np.float32)


def _box_prompt_points(image_rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray] | None:
    x1, y1, x2, y2 = bbox
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    ndvi = _pseudo_ndvi(image_rgb)
    region = ndvi[y1:y2, x1:x2]
    if region.size == 0:
        return None

    center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
    flat_idx = int(np.argmax(region))
    fg_y, fg_x = np.unravel_index(flat_idx, region.shape)
    fg_peak = np.array([x1 + fg_x, y1 + fg_y], dtype=np.float32)

    margin = max(6, int(round(max(x2 - x1, y2 - y1) * 0.15)))
    bg_x = max(0, x1 - margin)
    bg_y = max(0, y1 - margin)
    if bg_x == x1 and bg_y == y1:
        bg_x = min(image_rgb.shape[1] - 1, x2 + margin)
        bg_y = min(image_rgb.shape[0] - 1, y2 + margin)
    bg = np.array([bg_x, bg_y], dtype=np.float32)

    coords = np.stack([center, fg_peak, bg], axis=0)
    labels = np.array([1, 1, 0], dtype=np.int64)
    return coords, labels


def _run_sam2_point_batch(
    predictor: Any,
    prompt_list: list[tuple[np.ndarray, np.ndarray]],
    device: str,
) -> list[np.ndarray]:
    import torch

    sam2_device = _normalize_sam2_device(device)
    masks: list[np.ndarray] = []
    for start in range(0, len(prompt_list), 8):
        batch = prompt_list[start:start + 8]
        coords_t = torch.as_tensor(np.stack([coords for coords, _ in batch]), dtype=torch.float32, device=sam2_device)
        labels_t = torch.as_tensor(np.stack([labels for _, labels in batch]), dtype=torch.int, device=sam2_device)
        unnorm = predictor._transforms.transform_coords(
            coords_t,
            normalize=True,
            orig_hw=predictor._orig_hw[0],
        )
        sparse, dense = predictor.model.sam_prompt_encoder(
            points=(unnorm, labels_t), boxes=None, masks=None
        )
        batch_size = len(batch)
        high_res = [
            feat[0].unsqueeze(0).expand(batch_size, -1, -1, -1)
            for feat in predictor._features["high_res_feats"]
        ]
        low_res, _, _, _ = predictor.model.sam_mask_decoder(
            image_embeddings=predictor._features["image_embed"][0].unsqueeze(0),
            image_pe=predictor.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=True,
            high_res_features=high_res,
        )
        preds = predictor._transforms.postprocess_masks(low_res, predictor._orig_hw[0])
        for pred in (preds > 0).squeeze(1).cpu().numpy():
            masks.append(pred.astype(bool))
    return masks


def _load_yolo_sam2_point_annotations(
    image_path: Path,
    yolo_model: Any,
    sam2_point_predictor: Any,
    yolo_conf: float,
    yolo_imgsz: int,
    yolo_device: str,
) -> tuple[np.ndarray, list[CanopyAnnotation]]:
    image, yolo_annotations = _load_yolo_annotations(
        image_path=image_path,
        model=yolo_model,
        yolo_conf=yolo_conf,
        yolo_imgsz=yolo_imgsz,
        yolo_device=yolo_device,
    )
    if not yolo_annotations:
        return image, []

    valid_prompts: list[tuple[np.ndarray, np.ndarray]] = []
    valid_annotations: list[CanopyAnnotation] = []
    for annotation in yolo_annotations:
        prompt = _box_prompt_points(image, annotation.bbox)  # CPU-only; safe before set_image
        if prompt is None:
            continue
        valid_prompts.append(prompt)
        valid_annotations.append(annotation)

    if not valid_prompts:
        return image, yolo_annotations

    # SAM2 encode + decode are inference-only. Without inference_mode the Hiera
    # image encoder builds a full autograd graph — CPU-side bookkeeping that
    # dominates wall time (slow, low GPU utilisation, and starved when another
    # foreground window competes). inference_mode keeps numerics identical.
    import torch
    with torch.inference_mode():
        sam2_point_predictor.set_image(image)
        sam2_masks = _run_sam2_point_batch(sam2_point_predictor, valid_prompts, yolo_device)
    refined_by_index: dict[int, Polygon] = {}
    for annotation, mask in zip(valid_annotations, sam2_masks):
        polygon = _mask_to_polygon(mask)
        if polygon is None:
            continue
        polygon = _largest_polygon(polygon.intersection(annotation.polygon).buffer(0))
        if polygon is None or polygon.area <= 0:
            continue
        refined_by_index[annotation.index] = polygon

    annotations: list[CanopyAnnotation] = []
    for annotation in yolo_annotations:
        refined_polygon = refined_by_index.get(annotation.index)
        annotations.append(
            CanopyAnnotation(
                index=annotation.index,
                polygon=annotation.polygon,
                centroid_col=annotation.centroid_col,
                centroid_row=annotation.centroid_row,
                bbox=annotation.bbox,
                confidence=annotation.confidence,
                refined_polygon=refined_polygon,
            )
        )
    return image, annotations


def _load_annotations(
    image_path: Path,
    annotation_source: str,
    yolo_model: Any | None = None,
    sam2_point_predictor: Any | None = None,
    yolo_conf: float = YOLO_CONF_THRESH,
    yolo_imgsz: int = YOLO_IMGSZ,
    yolo_device: str = "cpu",
) -> tuple[np.ndarray, list[CanopyAnnotation]]:
    if annotation_source == GROUND_TRUTH_SOURCE:
        return _load_ground_truth_annotations(image_path)
    if annotation_source == YOLO_SOURCE:
        if yolo_model is None:
            raise ValueError("YOLO model is required for yolo26 annotation source")
        return _load_yolo_annotations(image_path, yolo_model, yolo_conf, yolo_imgsz, yolo_device)
    if annotation_source == YOLO_SAM2_POINT_SOURCE:
        if yolo_model is None or sam2_point_predictor is None:
            raise ValueError("YOLO model and SAM2 point predictor are required for yolo_sam2_point source")
        return _load_yolo_sam2_point_annotations(
            image_path=image_path,
            yolo_model=yolo_model,
            sam2_point_predictor=sam2_point_predictor,
            yolo_conf=yolo_conf,
            yolo_imgsz=yolo_imgsz,
            yolo_device=yolo_device,
        )
    raise ValueError(f"Unsupported annotation source: {annotation_source}")


def _clip_bbox(bounds: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    min_x, min_y, max_x, max_y = bounds
    return (
        max(int(np.floor(min_x)), 0),
        max(int(np.floor(min_y)), 0),
        min(int(np.ceil(max_x)), width),
        min(int(np.ceil(max_y)), height),
    )


def _polygon_visible_ratio(polygon: Polygon, width: int, height: int) -> float:
    frame = shapely_box(0, 0, width, height)
    return float(polygon.intersection(frame).area / max(polygon.area, 1e-6))


def _polygon_edge_clearance(polygon: Polygon, width: int, height: int) -> float:
    min_x, min_y, max_x, max_y = polygon.bounds
    return float(min(min_x, min_y, width - max_x, height - max_y))


def _project_plots(plots_gdf: Any, metadata_row: pd.Series, cfg: dict[str, Any], width: int, height: int) -> list[PlotProjection]:
    crop_x, crop_y = _crop_offsets(cfg)
    camera_params = _build_camera_params(metadata_row, cfg)
    projections: list[PlotProjection] = []
    for _, plot_row in plots_gdf.iterrows():
        scaled = scale_polygon_by_centroid(plot_row.geometry, 0.90)
        if scaled.is_empty:
            continue
        full_px = project_polygon_to_pixels(scaled, camera_params)
        valid = full_px[~np.isnan(full_px).any(axis=1)]
        if len(valid) < 3:
            continue
        cropped = valid.copy()
        cropped[:, 0] -= crop_x
        cropped[:, 1] -= crop_y
        polygon = _largest_polygon(Polygon(cropped).buffer(0))
        if polygon is None:
            continue
        min_x, min_y, max_x, max_y = polygon.bounds
        if max_x < 0 or max_y < 0 or min_x > width or min_y > height:
            continue
        bbox = _clip_bbox((min_x, min_y, max_x, max_y), width, height)
        projections.append(
            PlotProjection(
                plot_id=str(plot_row["plot_id"]),
                row=int(plot_row["ROW"]),
                col=int(plot_row["COL"]),
                polygon=polygon,
                centroid_col=float(polygon.centroid.x),
                centroid_row=float(polygon.centroid.y),
                bbox=bbox,
                visible_ratio=_polygon_visible_ratio(polygon, width, height),
                edge_clearance_px=_polygon_edge_clearance(polygon, width, height),
            )
        )
    return projections


def _assign_annotations(
    annotations: list[CanopyAnnotation],
    projections: list[PlotProjection],
    max_centroid_dist_px: float = MAX_CENTROID_DIST_PX,
) -> list[tuple[CanopyAnnotation, PlotProjection, float]]:
    if not annotations or not projections:
        return []
    scores = np.full((len(annotations), len(projections)), -1.0, dtype=np.float64)
    for ann_idx, annotation in enumerate(annotations):
        canopy_area = max(annotation.polygon.area, 1e-6)
        for proj_idx, projection in enumerate(projections):
            dist = np.hypot(
                annotation.centroid_col - projection.centroid_col,
                annotation.centroid_row - projection.centroid_row,
            )
            if dist > max_centroid_dist_px:
                continue  # cost stays 1e6 → Hungarian cannot select this pair
            inter_area = annotation.polygon.intersection(projection.polygon).area
            if inter_area <= 0.0:
                continue
            plot_area = max(projection.polygon.area, 1e-6)
            canopy_cover = inter_area / canopy_area
            plot_cover = inter_area / plot_area
            scores[ann_idx, proj_idx] = 0.85 * canopy_cover + 0.15 * plot_cover

    cost = np.where(scores >= MIN_ASSIGN_SCORE, 1.0 - scores, 1e6)
    row_ind, col_ind = linear_sum_assignment(cost)
    assignments: list[tuple[CanopyAnnotation, PlotProjection, float]] = []
    for ann_idx, proj_idx in zip(row_ind, col_ind):
        score = float(scores[ann_idx, proj_idx])
        if score < MIN_ASSIGN_SCORE:
            continue
        assignments.append((annotations[ann_idx], projections[proj_idx], score))
    return assignments


def _fill_missing_projections_with_sam2(
    image_rgb: np.ndarray,
    sam2_predictor: Any,
    device: str,
    projections: list[PlotProjection],
    existing_assignments: list[tuple[CanopyAnnotation, PlotProjection, float]],
) -> list[tuple[CanopyAnnotation, PlotProjection, float]]:
    """SAM2 gap fill: use projection bbox as prompt for plots that YOLO missed."""
    assigned_plot_ids = {proj.plot_id for _, proj, _ in existing_assignments}
    unassigned = [p for p in projections if p.plot_id not in assigned_plot_ids]
    if not unassigned:
        return []

    prompt_list: list[tuple[np.ndarray, np.ndarray]] = []
    valid_projections: list[PlotProjection] = []
    for proj in unassigned:
        pts = _box_prompt_points(image_rgb, proj.bbox)
        if pts is None:
            continue
        prompt_list.append(pts)
        valid_projections.append(proj)

    if not prompt_list:
        return []

    masks = _run_sam2_point_batch(sam2_predictor, prompt_list, device)

    next_idx = max((ann.index for ann, _, _ in existing_assignments), default=-1) + 1
    gap_assignments: list[tuple[CanopyAnnotation, PlotProjection, float]] = []

    for i, (proj, mask) in enumerate(zip(valid_projections, masks)):
        polygon = _mask_to_polygon(mask)
        if polygon is None:
            continue
        cx, cy = polygon.centroid.x, polygon.centroid.y
        minx, miny, maxx, maxy = polygon.bounds
        ann = CanopyAnnotation(
            index=next_idx + i,
            polygon=polygon,
            centroid_col=cx,
            centroid_row=cy,
            bbox=(int(minx), int(miny), int(maxx), int(maxy)),
            confidence=None,
            refined_polygon=polygon,
        )
        inter_area = polygon.intersection(proj.polygon).area
        canopy_area = max(polygon.area, 1e-6)
        plot_area = max(proj.polygon.area, 1e-6)
        score = 0.85 * (inter_area / canopy_area) + 0.15 * (inter_area / plot_area)
        if score >= MIN_ASSIGN_SCORE:
            gap_assignments.append((ann, proj, score))

    return gap_assignments


def _hex_bgr(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    red = int(value[0:2], 16)
    green = int(value[2:4], 16)
    blue = int(value[4:6], 16)
    return (blue, green, red)


def _put_text_with_bg(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    font_scale: float,
    color: tuple[int, int, int],
    bg_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
    padding: int = 2,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    x = max(0, x)
    y = max(text_h + baseline + padding, y)
    cv2.rectangle(
        canvas,
        (x - padding, y - text_h - padding),
        (x + text_w + padding, y + baseline + padding),
        bg_color,
        -1,
    )
    cv2.putText(canvas, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_overlay(
    image: np.ndarray,
    annotations: list[CanopyAnnotation],
    assignments: list[tuple[CanopyAnnotation, PlotProjection, float]],
    out_path: Path,
    gap_assignments: list[tuple[CanopyAnnotation, PlotProjection, float]] | None = None,
) -> None:
    canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    assigned_by_index = {annotation.index: (projection, score) for annotation, projection, score in assignments}
    for annotation in annotations:
        points = np.round(np.asarray(annotation.polygon.exterior.coords[:-1], dtype=np.float32)).astype(np.int32)
        refined_points = None
        if annotation.refined_polygon is not None:
            refined_points = np.round(
                np.asarray(annotation.refined_polygon.exterior.coords[:-1], dtype=np.float32)
            ).astype(np.int32)
        if annotation.index in assigned_by_index:
            projection, score = assigned_by_index[annotation.index]
            color = _hex_bgr(ROW_COLORS[(projection.row - 1) % len(ROW_COLORS)])
            label = projection.plot_id
            projected_points = np.round(np.asarray(projection.polygon.exterior.coords[:-1], dtype=np.float32)).astype(np.int32)
            cv2.polylines(canvas, [projected_points], True, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [points], True, color, 3, cv2.LINE_AA)
            if refined_points is not None:
                cv2.polylines(canvas, [refined_points], True, (255, 255, 255), 2, cv2.LINE_AA)
            label_x = int(annotation.centroid_col) - 48
            label_y = int(annotation.centroid_row) - 10
            _put_text_with_bg(
                canvas,
                label,
                (label_x, label_y),
                OVERLAY_LABEL_FONT_SCALE,
                color,
                thickness=OVERLAY_TEXT_THICKNESS,
                padding=OVERLAY_TEXT_PADDING,
            )
            _put_text_with_bg(
                canvas,
                (
                    f"R{projection.row} C{projection.col}  s={score:.2f}"
                    if annotation.confidence is None
                    else (
                        f"R{projection.row} C{projection.col}  s={score:.2f}  y={annotation.confidence:.2f}"
                        if annotation.refined_polygon is None
                        else f"R{projection.row} C{projection.col}  s={score:.2f}  y={annotation.confidence:.2f}  sam2"
                    )
                ),
                (label_x - 8, label_y + 32),
                OVERLAY_META_FONT_SCALE,
                (255, 255, 255),
                thickness=1,
                padding=OVERLAY_TEXT_PADDING,
            )
        else:
            cv2.polylines(canvas, [points], True, (110, 110, 110), 1, cv2.LINE_AA)
            if refined_points is not None:
                cv2.polylines(canvas, [refined_points], True, (180, 180, 180), 1, cv2.LINE_AA)
            _put_text_with_bg(
                canvas,
                "?",
                (int(annotation.centroid_col) - 10, int(annotation.centroid_row) + 8),
                OVERLAY_LABEL_FONT_SCALE,
                (220, 220, 220),
                thickness=OVERLAY_TEXT_THICKNESS,
                padding=OVERLAY_TEXT_PADDING,
            )
    # Gap-fill assignments (orange) — SAM2-projection-guided, no YOLO detection
    if gap_assignments:
        _ORANGE_BGR = (0, 165, 255)
        for ann, proj, score in gap_assignments:
            if ann.polygon is None:
                continue
            pts = np.round(np.asarray(ann.polygon.exterior.coords[:-1], dtype=np.float32)).astype(np.int32)
            proj_pts = np.round(np.asarray(proj.polygon.exterior.coords[:-1], dtype=np.float32)).astype(np.int32)
            cv2.polylines(canvas, [proj_pts], True, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [pts], True, _ORANGE_BGR, 3, cv2.LINE_AA)
            lx = int(ann.centroid_col) - 48
            ly = int(ann.centroid_row) - 10
            _put_text_with_bg(canvas, proj.plot_id, (lx, ly), OVERLAY_LABEL_FONT_SCALE, _ORANGE_BGR, thickness=OVERLAY_TEXT_THICKNESS, padding=OVERLAY_TEXT_PADDING)
            _put_text_with_bg(canvas, f"R{proj.row} C{proj.col}  s={score:.2f}  [gap]", (lx - 8, ly + 32), OVERLAY_META_FONT_SCALE, (255, 255, 255), thickness=1, padding=OVERLAY_TEXT_PADDING)
    cv2.imwrite(str(out_path), canvas)


def _thumbnail_from_bbox(image: np.ndarray, bbox: tuple[int, int, int, int], size: int) -> np.ndarray:
    min_x, min_y, max_x, max_y = bbox
    pad = 10
    min_x = max(min_x - pad, 0)
    min_y = max(min_y - pad, 0)
    max_x = min(max_x + pad, image.shape[1])
    max_y = min(max_y + pad, image.shape[0])
    crop = image[min_y:max_y, min_x:max_x]
    if crop.size == 0:
        return np.full((size, size, 3), 35, dtype=np.uint8)
    scale = min(size / crop.shape[1], size / crop.shape[0])
    target_w = max(1, int(round(crop.shape[1] * scale)))
    target_h = max(1, int(round(crop.shape[0] * scale)))
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 12, dtype=np.uint8)
    offset_x = (size - target_w) // 2
    offset_y = (size - target_h) // 2
    canvas[offset_y:offset_y + target_h, offset_x:offset_x + target_w] = resized
    return canvas


def _matrix_axis_order(plots_gdf: Any) -> tuple[list[int], list[int]]:
    centroids = plots_gdf.assign(
        centroid_e=plots_gdf.geometry.centroid.x,
        centroid_n=plots_gdf.geometry.centroid.y,
    )
    rows = (
        centroids.groupby("ROW")["centroid_n"]
        .mean()
        .sort_values(ascending=False)
        .index.astype(int)
        .tolist()
    )
    cols = (
        centroids.groupby("COL")["centroid_e"]
        .mean()
        .sort_values(ascending=True)
        .index.astype(int)
        .tolist()
    )
    return rows, cols


def _build_plot_grid(plots_gdf: Any) -> tuple[dict[str, tuple[int, int]], dict[tuple[int, int], str]]:
    plot_to_pos: dict[str, tuple[int, int]] = {}
    pos_to_plot: dict[tuple[int, int], str] = {}
    for _, plot_row in plots_gdf.iterrows():
        plot_id = str(plot_row["plot_id"])
        pos = (int(plot_row["ROW"]), int(plot_row["COL"]))
        plot_to_pos[plot_id] = pos
        pos_to_plot[pos] = plot_id
    return plot_to_pos, pos_to_plot


def _neighbor_plot_ids(plot_id: str, plot_to_pos: dict[str, tuple[int, int]], pos_to_plot: dict[tuple[int, int], str]) -> list[str]:
    row, col = plot_to_pos[plot_id]
    neighbors: list[str] = []
    for pos in ((row, col - 1), (row, col + 1), (row - 1, col), (row + 1, col)):
        neighbor = pos_to_plot.get(pos)
        if neighbor is not None:
            neighbors.append(neighbor)
    return neighbors


def _identify_neighbor_fill_plot_ids(records: list[AssignmentRecord], plots_gdf: Any) -> set[str]:
    grouped: dict[str, list[AssignmentRecord]] = {}
    for record in records:
        grouped.setdefault(record.plot_id, []).append(record)

    plot_to_pos, pos_to_plot = _build_plot_grid(plots_gdf)
    estimated: set[str] = set()
    for plot_id in plots_gdf["plot_id"].astype(str):
        plot_records = grouped.get(plot_id, [])
        max_score = max((record.score for record in plot_records), default=0.0)
        strong_neighbor_count = 0
        for neighbor_plot_id in _neighbor_plot_ids(plot_id, plot_to_pos, pos_to_plot):
            neighbor_records = grouped.get(neighbor_plot_id, [])
            if not neighbor_records:
                continue
            if len(neighbor_records) >= MIN_STRONG_NEIGHBOR_ASSIGNMENTS and max(record.score for record in neighbor_records) >= MIN_REPRESENTATIVE_SCORE:
                strong_neighbor_count += 1

        is_sparse_weak = (
            len(plot_records) <= MAX_SPARSE_ASSIGNMENTS_FOR_DEAD_PLOT
            and max_score < MIN_REPRESENTATIVE_SCORE
        )
        if strong_neighbor_count >= MIN_NEIGHBOR_SUPPORT_COUNT and (not plot_records or is_sparse_weak):
            estimated.add(plot_id)
    return estimated


def _estimate_plot_from_neighbors(
    plot_id: str,
    records: list[AssignmentRecord],
    plots_gdf: Any,
    projection_cache: dict[tuple[str, str], PlotProjection],
    image_cache: dict[str, np.ndarray],
    image_group_lookup: dict[str, str],
    nadir_lookup: dict[tuple[str, str], float],
) -> dict[str, Any] | None:
    plot_to_pos, pos_to_plot = _build_plot_grid(plots_gdf)
    neighbor_ids = _neighbor_plot_ids(plot_id, plot_to_pos, pos_to_plot)
    strong_neighbor_records = [
        record for record in records
        if record.plot_id in neighbor_ids and record.score >= MIN_REPRESENTATIVE_SCORE
    ]
    if not strong_neighbor_records:
        return None

    candidate_by_image: dict[str, dict[str, Any]] = {}
    for record in strong_neighbor_records:
        projection = projection_cache.get((record.image_stem, plot_id))
        if projection is None:
            continue
        candidate = candidate_by_image.setdefault(
            record.image_stem,
            {
                "capture_idx": record.capture_idx,
                "group_name": image_group_lookup[record.image_stem],
                "projection": projection,
                "support_plot_ids": set(),
            },
        )
        candidate["support_plot_ids"].add(record.plot_id)

    if not candidate_by_image:
        return None

    scored_candidates = sorted(
        candidate_by_image.items(),
        key=lambda item: (
            -len(item[1]["support_plot_ids"]),
            0 if _is_full_plot_candidate(
                AssignmentRecord(
                    image_stem=item[0],
                    group_name=item[1]["group_name"],
                    capture_idx=item[1]["capture_idx"],
                    plot_id=plot_id,
                    row=plot_to_pos[plot_id][0],
                    col=plot_to_pos[plot_id][1],
                    annotation_index=-1,
                    score=0.0,
                    nadir_distance_m=nadir_lookup.get((plot_id, item[1]["capture_idx"]), None),
                    plot_bbox=item[1]["projection"].bbox,
                    plot_visible_ratio=item[1]["projection"].visible_ratio,
                    plot_edge_clearance_px=item[1]["projection"].edge_clearance_px,
                    annotation_confidence=None,
                )
            ) else 1,
            0 if item[1]["group_name"] == PREFERRED_REPRESENTATIVE_GROUP else 1,
            nadir_lookup.get((plot_id, item[1]["capture_idx"]), float("inf")),
            -item[1]["projection"].visible_ratio,
            -item[1]["projection"].edge_clearance_px,
        ),
    )

    image_stem, candidate = scored_candidates[0]
    projection = candidate["projection"]
    if projection is None:
        return None
    return {
        "rank": (nadir_lookup.get((plot_id, candidate["capture_idx"]), float("inf")), 0.0),
        "image": image_cache[image_stem],
        "bbox": projection.bbox,
        "capture_idx": candidate["capture_idx"],
        "group_name": candidate["group_name"],
        "row": plot_to_pos[plot_id][0],
        "col": plot_to_pos[plot_id][1],
        "score": None,
        "nadir_distance_m": nadir_lookup.get((plot_id, candidate["capture_idx"]), None),
        "plot_visible_ratio": projection.visible_ratio,
        "plot_edge_clearance_px": projection.edge_clearance_px,
        "canopy_image_count": 0,
        "is_full_plot_candidate": projection.visible_ratio >= MIN_FULL_PLOT_VISIBLE_RATIO and projection.edge_clearance_px >= MIN_FULL_PLOT_EDGE_CLEARANCE_PX,
        "passed_score_floor": False,
        "selection_mode": "neighbor_fill",
        "neighbor_support_count": len(candidate["support_plot_ids"]),
        "neighbor_support_plot_ids": sorted(candidate["support_plot_ids"]),
    }


def _build_matrix_canvas(
    plots_gdf: Any,
    best_records: dict[str, dict[str, Any]],
    annotation_source: str,
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    rows, cols = _matrix_axis_order(plots_gdf)
    height = MARGIN * 2 + len(rows) * CELL_SIZE
    width = MARGIN * 2 + len(cols) * CELL_SIZE
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    centers: dict[str, tuple[float, float]] = {}
    row_to_index = {value: index for index, value in enumerate(rows)}
    col_to_index = {value: index for index, value in enumerate(cols)}

    cv2.putText(
        canvas,
        _matrix_title(annotation_source),
        (MARGIN, HEADER_LINE1_Y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.00,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Representative: score floor, then full plot, then in_line, then closest nadir",
        (MARGIN, HEADER_LINE2_Y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.74,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Cell header: plot_id + n assigned canopy images across the full flight for this source",
        (MARGIN, HEADER_LINE3_Y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (205, 205, 205),
        1,
        cv2.LINE_AA,
    )

    for _, plot_row in plots_gdf.iterrows():
        row_idx = row_to_index[int(plot_row["ROW"])]
        col_idx = col_to_index[int(plot_row["COL"])]
        x0 = MARGIN + col_idx * CELL_SIZE
        y0 = MARGIN + row_idx * CELL_SIZE
        x1 = x0 + CELL_SIZE
        y1 = y0 + CELL_SIZE
        plot_id = str(plot_row["plot_id"])
        centers[plot_id] = (x0 + CELL_SIZE / 2.0, y0 + CELL_SIZE / 2.0)
        record = best_records.get(plot_id)
        if record is not None:
            thumb = _thumbnail_from_bbox(record["image"], record["bbox"], CELL_SIZE - 2 * CELL_PADDING)
            canvas[y0 + CELL_PADDING:y1 - CELL_PADDING, x0 + CELL_PADDING:x1 - CELL_PADDING] = cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)
            capture_group_text = (
                f"{record['capture_idx']} est"
                if record.get("selection_mode") == "neighbor_fill"
                else f"{record['capture_idx']} {record['group_name']}"
            )
            cv2.putText(
                canvas,
                capture_group_text,
                (x0 + 12, y0 + 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (190, 230, 190),
                1,
                cv2.LINE_AA,
            )
            meta_text = (
                f"fill={record['neighbor_support_count']} vis={record['plot_visible_ratio']:.2f}"
                if record.get("selection_mode") == "neighbor_fill"
                else f"s={record['score']:.2f} vis={record['plot_visible_ratio']:.2f}"
            )
            cv2.putText(
                canvas,
                meta_text,
                (x0 + 12, y0 + 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (180, 220, 180),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                canvas,
                "UNASSIGNED",
                (x0 + 28, y0 + CELL_SIZE // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.80,
                (120, 120, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), 1)
        canopy_image_count = record["canopy_image_count"] if record is not None else 0
        cv2.putText(canvas, f"{plot_id}  n={canopy_image_count}", (x0 + 12, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"R{int(plot_row['ROW'])} C{int(plot_row['COL'])}", (x0 + 12, y1 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 210, 210), 1, cv2.LINE_AA)

    for row_idx, row_value in enumerate(rows):
        y = MARGIN + row_idx * CELL_SIZE + CELL_SIZE // 2
        cv2.putText(canvas, f"ROW {row_value}", (24, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    for col_idx, col_value in enumerate(cols):
        x = MARGIN + col_idx * CELL_SIZE + 18
        cv2.putText(canvas, f"COL {col_value}", (x, COL_LABEL_Y), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "N", (width - 92, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.96, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.arrowedLine(canvas, (width - 74, ARROW_CENTER_Y), (width - 74, 54), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.18)
    cv2.putText(canvas, "E", (width - 22, ARROW_CENTER_Y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.arrowedLine(canvas, (width - 146, ARROW_CENTER_Y), (width - 38, ARROW_CENTER_Y), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.18)
    return canvas, centers


def _is_full_plot_candidate(record: AssignmentRecord) -> bool:
    return (
        record.plot_visible_ratio >= MIN_FULL_PLOT_VISIBLE_RATIO
        and record.plot_edge_clearance_px >= MIN_FULL_PLOT_EDGE_CLEARANCE_PX
    )


def _choose_best_records(records: list[AssignmentRecord], image_cache: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[AssignmentRecord]] = {}
    for record in records:
        grouped.setdefault(record.plot_id, []).append(record)

    for plot_id, plot_records in grouped.items():
        candidates = [record for record in plot_records if record.score >= MIN_REPRESENTATIVE_SCORE]
        if not candidates:
            candidates = list(plot_records)

        full_plot_candidates = [record for record in candidates if _is_full_plot_candidate(record)]
        if full_plot_candidates:
            candidates = full_plot_candidates

        preferred = [record for record in candidates if record.group_name == PREFERRED_REPRESENTATIVE_GROUP]
        if preferred:
            candidates = preferred

        candidates = sorted(
            candidates,
            key=lambda record: (
                record.nadir_distance_m if record.nadir_distance_m is not None else float("inf"),
                -record.plot_visible_ratio,
                -record.plot_edge_clearance_px,
                -record.score,
            ),
        )

        chosen = candidates[0]
        best[plot_id] = {
            "rank": (chosen.nadir_distance_m if chosen.nadir_distance_m is not None else float("inf"), -chosen.score),
            "image": image_cache[chosen.image_stem],
            "bbox": chosen.plot_bbox,
            "capture_idx": chosen.capture_idx,
            "group_name": chosen.group_name,
            "row": chosen.row,
            "col": chosen.col,
            "score": chosen.score,
            "nadir_distance_m": chosen.nadir_distance_m,
            "plot_visible_ratio": chosen.plot_visible_ratio,
            "plot_edge_clearance_px": chosen.plot_edge_clearance_px,
            "canopy_image_count": len(plot_records),
            "is_full_plot_candidate": _is_full_plot_candidate(chosen),
            "passed_score_floor": chosen.score >= MIN_REPRESENTATIVE_SCORE,
            "selection_mode": "assigned",
            "neighbor_support_count": 0,
            "neighbor_support_plot_ids": [],
        }
    return best


def run_strategy4(
    annotation_source: str = GROUND_TRUTH_SOURCE,
    yolo_model: Any | None = None,
    sam2_point_predictor: Any | None = None,
    yolo_weights: Path = DEFAULT_YOLO_WEIGHTS,
    yolo_conf: float = YOLO_CONF_THRESH,
    yolo_imgsz: int = YOLO_IMGSZ,
    yolo_device: str = "cpu",
) -> None:
    _materialize_dataset()
    cfg = _load_config()
    plots_gdf = _load_shapefile(cfg)
    metadata_df = pd.read_csv(METADATA_CSV, low_memory=False)
    metadata_df = metadata_df.assign(capture_idx_norm=metadata_df["capture_idx"].map(_normalize_capture_idx)).copy()
    uuid_by_capture = dict(zip(metadata_df["capture_idx_norm"], metadata_df["CaptureUUID"]))
    capture_by_uuid = {value: key for key, value in uuid_by_capture.items()}
    matches_df = pd.read_csv(MATCHES_CSV)
    matches_df["plot_id"] = matches_df["plot_id"].astype(str)
    nadir_lookup = {
        (str(row.plot_id), capture_by_uuid.get(str(row.CaptureUUID), "")): float(row.nadir_distance_m)
        for row in matches_df.itertuples()
        if capture_by_uuid.get(str(row.CaptureUUID), "")
    }

    result_root = _resolve_result_root(annotation_source)
    overlay_root = result_root / "overlays"

    result_root.mkdir(parents=True, exist_ok=True)
    overlay_root.mkdir(parents=True, exist_ok=True)
    assignment_records: list[AssignmentRecord] = []
    image_cache: dict[str, np.ndarray] = {}
    image_group_lookup: dict[str, str] = {}
    annotations_by_image: dict[str, list[CanopyAnnotation]] = {}
    assignments_by_image: dict[str, list[tuple[CanopyAnnotation, PlotProjection, float]]] = {}
    projection_cache: dict[tuple[str, str], PlotProjection] = {}
    processed_overlay_stems: list[str] = []
    source_annotation_stems: list[str] = []

    for group_name in LABEL_GROUPS:
        for json_path in sorted((DATA_ROOT / group_name).glob("*.json")):
            image_path = json_path.with_suffix(".png")
            image_stem = image_path.stem
            source_annotation_stems.append(image_stem)
            capture_idx = image_stem.split("_")[1]
            metadata_rows = metadata_df[metadata_df["capture_idx_norm"] == capture_idx]
            if metadata_rows.empty:
                logger.warning("Metadata not found for capture %s", capture_idx)
                continue
            image_rgb, annotations = _load_annotations(
                image_path,
                annotation_source=annotation_source,
                yolo_model=yolo_model,
                sam2_point_predictor=sam2_point_predictor,
                yolo_conf=yolo_conf,
                yolo_imgsz=yolo_imgsz,
                yolo_device=yolo_device,
            )
            image_cache[image_stem] = image_rgb
            image_group_lookup[image_stem] = group_name
            annotations_by_image[image_stem] = annotations
            projections = _project_plots(plots_gdf, metadata_rows.iloc[0], cfg, image_rgb.shape[1], image_rgb.shape[0])
            for projection in projections:
                projection_cache[(image_stem, projection.plot_id)] = projection
            assignments = _assign_annotations(annotations, projections)
            assignments_by_image[image_stem] = assignments
            capture_uuid = uuid_by_capture.get(capture_idx)
            for annotation, projection, score in assignments:
                nadir_distance = None
                if capture_uuid is not None:
                    matched = matches_df[(matches_df["plot_id"] == projection.plot_id) & (matches_df["CaptureUUID"] == capture_uuid)]
                    if not matched.empty:
                        nadir_distance = float(matched.iloc[0]["nadir_distance_m"])
                assignment_records.append(
                    AssignmentRecord(
                        image_stem=image_stem,
                        group_name=group_name,
                        capture_idx=capture_idx,
                        plot_id=projection.plot_id,
                        row=projection.row,
                        col=projection.col,
                        annotation_index=annotation.index,
                        score=score,
                        nadir_distance_m=nadir_distance,
                        plot_bbox=projection.bbox,
                        plot_visible_ratio=projection.visible_ratio,
                        plot_edge_clearance_px=projection.edge_clearance_px,
                        annotation_confidence=annotation.confidence,
                    )
                )
    estimated_plot_ids: list[str] = []
    if annotation_source in (YOLO_SOURCE, YOLO_SAM2_POINT_SOURCE):
        estimated_plot_ids = sorted(_identify_neighbor_fill_plot_ids(assignment_records, plots_gdf))
        if estimated_plot_ids:
            estimated_set = set(estimated_plot_ids)
            assignment_records = [record for record in assignment_records if record.plot_id not in estimated_set]
            for image_stem, assignments in assignments_by_image.items():
                assignments_by_image[image_stem] = [
                    assignment for assignment in assignments
                    if assignment[1].plot_id not in estimated_set
                ]

    for image_stem in sorted(image_cache):
        _draw_overlay(
            image_cache[image_stem],
            annotations_by_image[image_stem],
            assignments_by_image.get(image_stem, []),
            overlay_root / f"{image_stem}_overlay.png",
        )
        processed_overlay_stems.append(image_stem)

    records_df = pd.DataFrame([record.__dict__ for record in assignment_records])
    records_df.to_csv(result_root / "strategy4_assignments.csv", index=False)
    best_records = _choose_best_records(assignment_records, image_cache)
    for plot_id in estimated_plot_ids:
        estimated = _estimate_plot_from_neighbors(
            plot_id=plot_id,
            records=assignment_records,
            plots_gdf=plots_gdf,
            projection_cache=projection_cache,
            image_cache=image_cache,
            image_group_lookup=image_group_lookup,
            nadir_lookup=nadir_lookup,
        )
        if estimated is not None:
            best_records[plot_id] = estimated
    representatives_df = pd.DataFrame(
        [
            {
                "plot_id": plot_id,
                "annotation_source": _annotation_source_label(annotation_source),
                "capture_idx": record["capture_idx"],
                "group_name": record["group_name"],
                "score": record["score"],
                "nadir_distance_m": record["nadir_distance_m"],
                "plot_visible_ratio": record["plot_visible_ratio"],
                "plot_edge_clearance_px": record["plot_edge_clearance_px"],
                "canopy_image_count": record["canopy_image_count"],
                "is_full_plot_candidate": record["is_full_plot_candidate"],
                "passed_score_floor": record["passed_score_floor"],
                "selection_mode": record.get("selection_mode", "assigned"),
                "neighbor_support_count": record.get("neighbor_support_count", 0),
                "neighbor_support_plot_ids": ",".join(record.get("neighbor_support_plot_ids", [])),
            }
            for plot_id, record in sorted(best_records.items())
        ]
    )
    representatives_df.to_csv(result_root / "strategy4_representatives.csv", index=False)
    matrix_canvas, _ = _build_matrix_canvas(plots_gdf, best_records, annotation_source)
    cv2.imwrite(str(result_root / "strategy4_plot_matrix.png"), matrix_canvas)
    stale_overlay = result_root / "strategy4_plot_matrix_shapefile_overlay.png"
    if stale_overlay.exists():
        stale_overlay.unlink()

    expected_plot_ids = sorted(plots_gdf["plot_id"].astype(str).unique())
    represented_plot_ids = sorted(best_records.keys())
    missing_plot_ids = sorted(set(expected_plot_ids) - set(represented_plot_ids))
    missing_overlay_stems = sorted(set(source_annotation_stems) - set(processed_overlay_stems))

    summary = {
        "source_date": SOURCE_DATE,
        "materialized_dataset_root": str(DATA_ROOT),
        "image_manifest_root": str(DATA_ROOT),
        "result_root": str(result_root),
        "annotation_source": _annotation_source_label(annotation_source),
        "expected_plot_count": int(len(expected_plot_ids)),
        "overlay_count": int(len(list(overlay_root.glob("*.png")))),
        "assignment_count": int(len(assignment_records)),
        "assigned_plot_count": int(records_df["plot_id"].nunique()) if not records_df.empty else 0,
        "representative_plot_count": int(len(best_records)),
        "missing_plot_ids": missing_plot_ids,
        "missing_overlay_stems": missing_overlay_stems,
        "estimated_plot_ids": estimated_plot_ids,
        "estimated_plot_count": int(len(estimated_plot_ids)),
        "matrix_orientation": "north_up_east_right",
        "representative_preference": PREFERRED_REPRESENTATIVE_GROUP,
        "representative_rule": "score_floor_then_prefer_full_plot_then_inline_then_nearest_nadir",
        "full_plot_visible_ratio_threshold": MIN_FULL_PLOT_VISIBLE_RATIO,
        "full_plot_edge_clearance_px_threshold": MIN_FULL_PLOT_EDGE_CLEARANCE_PX,
        "representative_score_floor": MIN_REPRESENTATIVE_SCORE,
    }
    if annotation_source == GROUND_TRUTH_SOURCE:
        summary["source_annotation_root"] = str(LEGACY_DATA_ROOT)
    if annotation_source == YOLO_SOURCE:
        summary["source_annotation_root"] = None
        summary["annotation_generation_note"] = (
            "YOLO26 inference runs on the same materialized PNG inventory used for the ground-truth comparison set"
        )
        summary["yolo_weights"] = str(yolo_weights)
        summary["yolo_conf"] = yolo_conf
        summary["yolo_imgsz"] = yolo_imgsz
        summary["yolo_device"] = yolo_device
    if annotation_source == YOLO_SAM2_POINT_SOURCE:
        summary["source_annotation_root"] = None
        summary["annotation_generation_note"] = (
            "Plot assignment is computed from YOLO26 detection boxes; SAM2 point masks are retained only as box-internal canopy refinement on the same materialized PNG inventory"
        )
        summary["assignment_geometry"] = "yolo26_boxes"
        summary["refinement_geometry"] = "sam2_point_masks"
        summary["yolo_weights"] = str(yolo_weights)
        summary["yolo_conf"] = yolo_conf
        summary["yolo_imgsz"] = yolo_imgsz
        summary["yolo_device"] = yolo_device
        summary["sam2_prompt_mode"] = "point"
        summary["sam2_point_cfg"] = DEFAULT_SAM2_POINT_CFG
        summary["sam2_point_base_checkpoint"] = str(DEFAULT_SAM2_POINT_BASE)
        summary["sam2_point_checkpoint"] = str(DEFAULT_SAM2_POINT_CKPT)
    (result_root / "strategy4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Strategy 4 outputs written to %s", result_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the 2025-05-06 strategy-4 image-space lattice pilot.")
    parser.add_argument(
        "--annotation-source",
        choices=(GROUND_TRUTH_SOURCE, YOLO_SOURCE, YOLO_SAM2_POINT_SOURCE, "both"),
        default=GROUND_TRUTH_SOURCE,
        help="Annotation source used to build the lattice.",
    )
    parser.add_argument("--yolo-weights", type=Path, default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--yolo-conf", type=float, default=YOLO_CONF_THRESH)
    parser.add_argument("--yolo-imgsz", type=int, default=YOLO_IMGSZ)
    parser.add_argument("--device", default=_default_yolo_device())
    return parser


def main() -> None:
    _ensure_logging()
    args = build_parser().parse_args()

    yolo_model = None
    sam2_point_predictor = None
    if args.annotation_source in (YOLO_SOURCE, YOLO_SAM2_POINT_SOURCE, "both"):
        yolo_model = _load_yolo_model(args.yolo_weights)
    if args.annotation_source == YOLO_SAM2_POINT_SOURCE:
        sam2_point_predictor = _load_sam2_point_predictor(device=args.device)

    sources = [GROUND_TRUTH_SOURCE, YOLO_SOURCE] if args.annotation_source == "both" else [args.annotation_source]
    for annotation_source in sources:
        run_strategy4(
            annotation_source=annotation_source,
            yolo_model=yolo_model,
            sam2_point_predictor=sam2_point_predictor,
            yolo_weights=args.yolo_weights,
            yolo_conf=args.yolo_conf,
            yolo_imgsz=args.yolo_imgsz,
            yolo_device=args.device,
        )


if __name__ == "__main__":
    main()