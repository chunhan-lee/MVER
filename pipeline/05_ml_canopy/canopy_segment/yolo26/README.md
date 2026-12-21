# YOLO26 canopy detector

This folder contains a detection workflow for canopy bounding boxes built from LabelMe annotations.
The active default experiment is `new_full_aug` (100 newly annotated images × 10 offline augmentations).

## Files

- `augment_dataset.py`: offline augmentation — 10 geometric/photometric variants per training image with polygon coordinate transforms, custom `--val-dates`, and progress/ETA logging for long runs.
- `prepare_yolo_dataset.py`: convert polygon annotations to YOLO box labels and build train/val/test splits.
- `build_inline_annotation_dataset.py`: build an inline-only image set for manual LabelMe annotation review.
- `train_yolo26.py`: fine-tune a YOLO26 checkpoint on the converted dataset and evaluate on the test split.
- `visualize_yolo26_predictions.py`: render GT/prediction/overlay figures with detected boxes.
- `analyze_angle_effect.py`: descriptively compare axis-aligned box IoU against GT-polygon-vs-predicted-box overlap metrics under one-to-one matching, plus a rotated-GT-vs-box diagnostic metric.
- `archive/`: archived time-series tracking experiments that were kept for record but are no longer part of the active workflow.

## Recent updates (2026-05-20)

- Offline augmentation is now shared by the maintained SAM2 point-prompt training workflow, not only YOLO26 training.
- The augmentation entrypoint now prints progress and ETA, which makes the 80-image to 800-image expansion stage easier to monitor.
- Validation-date handling is parameterised so the augmentation split stays aligned with downstream SAM2 and YOLO experiments.

## Current model — new_full_aug (2026-05-19)

| Split | Images                          | Boxes  |
|-------|---------------------------------|--------|
| Train | 800 (80 base × 10 augmentations)| 28,340 |
| Val   | 20 (2025-06-25 + 2025-07-01)    | 696    |
| Test  | 50                              | 1,420  |

**Test-set performance** (conf=0.20, warm-start from prior best.pt, early-stop epoch 125/500):

| Precision | Recall | mAP@50 | mAP@50-95 |
|-----------|--------|--------|-----------|
| 0.980     | 0.975  | 0.984  | 0.901     |

Best weights: `runs/detect/yolo26_new_full_aug/weights/best.pt`

## Typical workflow

```powershell
# 1. Generate offline augmentations (80 base -> 800 train images)
python canopy_segment/yolo26/augment_dataset.py --clean

# 2. Convert to YOLO format (new_full_aug experiment)
python canopy_segment/yolo26/prepare_yolo_dataset.py

# 3. Fine-tune (warm-start, 500 epochs with early stopping)
python canopy_segment/yolo26/train_yolo26.py --device 0

# 4. Visualise test-set overlay figures
python canopy_segment/yolo26/visualize_yolo26_predictions.py \
    --weights canopy_segment/yolo26/runs/detect/yolo26_new_full_aug/weights/best.pt \
    --conf 0.20 --overlay-only --device 0
```

## Dataset experiments

| Experiment               | Train source                          | Val source                          | Test source                  |
|--------------------------|---------------------------------------|-------------------------------------|------------------------------|
| `new_full_aug` (default) | `dataset/images_aug/train/` (800 aug) | `dataset/images/train/` (val dates) | `dataset/images/test/`       |
| `new_full`               | `dataset/images/train/` (80 orig)     | same                                | same                         |
| `inline_only_pilot`      | legacy 10-image inline set            | legacy                              | legacy                       |
| `full_dataset`           | `canopy_segment/data/train/`          | auto date-split                     | `canopy_segment/data/test/`  |

## Next steps

### 1. Shapefile overlay validation

Evaluate whether YOLO-detected canopy boxes correctly correspond to individual plant rows defined in the field shapefile.

Key questions:
- Do detected boxes fall within the expected shapefile plot boundaries?
- How many detections are inside vs. outside any shapefile polygon?
- Does detection coverage (boxes per polygon) match the expected plant count?

Suggested approach: for each predicted box, compute its centroid and run a point-in-polygon test against the shapefile (GeoPandas + `shapely.geometry.Point.within`). The image-to-world coordinate transform (RTK geolocation from the m3m pipeline Step 3) provides the CRS mapping needed.

### 2. Canopy-to-shapefile assignment

Map each detected canopy box to a specific plant ID in the shapefile for time-series tracking.

Proposed assignment strategy:
1. **Project** predicted box centroids from image pixel space to world coordinates (reuse `pipeline/03_geolocation/` footprint + inverse projection from Step 5.1).
2. **Spatial join**: assign each centroid to the nearest shapefile polygon centroid (within a distance threshold, e.g. 0.5 m); use Hungarian matching when multiple boxes compete for the same polygon.
3. **Consistency check**: for captures of the same field across dates, the assigned plant ID per box should remain stable. Use IoU-based tracking or world-coordinate proximity to flag ID switches.
4. **Output**: a per-capture CSV of `[capture_id, date, plant_id, box_xyxy, confidence, world_xy]`.

## Archived experiments

The time-series correction experiments were archived after review.

- `archive/temporal_correct_inline.py`: minimal 3-frame temporal smoothing / gap fill.
- `archive/track_compare_sequences.py`: inline-only vs with-turn tracking comparison.

Current conclusion: these approaches were not retained because they underperformed the inline single-image baseline and did not justify added complexity.

## Outputs

- Source LabelMe data: `canopy_segment/data/{train,test}/`
- Annotation-ready image copy: `canopy_segment/yolo26/dataset/` (gitignored)
- Augmented training images: `canopy_segment/yolo26/dataset/images_aug/` (gitignored)
- YOLO training dataset: `canopy_segment/yolo26/yolo_dataset/` (gitignored)
- Training runs: `canopy_segment/yolo26/runs/detect/` (gitignored)
- Overlay figures: `results/canopy_segment/yolo26/canopy_check/` (gitignored)

The two dataset folders serve different purposes and should not be expected to match one-to-one:

- `canopy_segment/yolo26/dataset/` keeps PNG + JSON pairs for manual annotation work.
- `canopy_segment/yolo26/yolo_dataset/` is the converted YOLO train/val/test dataset with `labels/*.txt` and `dataset.yaml`.
- `canopy_segment/yolo26/dataset/images_aug/train/` is also the default augmented training source for the maintained SAM2 point-prompt workflow.

The angle-effect analysis is descriptive rather than causal. All per-instance metrics share the same one-to-one Hungarian assignment based on polygon-overlap F1, and the polygon-aware terms compare GT polygons against predicted axis-aligned boxes converted to polygons. This reduces some axis-aligned scoring bias, but it does not by itself prove why a degradation occurs.
