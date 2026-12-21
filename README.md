# MVER

MVER (Multispectral Vegetation Index Extractor from Raw Drone-Based Aerial Images) is a pipeline that
extracts vegetation indices directly from raw multispectral drone-based aerial images, without relying
on structure-from-motion (SfM) reconstruction processing.

MVER extracts plot-level reflectance and vegetation indices (VIs) directly from the raw
images of a DJI Mavic 3 Multispectral (M3M). A MicaSense Altum-PT is supported through a second camera
backend (see [Cameras](#cameras)). It needs no SfM step, no orthomosaic and no
ground control points. Each plot is located in every raw image by its position in the planned
plot lattice (YOLO26 detection, lattice assignment) and its canopy is segmented with SAM2
(box prompt). Reflectance comes from the reflectance panel (empirical line) and the DLS
irradiance of each capture.

This repository holds the pipeline version described in the manuscript:

> *Citation and DOI: to be added after publication.*

## What is in this repository

| Path | Content |
|---|---|
| `run_pipeline.py` | Command line entry point (Steps 1 to 8) |
| `config.yaml` | Default configuration (HAL 2025 site facts, M3M) |
| `config_altum_example.yaml` | The same configuration with the sensor facts of the Altum-PT and the `altum:` block. Replace the `path/to` entries |
| `pipeline/01_metadata` | EXIF/XMP parsing of the raw TIFs |
| `pipeline/02_calibration` | Radiometric calibration: vignette, dewarp, band alignment, DLS, reflectance panel detection and selection |
| `pipeline/03_geolocation` | Image footprints on the ground, VZA filter |
| `pipeline/04_plot_selection` | Plot to capture matching |
| `pipeline/05_ml_canopy` | Default plot extraction: YOLO26, lattice assignment, label unwrapping, SAM2 |
| `pipeline/05_plot_extraction` | Camera model and geometry helpers (also the geometry-only fallback, `--no-sam2`) |
| `pipeline/cameras` | Camera detection and the camera backends. The M3M is the core of the pipeline, `micasense_altum` supplies Step 1, Step 2 and the flight height for the Altum-PT |
| `pipeline/06_vi_calculation` | The 25 VIs of the manuscript (Table 2) |
| `pipeline/07_qc`, `08_output`, `09_report` | Quality control, output tables, HTML quality report |
| `pipeline/05_ml_canopy/canopy_segment/yolo26` | Scripts to retrain the detector (data preparation, augmentation, training) |
| `run_ui.py`, `ui/` | Graphical interface (NiceGUI): pick a date folder, review the metadata and the reflectance panel, set the run options, start the run and watch the progress. `ui/services` has the headless logic, `ui/views` the screens |
| `weights/` | The YOLO26 detector. SAM2 is downloaded separately (see `weights/README.md`) |
| `pipeline/05_ml_canopy/verify_assignment_lattice.py` | Ground-truth-free checks of the plot assignment (grid drift, leave-one-out) |

The numbered stage folders cannot be imported by Python as they are. `pipeline/__init__.py`
loads them under clean aliases (`pipeline.calibration`, `pipeline.ml_canopy`, and so on).
Run everything from the repository root.

### Where the Supplement algorithms live

| Supplement | Code |
|---|---|
| Algorithm S1 (panel detection, consensus, panel capture choice) | `pipeline/02_calibration/panel_detection.py`, `panel_selection.py`, `capture_calibration.py` |
| Algorithm S2 (ICP, consensus, assignment, label unwrapping) | `pipeline/05_ml_canopy/_yolo_v5_core.py`, `_yolo_v5_pipeline.py`, `_label_unwrap.py` |
| Table S2 (parameters) | Constants at the top of `_yolo_v5_core.py` and `_label_unwrap.py`, and the `ml_*` keys in `config.yaml` |

## Installation

Python 3.10 or newer. The pipeline was run with Python 3.11, numpy 2.4, torch 2.11,
ultralytics 8.4, geopandas 1.1 and opencv 4.13 on Windows 11 (CPU and CUDA).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The `sam2` package on PyPI is a community republish of Meta's SAM 2. The official
alternative is `pip install git+https://github.com/facebookresearch/sam2.git`.

Then place the model weights as described in `weights/README.md`.

The graphical interface needs two more packages (`pywebview` gives the native window, it is not needed with `--web`):

```bash
pip install nicegui pywebview
```

## Input data

```text
data/raw_images/<YYYY-MM-DD>/
    DJI_<timestamp>_<capture>_MS_G.TIF      # flat folder, 4 bands per capture:
    DJI_<timestamp>_<capture>_MS_R.TIF      #   _MS_G, _MS_R, _MS_RE, _MS_NIR
    DJI_<timestamp>_<capture>_MS_RE.TIF
    DJI_<timestamp>_<capture>_MS_NIR.TIF
    panel_albedo.csv                        # or serial_data_*.csv; albedo of the panel
    refl_panel/                             # panel captures (TIFs), any sub-folder layout
data/shapefiles/<your_plots>.shp            # plot polygons
```

- The raw TIFs are the unprocessed M3M files. Their EXIF/XMP metadata (RTK position, gimbal
  angles, DLS irradiance, band alignment matrix, dewarp parameters) is required.
- The panel albedo file is searched in the date folder first, then one level above it.
  `paths.panel_albedo_csv` in the config is only a fallback, so a site cannot silently inherit
  another site's panel.
- Panel folders can have any names. Every panel capture under `refl_panel/` is labelled
  before, after or between from its time stamp relative to the flight, and the capture whose
  DLS reading is closest to the flight is used. `--panel-capture <file prefix>` overrides this.
- The plot shapefile must be polygons in the projected CRS given in `config.yaml`
  (`crs.epsg`, default 32632) and needs the integer attributes `ROW` and `COL` (position in the
  plot lattice). A `plot_id` attribute is used when present.
- Site facts that must be set in the config: `paths.raw_images_dir`, `paths.shapefile`,
  `paths.panel_albedo_csv` (fallback), `paths.output_dir`, `flight.altitude_m`,
  `flight.gsd_cm_per_px`.

## Running

```bash
# one flight, all steps, with figures and quality report
python run_pipeline.py --config config.yaml --date 20250506

# several flights, different output folder
python run_pipeline.py --date 20250506,20250510 --output results/my_run

# check the configuration and the plan only
python run_pipeline.py --date 20250506 --dry-run

# geometry-only fallback without YOLO/SAM2
python run_pipeline.py --date 20250506 --no-sam2
```

`python run_pipeline.py --help` lists all options (`--steps`, `--plot-ids`, `--panel-capture`,
`--panel-dls-from-flight`, `--camera`, `--export-crops`, `--no-figures`, `--no-report`, `--all-dates`).

Steps: 1 metadata, 2 radiometric calibration, 3 geolocation and filtering, 4 plot selection,
5 plot extraction and masking, 6 VI calculation, 7 quality control, 8 output assembly.

### Cameras

The camera of a date folder is detected from its files, DJI M3M `DJI_<timestamp>_<n>_MS_<band>.TIF` or
MicaSense `IMG_<n>_<band>.tif` (in the folder or in card sub-folders such as `000`, `001`), and confirmed by the
EXIF Make of the first image. A folder with both kinds, or a Make that contradicts the file names, stops the run.
`--camera dji_m3m|micasense_altum` or `sensor.camera` in the config sets it by hand. The log, the UI review
page and the run folder show which camera was used. From Step 3 on the pipeline is the same for both.

The M3M is the camera MVER was developed and validated on. The Altum-PT backend is **validated on one trial
(HAL 2026)**. Its differences:

- Reflectance comes from MicaSense's radiometric model. The panel is a frame shot on the ground (no position fix),
  chosen by the same rule as for the M3M, the DLS reading closest to the flight. Give the panel albedo as
  `altum.panel_albedo_csv` (or a `serial_data_*.csv` next to the images).
- The files carry no height above the plots. `altum.ground: baro_mver` takes it from the barometer and
  refines it with the plot scale of a first pass up to Step 6 (the run takes about twice as long).
  `altum.ground_m` or `altum.ground_dem` set it directly.
- Bands are aligned with MicaSense's ECC code (`altum.align: micasense`, about 90 min per flight on 8
  workers). `altum.alignment_json` reuses the homographies of an earlier run (`altum_calibration.json` in
  its date folder), which skips this step. `altum.align: translation` is a fast phase correlation.
- The attitude tags follow Pix4D's definition (`altum.attitude`). The UI needs no panel box for this camera.

```bash
python run_pipeline.py --config config_altum_example.yaml --date 20260625
```

### Graphical interface

```bash
python run_ui.py            # native desktop window
python run_ui.py --web      # browser tab instead
```

Select a date folder, or the parent folder of several dates for a batch. Check the metadata, confirm the
reflectance panel of each date, choose the options and start the run. The interface runs the same steps as
`run_pipeline.py` and writes the same outputs. A batch run also writes combined Output B, C and D tables
at the batch root. The satellite basemap of the review map comes from an online tile source. Without a
network, the flight path and the plot boundaries are still drawn, and a georeferenced GeoTIFF can be set as
the basemap under Settings. Machine-specific settings are kept in `ui/.ui_settings.json`, which is not tracked.

## Outputs

Everything for one flight is written to `<output_dir>/<YYYY-MM-DD>/`:

| File | Content |
|---|---|
| `results_B_<date>.csv` | Single image (SI): the capture with the smallest VZA for each plot |
| `results_C_<date>.csv` | Every capture of every plot, with its observation angle |
| `results_D_<date>.csv` | Weighted aggregation (WA) over the captures of each plot |
| `plot_assignment.csv`, `ml_canopy_segment/` | Plot to detection assignment and overlays per capture |
| `plot_qc_summary_<date>.csv`, `image_qc_summary_<date>.csv` | Quality control flags |
| `metadata_all.csv` | Parsed metadata of all captures |
| `pipeline_log_<time>.txt` | Run log with the full configuration snapshot |
| `figures/`, quality report (HTML) | Diagnostic figures and quality report (the report is skipped with `--no-report`) |

Each result table holds the four band reflectances and the 25 VIs. The VI definitions are in
`pipeline/06_vi_calculation/indice_list.csv` and in `pipeline/06_vi_calculation/indices.py`. A test
(`test_csv_and_config_match_registry`) keeps the two and `config.yaml` consistent. Extra VIs can
be added to the CSV as formulas of `Green`, `Red`, `RedEdge` and `NIR`.

## Tests

```bash
pip install -r requirements.txt pytest
python -m pytest
```

About 85 tests are skipped when the real raw data they check against is not available.

## Retraining the detector

The YOLO26 detector was fine-tuned on 150 labelled images (80 for training, expanded 10 times by
offline augmentation, 20 for validation and 50 for testing). The scripts are in
`pipeline/05_ml_canopy/canopy_segment/yolo26/` (see the README there). The labelled
images are not part of this repository.

## License

MIT, see `LICENSE`.
