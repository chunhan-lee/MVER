"""
tests/test_run_pipeline.py
===========================
Unit tests for ``run_pipeline.py`` — CLI argument parsing, config loading,
helper functions, step dependency validation, and dry-run mode.

These tests do NOT require real image data; they exercise the pipeline
orchestration logic with mocks and synthetic data where needed.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import sys

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from run_pipeline import (
    ALL_STEPS,
    STEP_NAMES,
    _date_to_folder_name,
    _group_captures_from_metadata,
    _load_panel_override_masks,
    _parse_dates,
    _parse_steps,
    _resolve_output_dir,
    _resolve_raw_dir,
    load_config,
    main,
    parse_args,
    run_pipeline_for_date,
)

# =====================================================================
# Fixtures
# =====================================================================

_SAMPLE_CONFIG = {
    "paths": {
        "raw_images_dir": "data/raw_images",
        "panel_before_dir": "data/raw_images/2025-05-06/refl_panel/before",
        "panel_after_dir": "data/raw_images/2025-05-06/refl_panel/after",
        "panel_albedo_csv": "data/raw_images/2025-05-06/panel_albedo.csv",
        "shapefile": "data/shapefiles/dip_plots_c_2025_32632",
        "output_dir": "results/pipeline_runs",
        "indice_list_csv": "pipeline/06_vi_calculation/indice_list.csv",
    },
    "sensor": {
        "bands": {"Green": 560, "Red": 650, "RedEdge": 730, "NIR": 860},
        "image_width_px": 2592,
        "image_height_px": 1944,
        "pixel_size_um": 2.0,
        "focal_length_mm": 4.34,
        "focal_length_px": 2170,
        "bit_depth": 16,
        "black_level": 3200,
    },
    "flight": {"altitude_m": 25.0, "gsd_cm_per_px": 1.15},
    "crs": {"epsg": 32632},
    "processing": {
        "rtk_flag_required": 50,
        "vza_max_deg": 10.0,
        "plot_buffer_m": 0.25,
        "min_coverage_ratio": 0.80,
        "ndvi_vegetation_threshold": 0.20,
        "min_vegetation_pixels": 100,
        "min_vegetation_coverage": 0.3,
    },
    "panel": {
        "band_wavelength_ranges": {
            "Green": [548, 572],
            "Red": [634, 666],
            "RedEdge": [714, 746],
            "NIR": [834, 886],
        },
        "calibration_timing": "average",
    },
    "output": {
        "csv_prefix": "results",
        "gpkg_prefix": "results",
        "vegetation_indices": ["NDVI", "GNDVI", "EVI2"],
    },
}


@pytest.fixture
def sample_config():
    """Return a copy of sample config dict."""
    import copy
    return copy.deepcopy(_SAMPLE_CONFIG)


@pytest.fixture
def config_yaml_file(tmp_path):
    """Write a minimal config YAML and return its path."""
    import yaml
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.dump(_SAMPLE_CONFIG), encoding="utf-8")
    return cfg_path


# =====================================================================
# Test: parse_args
# =====================================================================


class TestParseArgs:
    """Tests for CLI argument parsing."""

    def test_minimal_args(self):
        args = parse_args(["--date", "20250506"])
        assert args.date == "20250506"
        assert args.config == Path("config.yaml")
        assert args.output is None
        assert args.dry_run is False
        assert args.log_level == "INFO"

    def test_all_args(self, tmp_path):
        args = parse_args([
            "--config", str(tmp_path / "cfg.yaml"),
            "--date", "20250506,20250510",
            "--steps", "1,3,5",
            "--output", str(tmp_path / "out"),
            "--dry-run",
            "--log-level", "DEBUG",
        ])
        assert str(args.config) == str(tmp_path / "cfg.yaml")
        assert args.date == "20250506,20250510"
        assert args.steps == "1,3,5"
        assert args.output == tmp_path / "out"
        assert args.dry_run is True
        assert args.log_level == "DEBUG"

    def test_date_optional_defaults_to_none(self):
        """--date is optional; None means process all known flight dates."""
        args = parse_args([])
        assert args.date is None


# =====================================================================
# Test: _parse_steps
# =====================================================================


class TestParseSteps:
    """Tests for step parsing."""

    def test_single_step(self):
        assert _parse_steps("1") == [1]

    def test_multiple_steps(self):
        assert _parse_steps("1,3,5") == [1, 3, 5]

    def test_range_steps(self):
        assert _parse_steps("1-4") == [1, 2, 3, 4]

    def test_mixed_range_and_single(self):
        assert _parse_steps("1,3-5,8") == [1, 3, 4, 5, 8]

    def test_deduplication(self):
        assert _parse_steps("1,1,2,2") == [1, 2]

    def test_all_steps_default(self):
        default_str = ",".join(str(s) for s in ALL_STEPS)
        assert _parse_steps(default_str) == ALL_STEPS

    def test_invalid_step_raises(self):
        with pytest.raises(ValueError, match="Invalid step"):
            _parse_steps("0")

    def test_out_of_range_step_raises(self):
        with pytest.raises(ValueError, match="Invalid step"):
            _parse_steps("9")

    def test_whitespace_handling(self):
        assert _parse_steps(" 1 , 2 , 3 ") == [1, 2, 3]


# =====================================================================
# Test: _parse_dates
# =====================================================================


class TestParseDates:
    """Tests for date parsing."""

    def test_single_date(self):
        assert _parse_dates("20250506") == ["20250506"]

    def test_multiple_dates(self):
        assert _parse_dates("20250506,20250510") == ["20250506", "20250510"]

    def test_whitespace(self):
        assert _parse_dates(" 20250506 , 20250510 ") == ["20250506", "20250510"]

    def test_empty_string(self):
        assert _parse_dates("") == []

    def test_trailing_comma(self):
        assert _parse_dates("20250506,") == ["20250506"]


# =====================================================================
# Test: _date_to_folder_name
# =====================================================================


class TestDateToFolderName:
    """Tests for date-to-folder conversion."""

    def test_yyyymmdd(self):
        assert _date_to_folder_name("20250506") == "2025-05-06"

    def test_already_formatted(self):
        assert _date_to_folder_name("2025-05-06") == "2025-05-06"

    def test_short_string(self):
        assert _date_to_folder_name("abc") == "abc"


# =====================================================================
# Test: load_config
# =====================================================================


class TestLoadConfig:
    """Tests for config loading."""

    def test_valid_config(self, config_yaml_file):
        cfg = load_config(config_yaml_file)
        assert "paths" in cfg
        assert "sensor" in cfg

    def test_missing_config(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.yaml")

    def test_empty_config(self, tmp_path):
        empty = tmp_path / "empty.yaml"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            load_config(empty)


# =====================================================================
# Test: _resolve_raw_dir / _resolve_output_dir
# =====================================================================


class TestResolvePaths:
    """Tests for path resolution."""

    def test_resolve_raw_dir(self, sample_config):
        path = _resolve_raw_dir(sample_config, "20250506")
        assert path == Path("data/raw_images/2025-05-06")

    def test_resolve_output_dir_from_config(self, sample_config):
        path = _resolve_output_dir(sample_config)
        assert path == Path("results/pipeline_runs")

    def test_resolve_output_dir_override(self, sample_config):
        path = _resolve_output_dir(sample_config, Path("/tmp/out"))
        assert path == Path("/tmp/out")


# =====================================================================
# Test: STEP_NAMES constants
# =====================================================================


class TestConstants:
    """Tests for pipeline constants."""

    def test_all_steps_has_names(self):
        for step in ALL_STEPS:
            assert step in STEP_NAMES

    def test_step_range(self):
        assert ALL_STEPS == [1, 2, 3, 4, 5, 6, 7, 8]


# =====================================================================
# Test: _group_captures_from_metadata
# =====================================================================


class TestGroupCaptures:
    """Tests for grouping captures from metadata."""

    def test_groups_by_capture_idx(self, tmp_path):
        # Create fake TIF files
        for cap in ["0001", "0002"]:
            for suffix in ["MS_G", "MS_R", "MS_RE", "MS_NIR"]:
                (tmp_path / f"DJI_20250506120000_{cap}_{suffix}.TIF").touch()

        metadata_df = pd.DataFrame({
            "capture_idx": ["0001", "0002"],
        })

        captures = _group_captures_from_metadata(metadata_df, tmp_path)
        assert "0001" in captures
        assert "0002" in captures
        assert len(captures["0001"]) == 4
        assert "Green" in captures["0001"]
        assert "NIR" in captures["0001"]

    def test_empty_dir(self, tmp_path):
        metadata_df = pd.DataFrame({"capture_idx": ["0001"]})
        captures = _group_captures_from_metadata(metadata_df, tmp_path)
        assert len(captures) == 0


# =====================================================================
# Test: run_pipeline_for_date — dry run
# =====================================================================


class TestDryRun:
    """Tests for dry-run mode."""

    def test_dry_run_returns_plan(self, sample_config, tmp_path):
        # Create fake raw dir
        raw_dir = tmp_path / "data" / "raw_images" / "2025-05-06"
        raw_dir.mkdir(parents=True)

        sample_config["paths"]["raw_images_dir"] = str(tmp_path / "data" / "raw_images")

        result = run_pipeline_for_date(
            cfg=sample_config,
            date_str="20250506",
            steps=[1, 2, 3],
            output_dir=tmp_path / "output",
            dry_run=True,
        )
        assert result.get("dry_run") is True
        assert result["steps"] == [1, 2, 3]

    def test_dry_run_missing_raw_dir(self, sample_config, tmp_path):
        sample_config["paths"]["raw_images_dir"] = str(tmp_path / "nonexistent")

        result = run_pipeline_for_date(
            cfg=sample_config,
            date_str="20250506",
            steps=[1],
            output_dir=tmp_path / "output",
            dry_run=False,
        )
        assert "error" in result

    def test_dry_run_uses_raw_dir_override(self, sample_config, tmp_path):
        raw_root = tmp_path / "raw_images"
        compact_raw_dir = raw_root / "20250506"
        compact_raw_dir.mkdir(parents=True)
        sample_config["paths"]["raw_images_dir"] = str(raw_root)

        result = run_pipeline_for_date(
            cfg=sample_config,
            date_str="2025-05-06",
            steps=[1],
            output_dir=tmp_path / "output",
            dry_run=True,
            raw_dir_override=compact_raw_dir,
        )

        assert result.get("dry_run") is True


# =====================================================================
# Test: main() CLI integration
# =====================================================================


class TestMainCLI:
    """Tests for main() entry point."""

    def test_missing_config_returns_1(self, tmp_path):
        rc = main(["--config", str(tmp_path / "nope.yaml"), "--date", "20250506"])
        assert rc == 1

    def test_invalid_steps_returns_1(self, config_yaml_file):
        rc = main([
            "--config", str(config_yaml_file),
            "--date", "20250506",
            "--steps", "0,99",
        ])
        assert rc == 1

    def test_dry_run_succeeds(self, config_yaml_file, tmp_path, monkeypatch):
        # Create the raw dir so dry-run finds it
        raw_dir = Path(str(config_yaml_file.parent)) / "data" / "raw_images" / "2025-05-06"
        raw_dir.mkdir(parents=True)
        monkeypatch.chdir(config_yaml_file.parent)  # raw_images_dir in the fixture is cwd-relative

        rc = main([
            "--config", str(config_yaml_file),
            "--date", "20250506",
            "--dry-run",
            "--output", str(tmp_path / "out"),
        ])
        assert rc == 0


class TestLoadPanelOverrideMasks:
    """A UI-saved panel_override.json must be picked up by a CLI run too —
    previously only the UI's own Run button read it back."""

    def test_no_file_returns_none(self, tmp_path):
        masks, capture = _load_panel_override_masks({}, tmp_path / "2025-05-06")
        assert masks is None
        assert capture is None

    def test_saved_override_rasterizes_to_masks(self, tmp_path):
        from ui.services.panel_override import save_override
        from ui.state import PanelOverride

        date_folder = tmp_path / "2025-05-06"
        save_override(
            PanelOverride(
                date="2025-05-06",
                capture_key="DJI_20250506130420_0001",
                linked=False,
                polygons={"RedEdge": [[10, 10], [50, 10], [50, 50], [10, 50]]},
            ),
            results_root=tmp_path,
            output_dir=date_folder,
        )

        masks, capture = _load_panel_override_masks(
            {"sensor": {"image_height_px": 100, "image_width_px": 100}}, date_folder,
        )
        assert capture == "DJI_20250506130420_0001"
        assert set(masks) == {"RedEdge"}
        assert masks["RedEdge"].shape == (100, 100)
        assert masks["RedEdge"].sum() > 0  # the quad rasterized to a non-empty mask

    def test_override_without_capture_key_is_ignored(self, tmp_path):
        """Boxes with no capture identity could belong to any of a date's
        panel shots; applying them to a guess is worse than re-detecting."""
        import json

        date_folder = tmp_path / "2025-05-06"
        date_folder.mkdir(parents=True)
        (date_folder / "panel_override.json").write_text(json.dumps({
            "date": "2025-05-06", "linked": False,
            "polygons_before": {"RedEdge": [[10, 10], [50, 10], [50, 50], [10, 50]]},
            "polygons_after": {},
        }), encoding="utf-8")

        assert _load_panel_override_masks({}, date_folder) == (None, None)


# =====================================================================
# Test: Step dependency validation
# =====================================================================


class TestStepDependencies:
    """Tests for step prerequisite checks."""

    def test_step2_requires_step1(self, sample_config, tmp_path):
        raw_dir = tmp_path / "data" / "raw_images" / "2025-05-06"
        raw_dir.mkdir(parents=True)
        sample_config["paths"]["raw_images_dir"] = str(tmp_path / "data" / "raw_images")

        # Running step 2 alone should fail (no metadata_df)
        result = run_pipeline_for_date(
            cfg=sample_config,
            date_str="20250506",
            steps=[2],
            output_dir=tmp_path / "output",
        )
        assert "error" in result
        assert "Step 1" in result["error"] or "metadata" in result["error"]

    def test_step3_requires_step1(self, sample_config, tmp_path):
        raw_dir = tmp_path / "data" / "raw_images" / "2025-05-06"
        raw_dir.mkdir(parents=True)
        sample_config["paths"]["raw_images_dir"] = str(tmp_path / "data" / "raw_images")

        result = run_pipeline_for_date(
            cfg=sample_config,
            date_str="20250506",
            steps=[3],
            output_dir=tmp_path / "output",
        )
        assert "error" in result

    def test_step4_requires_step3(self, sample_config, tmp_path):
        raw_dir = tmp_path / "data" / "raw_images" / "2025-05-06"
        raw_dir.mkdir(parents=True)
        sample_config["paths"]["raw_images_dir"] = str(tmp_path / "data" / "raw_images")

        result = run_pipeline_for_date(
            cfg=sample_config,
            date_str="20250506",
            steps=[4],
            output_dir=tmp_path / "output",
        )
        assert "error" in result

    def test_step56_requires_prerequisites(self, sample_config, tmp_path):
        raw_dir = tmp_path / "data" / "raw_images" / "2025-05-06"
        raw_dir.mkdir(parents=True)
        sample_config["paths"]["raw_images_dir"] = str(tmp_path / "data" / "raw_images")

        result = run_pipeline_for_date(
            cfg=sample_config,
            date_str="20250506",
            steps=[5],  # without 1-4
            output_dir=tmp_path / "output",
        )
        assert "error" in result


# =====================================================================
# Test: _build_camera_params_for_capture
# =====================================================================


class TestBuildCameraParams:
    """Tests for camera params construction."""

    def test_basic_construction(self, sample_config):
        from run_pipeline import _build_camera_params_for_capture

        row = pd.Series({
            "capture_idx": "0001",
            "CaptureUUID": "test-uuid",
            "center_easting": 500000.0,
            "center_northing": 5000000.0,
            "RelativeAltitude": 25.0,
            "GimbalPitchDegree": -90.0,
            "GimbalYawDegree": 0.0,
            "GimbalRollDegree": 0.0,
            "nir_CalibratedFocalLength": 2170.0,
            "dewarp_cx": None,
            "dewarp_cy": None,
            "dewarp_fx": None,
            "dewarp_fy": None,
            "nir_CalibratedOpticalCenterX": None,
            "nir_CalibratedOpticalCenterY": None,
        })

        params = _build_camera_params_for_capture(row, sample_config)
        assert params.cam_e == 500000.0
        assert params.cam_n == 5000000.0
        assert params.altitude_agl == 25.0
        assert params.gimbal_pitch == -90.0
        assert params.image_width == 2592

    def test_nan_handling(self, sample_config):
        from run_pipeline import _build_camera_params_for_capture

        row = pd.Series({
            "capture_idx": "0001",
            "CaptureUUID": "test-uuid",
            "center_easting": 500000.0,
            "center_northing": 5000000.0,
            "RelativeAltitude": 25.0,
            "GimbalPitchDegree": -90.0,
            "GimbalYawDegree": 0.0,
            "GimbalRollDegree": 0.0,
            "nir_CalibratedFocalLength": 2170.0,
            "dewarp_cx": float("nan"),
            "dewarp_cy": float("nan"),
            "dewarp_fx": float("nan"),
            "dewarp_fy": float("nan"),
            "nir_CalibratedOpticalCenterX": None,
            "nir_CalibratedOpticalCenterY": None,
        })

        params = _build_camera_params_for_capture(row, sample_config)
        assert params.principal_cx is None
        assert params.principal_cy is None
        assert params.focal_length_x is None
        assert params.focal_length_y is None

