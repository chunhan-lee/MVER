"""Shared pytest fixtures for the UI service tests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    """A batch raw-image root: 2 recognized date folders + loose non-date entries."""
    root = tmp_path / "raw_images"
    for date in ("2025-06-18", "2025-07-01"):
        (root / date).mkdir(parents=True)
    # Loose entries that must be ignored by date discovery
    (root / "panel_albedo.csv").write_text("wavelength,albedo\n", encoding="utf-8")
    (root / "refl_panel").mkdir()
    return root


@pytest.fixture
def results_root(tmp_path: Path) -> Path:
    """A per-date results root (where panel_override.json side-cars live)."""
    root = tmp_path / "results" / "pipeline_runs"
    (root / "2025-06-18").mkdir(parents=True)
    return root


@pytest.fixture
def minimal_cfg() -> dict[str, Any]:
    """Smallest cfg the services touch (mirrors config.yaml keys used)."""
    return {
        "sensor": {"image_height_px": 48, "image_width_px": 48},
        "processing": {},
        "output": {"vegetation_indices": ["NDVI", "GNDVI", "NDRE"]},
        "paths": {
            "raw_images_dir": "data/raw_images",
            "output_dir": "results/pipeline_runs",
        },
    }
