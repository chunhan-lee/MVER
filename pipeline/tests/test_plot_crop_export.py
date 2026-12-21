"""
tests/test_plot_crop_export.py
================================
Self-check for the post-hoc plot crop export feature (Step 5/6 add-on):
exports representative per-plot band/VI PNGs with SAM2 mask overlay.
"""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.ml_canopy.plot_crop_export import export_plot_crops

# Sensor is the pre-crop (full raw) frame; EDGE_CROP_RATIO=0.10 crops 4px off
# each side, matching the SAM2 mask/box coordinate frame used in production
# (both mask/box and the cropped reflectance array share that same frame).
CFG = {"processing": {}, "sensor": {"image_height_px": 48, "image_width_px": 48}}


def _fake_reflectance(h: int = 48, w: int = 48) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    bands = {}
    for name in ("Green", "Red", "RedEdge", "NIR"):
        arr = rng.uniform(0.05, 0.5, size=(h, w)).astype(np.float32)
        arr[0, 0] = np.nan  # calibration border NaN
        bands[name] = arr
    return bands


def test_export_plot_crops_writes_band_and_vi_pngs(tmp_path):
    reflectance_dict = {"0001": _fake_reflectance()}
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:20, 10:20] = True
    best_per_plot = {
        "P1": {"capture_idx": "0001", "box": (8, 8, 22, 22), "mask": mask,
               "is_yolo": True, "nadir_px": 5.0},
    }
    out_dir = tmp_path / "plot_crops"

    export_plot_crops(
        best_per_plot=best_per_plot,
        reflectance_dict=reflectance_dict,
        cfg=CFG,
        bands=["NIR", "Red"],
        vi_names=["NDVI"],
        alpha=0.4,
        out_dir=out_dir,
    )

    assert (out_dir / "plot_P1_NIR.png").is_file()
    assert (out_dir / "plot_P1_Red.png").is_file()
    assert (out_dir / "plot_P1_NDVI.png").is_file()


def test_export_plot_crops_handles_missing_mask(tmp_path):
    """A plot with no SAM2 mask still exports a plain (unblended) crop."""
    reflectance_dict = {"0001": _fake_reflectance()}
    best_per_plot = {
        "P2": {"capture_idx": "0001", "box": (8, 8, 22, 22), "mask": None,
               "is_yolo": False, "nadir_px": 5.0},
    }
    out_dir = tmp_path / "plot_crops"

    export_plot_crops(
        best_per_plot=best_per_plot,
        reflectance_dict=reflectance_dict,
        cfg=CFG,
        bands=["NIR"],
        vi_names=[],
        alpha=0.4,
        out_dir=out_dir,
    )

    assert (out_dir / "plot_P2_NIR.png").is_file()


def test_export_plot_crops_skips_unknown_vi(tmp_path, caplog):
    reflectance_dict = {"0001": _fake_reflectance()}
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:20, 10:20] = True
    best_per_plot = {
        "P3": {"capture_idx": "0001", "box": (8, 8, 22, 22), "mask": mask,
               "is_yolo": True, "nadir_px": 5.0},
    }
    out_dir = tmp_path / "plot_crops"

    export_plot_crops(
        best_per_plot=best_per_plot,
        reflectance_dict=reflectance_dict,
        cfg=CFG,
        bands=[],
        vi_names=["NOT_A_REAL_VI"],
        alpha=0.4,
        out_dir=out_dir,
    )

    assert not list(out_dir.glob("*.png"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
