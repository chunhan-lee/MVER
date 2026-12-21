"""
pipeline/__init__.py
========================
The numbered subfolders (01_metadata, 02_calibration, …) cannot be imported
directly by Python because identifiers may not start with a digit.

This __init__.py loads them via importlib and exposes them under clean aliases:

    from pipeline import metadata, calibration, band_align, ...

or:

    import pipeline.metadata as metadata
"""

import importlib
import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).parent

_SUBMODULE_MAP = {
    "metadata":       "01_metadata",
    "calibration":    "02_calibration",
    "band_align":     "02_calibration/band_align",  # Step 2.3 (was 03_band_align)
    "geolocation":    "03_geolocation",              # Step 3 (was 04_geolocation)
    "plot_selection": "04_plot_selection",            # Step 4 (was 05_plot_selection)
    "plot_extraction":"05_plot_extraction",           # Step 5 (was 06_plot_extraction)
    "vi_calculation": "06_vi_calculation",            # Step 6 (was 07_vi_calculation)
    "qc":             "07_qc",                        # Step 7 (was 08_qc)
    "output":         "08_output",                    # Step 8 (was 09_output)
    "report":         "09_report",                    # Step 11.4 Quality Report
    # Step 5 ML path — YOLO-rotation v5 + SAM2 segmentation (numbered node)
    "ml_canopy":      "05_ml_canopy",                # plot extraction + VI via YOLO+SAM2
    # Deep-learning assets nested under the ML node
    "canopy_segment": "05_ml_canopy/canopy_segment", # YOLO/SAM2 models and training code
}


def _register_submodule(alias: str, folder_name: str) -> None:
    """Load numbered subfolder as a Python module under the clean alias."""
    pkg_name    = f"pipeline.{alias}"
    folder_path = _HERE / folder_name

    if pkg_name in sys.modules:
        return  # already loaded

    spec = importlib.util.spec_from_file_location(
        pkg_name,
        folder_path / "__init__.py",
        submodule_search_locations=[str(folder_path)],
    )
    if spec is None or spec.loader is None:
        return
    assert spec is not None  # narrowing for type checker

    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)   # type: ignore[attr-defined]

    # Also register individual sub-files so `from pipeline.metadata import parser` works
    for py_file in folder_path.glob("*.py"):
        if py_file.stem == "__init__":
            continue
        sub_name = f"{pkg_name}.{py_file.stem}"
        if sub_name not in sys.modules:
            sub_spec = importlib.util.spec_from_file_location(sub_name, py_file)
            if sub_spec and sub_spec.loader:
                assert sub_spec is not None  # narrowing for type checker
                sub_mod = importlib.util.module_from_spec(sub_spec)
                sys.modules[sub_name] = sub_mod
                sub_spec.loader.exec_module(sub_mod)  # type: ignore[attr-defined]


for _alias, _folder in _SUBMODULE_MAP.items():
    try:
        _register_submodule(_alias, _folder)
    except Exception:
        pass  # individual import errors surfaced at use-time
