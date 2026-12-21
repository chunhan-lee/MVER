"""
tests/test_capture_calibration.py
==================================
Unit and integration tests for per-capture panel calibration
(pipeline/02_calibration/capture_calibration.py).

Covers:
    - calibrate_panel_capture: per-capture calibration with Green-band detection
    - Integration with band alignment and panel detection

Run with:
    pytest pipeline/tests/test_capture_calibration.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pipeline  # noqa: F401
from pipeline.calibration.capture_calibration import calibrate_panel_capture
from pipeline.calibration.panel_calibration import (
    PanelCalibResult,
    load_panel_albedo,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).parent.parent.parent
_CSV_PATH = _ROOT / "data" / "raw_images" / "2025-05-06" / "panel_albedo.csv"
_PANEL_BEFORE = _ROOT / "data" / "raw_images" / "2025-05-06" / "refl_panel" / "before"
_PANEL_AFTER = _ROOT / "data" / "raw_images" / "2025-05-06" / "refl_panel" / "after"

_BAND_RANGES = {
    "Green":   (548, 572),
    "Red":     (634, 666),
    "RedEdge": (714, 746),
    "NIR":     (834, 886),
}
_BAND_SUFFIX = {
    "Green":   "MS_G",
    "Red":     "MS_R",
    "RedEdge": "MS_RE",
    "NIR":     "MS_NIR",
}


def _get_capture_paths(pdir: Path) -> dict[str, Path]:
    """Get band paths for a single panel capture directory."""
    paths: dict[str, Path] = {}
    for band, suffix in _BAND_SUFFIX.items():
        files = list(pdir.glob(f"*_{suffix}.TIF"))
        if files:
            paths[band] = files[0]
    return paths


def _get_capture_metas(paths: dict[str, Path]) -> dict[str, dict]:
    """Parse metadata for each band in a capture."""
    from pipeline.metadata.parser import _parse_single_band
    return {band: _parse_single_band(path) for band, path in paths.items()}


# ---------------------------------------------------------------------------
# calibrate_panel_capture — unit tests
# ---------------------------------------------------------------------------

class TestCalibratePanelCapture:

    def test_missing_detection_band_raises(self):
        """Should raise ValueError if detection band is not in band_paths."""
        with pytest.raises(ValueError, match="Detection band"):
            calibrate_panel_capture(
                band_paths={"Red": Path("fake.tif")},
                band_metas={"Red": {}},
                albedo_dict={"Red": 0.54},
                detection_band="Green",  # not in band_paths
            )

    def test_auto_selects_best_contrast_band(self):
        """With detection_band=None (default), the function signature accepts it."""
        from pipeline.calibration.capture_calibration import (
            _select_best_detection_band,
        )
        # Synthetic images: Green saturated, Red has good contrast
        rng = np.random.RandomState(42)
        green = np.full((100, 100), 65520, dtype=np.uint16)  # all saturated
        red = rng.randint(10000, 50000, size=(100, 100)).astype(np.uint16)
        nir = rng.randint(20000, 40000, size=(100, 100)).astype(np.uint16)

        best = _select_best_detection_band(
            {"Green": green, "Red": red, "NIR": nir},
        )
        # Red has the widest dynamic range and no saturation
        assert best == "Red"


# ---------------------------------------------------------------------------
# Integration tests (real M3M panel images)
# ---------------------------------------------------------------------------

class TestCalibratePanelCaptureIntegration:
    """Integration tests using real DJI M3M panel TIF files."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_data(self):
        if not _PANEL_BEFORE.exists() or not _CSV_PATH.exists():
            pytest.skip("Panel data not available")

    @pytest.fixture
    def before_paths(self) -> dict[str, Path]:
        paths = _get_capture_paths(_PANEL_BEFORE)
        if len(paths) < 4:
            pytest.skip("Not all 4 bands found in before panel dir")
        return paths

    @pytest.fixture
    def before_metas(self, before_paths) -> dict[str, dict]:
        return _get_capture_metas(before_paths)

    @pytest.fixture
    def albedo_dict(self) -> dict[str, float]:
        return load_panel_albedo(_CSV_PATH, _BAND_RANGES)

    def test_returns_all_four_bands(self, before_paths, before_metas, albedo_dict):
        """Should return calibration results for all 4 bands."""
        results = calibrate_panel_capture(
            band_paths=before_paths,
            band_metas=before_metas,
            albedo_dict=albedo_dict,
        )
        assert set(results.keys()) == {"Green", "Red", "RedEdge", "NIR"}

    def test_results_are_panel_calib_result(self, before_paths, before_metas, albedo_dict):
        results = calibrate_panel_capture(
            band_paths=before_paths,
            band_metas=before_metas,
            albedo_dict=albedo_dict,
        )
        for band, r in results.items():
            assert isinstance(r, PanelCalibResult)

    def test_slopes_positive(self, before_paths, before_metas, albedo_dict):
        results = calibrate_panel_capture(
            band_paths=before_paths,
            band_metas=before_metas,
            albedo_dict=albedo_dict,
        )
        for band, r in results.items():
            assert r.slope > 0, f"Band {band}: slope should be positive"

    def test_slopes_in_reasonable_range(self, before_paths, before_metas, albedo_dict):
        """Calibration slopes should be in range 5–100 for typical M3M panel."""
        results = calibrate_panel_capture(
            band_paths=before_paths,
            band_metas=before_metas,
            albedo_dict=albedo_dict,
        )
        for band, r in results.items():
            assert 5 < r.slope < 100, (
                f"Band {band}: slope={r.slope:.2f} out of expected range"
            )

    def test_intercepts_zero(self, before_paths, before_metas, albedo_dict):
        results = calibrate_panel_capture(
            band_paths=before_paths,
            band_metas=before_metas,
            albedo_dict=albedo_dict,
        )
        for band, r in results.items():
            assert r.intercept == 0.0

    def test_albedo_recovery(self, before_paths, before_metas, albedo_dict):
        """slope x X_rel_panel_mean should equal the known panel albedo."""
        results = calibrate_panel_capture(
            band_paths=before_paths,
            band_metas=before_metas,
            albedo_dict=albedo_dict,
        )
        for band, r in results.items():
            recovered = r.slope * r.panel_x_rel_mean + r.intercept
            assert recovered == pytest.approx(r.panel_albedo, rel=1e-6), (
                f"Band {band}: recovered albedo {recovered:.4f} != "
                f"expected {r.panel_albedo:.4f}"
            )

    def test_panel_pixel_count_reasonable(self, before_paths, before_metas, albedo_dict):
        """All bands should share similar pixel counts (from shared mask)."""
        results = calibrate_panel_capture(
            band_paths=before_paths,
            band_metas=before_metas,
            albedo_dict=albedo_dict,
        )
        counts = [r.panel_pixel_count for r in results.values()]
        assert all(c > 1000 for c in counts), (
            f"Some bands have too few panel pixels: {counts}"
        )
        # Shared mask → pixel counts should be very similar (within 20%)
        min_c, max_c = min(counts), max(counts)
        assert min_c / max_c > 0.80, (
            f"Panel pixel counts vary too much: min={min_c}, max={max_c}"
        )

    def test_before_after_comparison(self, albedo_dict):
        """Per-capture results for before and after should be comparable."""
        if not _PANEL_AFTER.exists():
            pytest.skip("After panel dir not found")

        bp = _get_capture_paths(_PANEL_BEFORE)
        ap = _get_capture_paths(_PANEL_AFTER)
        if len(bp) < 4 or len(ap) < 4:
            pytest.skip("Not all bands found")

        bm = _get_capture_metas(bp)
        am = _get_capture_metas(ap)

        r_before = calibrate_panel_capture(bp, bm, albedo_dict)
        r_after = calibrate_panel_capture(ap, am, albedo_dict)

        for band in r_before:
            if band in r_after:
                ratio = r_before[band].slope / r_after[band].slope
                assert 0.70 < ratio < 1.30, (
                    f"Band {band}: before/after slope ratio={ratio:.2f} exceeds 30%"
                )
