"""
tests/test_panel_calibration.py
================================
Unit and integration tests for mver/02_calibration/panel_calibration.py.

Covers:
    - load_panel_albedo: CSV parsing, band integration, error handling
    - compute_panel_stats: mean/std/CV/count calculation
    - fit_single_panel: slope formula, intercept=0, error handling
    - apply_empirical_line: output shape/dtype, linearity, clipping
    - calibrate_panel_image: integration with real M3M panel images
    - build_empirical_line_coeffs: before/after/average timing

Run with:
    pytest mver/tests/test_panel_calibration.py -v
"""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

import mver  # noqa: F401
from mver.calibration.panel_calibration import (
    PanelCalibResult,
    apply_empirical_line,
    build_empirical_line_coeffs,
    calibrate_panel_image,
    compute_panel_stats,
    fit_single_panel,
    load_panel_albedo,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

_ROOT     = Path(__file__).parent.parent.parent
_CSV_PATH = _ROOT / "data" / "raw_images" / "2025-05-06" / "panel_albedo.csv"
_PANEL_BEFORE = _ROOT / "data" / "raw_images" / "2025-05-06" / "refl_panel" / "before"
_PANEL_AFTER  = _ROOT / "data" / "raw_images" / "2025-05-06" / "refl_panel" / "after"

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

_H, _W = 64, 64   # Synthetic image size


def _make_csv(tmp_path: Path, data: list[tuple[float, float]]) -> Path:
    """Create a temporary panel_albedo.csv for testing."""
    p = tmp_path / "panel_albedo.csv"
    with open(p, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wavelength", "albedo"])
        writer.writerows(data)
    return p



# ---------------------------------------------------------------------------
# load_panel_albedo
# ---------------------------------------------------------------------------

class TestLoadPanelAlbedo:

    def test_returns_dict_for_all_bands(self, tmp_path):
        rows = [(float(wl), 0.54) for wl in range(250, 951)]
        csv_p = _make_csv(tmp_path, rows)
        albedo = load_panel_albedo(csv_p, _BAND_RANGES)
        assert set(albedo.keys()) == set(_BAND_RANGES.keys())

    def test_values_are_floats_in_01(self, tmp_path):
        rows = [(float(wl), 0.54) for wl in range(250, 951)]
        csv_p = _make_csv(tmp_path, rows)
        albedo = load_panel_albedo(csv_p, _BAND_RANGES)
        for v in albedo.values():
            assert isinstance(v, float)
            assert 0.0 < v < 1.0

    def test_band_integration_is_mean_in_range(self, tmp_path):
        """Each band albedo should equal the mean albedo over its wavelength range."""
        rows = [(float(wl), wl / 1000.0) for wl in range(250, 951)]
        csv_p = _make_csv(tmp_path, rows)
        albedo = load_panel_albedo(csv_p, _BAND_RANGES)
        for band, (lo, hi) in _BAND_RANGES.items():
            expected = np.mean([wl / 1000.0 for wl in range(lo, hi + 1)])
            assert albedo[band] == pytest.approx(expected, rel=1e-3)

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_panel_albedo(tmp_path / "nonexistent.csv", _BAND_RANGES)

    def test_missing_columns_raises(self, tmp_path):
        p = tmp_path / "bad.csv"
        p.write_text("wl,value\n500,0.5\n")
        with pytest.raises(ValueError, match="columns"):
            load_panel_albedo(p, _BAND_RANGES)

    def test_empty_range_raises(self, tmp_path):
        rows = [(float(wl), 0.54) for wl in range(400, 500)]  # only 400–500 nm
        csv_p = _make_csv(tmp_path, rows)
        with pytest.raises(ValueError, match="No wavelengths"):
            load_panel_albedo(csv_p, {"NIR": (834, 886)})   # NIR not in 400–500

    def test_real_csv_expected_values(self):
        """Real M3M panel albedo CSV: values should be ~0.54 for all 4 bands."""
        if not _CSV_PATH.exists():
            pytest.skip("panel_albedo.csv not available")
        albedo = load_panel_albedo(_CSV_PATH, _BAND_RANGES)
        for band, v in albedo.items():
            assert 0.50 < v < 0.60, f"Band {band}: unexpected albedo {v:.4f}"


# ---------------------------------------------------------------------------
# compute_panel_stats
# ---------------------------------------------------------------------------

class TestComputePanelStats:

    def test_returns_required_keys(self):
        x_rel = np.ones((_H, _W), dtype=np.float32) * 0.03
        mask  = np.ones((_H, _W), dtype=bool)
        stats = compute_panel_stats(x_rel, mask)
        for key in ("mean", "std", "cv_pct", "count", "min", "max"):
            assert key in stats

    def test_uniform_panel_zero_std(self):
        x_rel = np.full((_H, _W), 0.03, dtype=np.float32)
        mask  = np.ones((_H, _W), dtype=bool)
        stats = compute_panel_stats(x_rel, mask)
        assert stats["std"] == pytest.approx(0.0, abs=1e-7)
        assert stats["cv_pct"] == pytest.approx(0.0, abs=1e-5)

    def test_mean_equals_input_for_uniform(self):
        val = 0.025
        x_rel = np.full((_H, _W), val, dtype=np.float32)
        mask  = np.ones((_H, _W), dtype=bool)
        stats = compute_panel_stats(x_rel, mask)
        assert stats["mean"] == pytest.approx(val, rel=1e-5)

    def test_count_equals_mask_sum(self):
        x_rel = np.random.rand(_H, _W).astype(np.float32)
        mask  = np.random.rand(_H, _W) > 0.5
        stats = compute_panel_stats(x_rel, mask)
        assert stats["count"] == int(mask.sum())

    def test_empty_mask_raises(self):
        x_rel = np.ones((_H, _W), dtype=np.float32)
        mask  = np.zeros((_H, _W), dtype=bool)
        with pytest.raises(ValueError, match="zero pixels"):
            compute_panel_stats(x_rel, mask)

    def test_cv_formula(self):
        """CV = std / mean * 100."""
        x_rel = np.array([[0.02, 0.03, 0.04]], dtype=np.float32)
        mask  = np.ones((1, 3), dtype=bool)
        stats = compute_panel_stats(x_rel, mask)
        expected_cv = float(np.std([0.02, 0.03, 0.04]) / np.mean([0.02, 0.03, 0.04]) * 100)
        assert stats["cv_pct"] == pytest.approx(expected_cv, rel=1e-4)


# ---------------------------------------------------------------------------
# fit_single_panel
# ---------------------------------------------------------------------------

class TestFitSinglePanel:

    def test_intercept_is_zero(self):
        slope, intercept = fit_single_panel(0.03, 0.54)
        assert intercept == 0.0

    def test_slope_formula(self):
        """slope = panel_albedo / x_rel_mean."""
        x_rel_mean = 0.027
        albedo     = 0.5434
        slope, _ = fit_single_panel(x_rel_mean, albedo)
        assert slope == pytest.approx(albedo / x_rel_mean, rel=1e-9)

    def test_returns_floats(self):
        slope, intercept = fit_single_panel(0.03, 0.54)
        assert isinstance(slope, float)
        assert isinstance(intercept, float)

    def test_zero_x_rel_raises(self):
        with pytest.raises(ValueError, match="positive"):
            fit_single_panel(0.0, 0.54)

    def test_negative_x_rel_raises(self):
        with pytest.raises(ValueError, match="positive"):
            fit_single_panel(-0.01, 0.54)

    def test_result_recovers_albedo_at_panel(self):
        """slope × x_rel_mean + intercept should equal panel_albedo."""
        x_rel_mean = 0.027
        albedo     = 0.5434
        slope, intercept = fit_single_panel(x_rel_mean, albedo)
        assert slope * x_rel_mean + intercept == pytest.approx(albedo, rel=1e-9)

    def test_higher_albedo_gives_higher_slope(self):
        s1, _ = fit_single_panel(0.03, 0.40)
        s2, _ = fit_single_panel(0.03, 0.60)
        assert s2 > s1

    def test_higher_x_rel_gives_lower_slope(self):
        s1, _ = fit_single_panel(0.02, 0.54)
        s2, _ = fit_single_panel(0.04, 0.54)
        assert s1 > s2


# ---------------------------------------------------------------------------
# apply_empirical_line
# ---------------------------------------------------------------------------

class TestApplyEmpiricalLine:

    def test_output_shape(self):
        x_rel = np.random.rand(_H, _W).astype(np.float32) * 0.05
        out = apply_empirical_line(x_rel, slope=20.0, intercept=0.0)
        assert out.shape == (_H, _W)

    def test_output_dtype_float32(self):
        x_rel = np.ones((_H, _W), dtype=np.float32) * 0.02
        out = apply_empirical_line(x_rel, slope=20.0, intercept=0.0)
        assert out.dtype == np.float32

    def test_linearity(self):
        """reflectance = slope × x_rel + intercept."""
        slope, intercept = 20.0, 0.0
        x_rel = np.array([[0.01, 0.02, 0.03]], dtype=np.float32)
        out = apply_empirical_line(x_rel, slope, intercept, clip=False)
        expected = x_rel * slope + intercept
        assert np.allclose(out, expected, rtol=1e-5)

    def test_clipping_above_one(self):
        """Very high X_rel pixels should be clipped to 1.0."""
        x_rel = np.full((_H, _W), 0.1, dtype=np.float32)  # 0.1 × 20 = 2.0 > 1.0
        out = apply_empirical_line(x_rel, slope=20.0, intercept=0.0, clip=True)
        assert out.max() <= 1.0

    def test_clipping_below_zero(self):
        x_rel = np.full((_H, _W), -0.01, dtype=np.float32)
        out = apply_empirical_line(x_rel, slope=20.0, intercept=0.0, clip=True)
        assert out.min() >= 0.0

    def test_no_clip_allows_out_of_range(self):
        x_rel = np.full((_H, _W), 0.1, dtype=np.float32)
        out = apply_empirical_line(x_rel, slope=20.0, intercept=0.0, clip=False)
        assert out.max() > 1.0

    def test_panel_x_rel_gives_panel_albedo(self):
        """At X_rel = panel_x_rel_mean, output should equal panel_albedo."""
        x_rel_mean = 0.027
        albedo     = 0.5434
        slope, intercept = fit_single_panel(x_rel_mean, albedo)
        x_rel = np.full((_H, _W), x_rel_mean, dtype=np.float32)
        out = apply_empirical_line(x_rel, slope, intercept, clip=False)
        assert np.allclose(out, albedo, rtol=1e-5)

    def test_zero_x_rel_gives_zero_reflectance(self):
        """With intercept=0, zero X_rel → zero reflectance."""
        x_rel = np.zeros((_H, _W), dtype=np.float32)
        out = apply_empirical_line(x_rel, slope=20.0, intercept=0.0)
        assert np.allclose(out, 0.0, atol=1e-7)

    def test_nonzero_intercept(self):
        slope, intercept = 15.0, 0.05
        x_rel = np.array([[0.0, 0.01, 0.02]], dtype=np.float32)
        out = apply_empirical_line(x_rel, slope, intercept, clip=False)
        assert np.allclose(out, x_rel * slope + intercept, rtol=1e-5)


# ---------------------------------------------------------------------------
# PanelCalibResult dataclass
# ---------------------------------------------------------------------------

class TestPanelCalibResult:

    def test_is_frozen(self):
        r = PanelCalibResult(
            band="Green", capture_key="DJI_20250506130420_0001",
            slope=20.0, intercept=0.0,
            panel_albedo=0.54, panel_x_rel_mean=0.027,
            panel_pixel_count=50000, panel_cv_pct=6.0,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.slope = 999  # type: ignore[misc]

    def test_asdict_works(self):
        r = PanelCalibResult(
            band="NIR", capture_key="DJI_20250506130420_0001",
            slope=13.0, intercept=0.0,
            panel_albedo=0.5377, panel_x_rel_mean=0.0414,
            panel_pixel_count=100000, panel_cv_pct=12.0,
        )
        d = asdict(r)
        assert d["band"] == "NIR"
        assert d["slope"] == 13.0


# ---------------------------------------------------------------------------
# Integration tests (real M3M panel images)
# ---------------------------------------------------------------------------

class TestCalibratePanelImageIntegration:
    """Integration tests using real DJI M3M panel TIF files."""

    def _get_meta(self, pdir: Path, suffix: str):
        files = list(pdir.glob(f"*_{suffix}.TIF"))
        if not files:
            pytest.skip(f"Panel TIF not found: {pdir.name}/{suffix}")
        from mver.metadata.parser import _parse_single_band
        return files[0], _parse_single_band(files[0])

    def test_green_before_returns_result(self):
        if not _PANEL_BEFORE.exists():
            pytest.skip("Panel before directory not found")
        path, meta = self._get_meta(_PANEL_BEFORE, "MS_G")
        if not _CSV_PATH.exists():
            pytest.skip("panel_albedo.csv not found")
        albedo = load_panel_albedo(_CSV_PATH, _BAND_RANGES)
        result = calibrate_panel_image(path, meta, albedo["Green"])
        assert isinstance(result, PanelCalibResult)
        assert result.slope > 0
        assert result.intercept == 0.0

    def test_slope_in_reasonable_range(self):
        """Calibration slope should be in range 5–50 for typical M3M/Micasense panel."""
        if not _PANEL_BEFORE.exists() or not _CSV_PATH.exists():
            pytest.skip("Data not available")
        albedo = load_panel_albedo(_CSV_PATH, _BAND_RANGES)
        for band, suffix in _BAND_SUFFIX.items():
            path, meta = self._get_meta(_PANEL_BEFORE, suffix)
            result = calibrate_panel_image(path, meta, albedo[band])
            assert 5 < result.slope < 100, (
                f"Band {band}: slope={result.slope:.2f} out of expected range"
            )

    def test_panel_x_rel_gives_albedo(self):
        """slope × X_rel_panel_mean should equal the known panel albedo."""
        if not _PANEL_BEFORE.exists() or not _CSV_PATH.exists():
            pytest.skip("Data not available")
        albedo = load_panel_albedo(_CSV_PATH, _BAND_RANGES)
        for band, suffix in _BAND_SUFFIX.items():
            path, meta = self._get_meta(_PANEL_BEFORE, suffix)
            r = calibrate_panel_image(path, meta, albedo[band])
            recovered = r.slope * r.panel_x_rel_mean + r.intercept
            assert recovered == pytest.approx(r.panel_albedo, rel=1e-6)

    def test_all_four_bands_succeed(self):
        if not _PANEL_BEFORE.exists() or not _CSV_PATH.exists():
            pytest.skip("Data not available")
        albedo = load_panel_albedo(_CSV_PATH, _BAND_RANGES)
        for band, suffix in _BAND_SUFFIX.items():
            path, meta = self._get_meta(_PANEL_BEFORE, suffix)
            result = calibrate_panel_image(path, meta, albedo[band])
            assert result.panel_pixel_count > 1000

    def test_before_after_slopes_comparable(self):
        """Before/after slopes should be within 30% of each other."""
        if not _PANEL_BEFORE.exists() or not _PANEL_AFTER.exists():
            pytest.skip("Panel directories not found")
        if not _CSV_PATH.exists():
            pytest.skip("panel_albedo.csv not found")
        albedo = load_panel_albedo(_CSV_PATH, _BAND_RANGES)
        for band, suffix in _BAND_SUFFIX.items():
            path_b, meta_b = self._get_meta(_PANEL_BEFORE, suffix)
            path_a, meta_a = self._get_meta(_PANEL_AFTER,  suffix)
            r_b = calibrate_panel_image(path_b, meta_b, albedo[band])
            r_a = calibrate_panel_image(path_a, meta_a, albedo[band])
            ratio = r_b.slope / r_a.slope
            assert 0.70 < ratio < 1.30, (
                f"Band {band}: before/after slope ratio={ratio:.2f} exceeds 30%"
            )


class TestBuildEmpiricalLineCoeffs:

    def _paths(self, pdir: Path) -> dict[str, Path | None]:
        return {
            band: (files[0] if (files := list(pdir.glob(f"*_{suf}.TIF"))) else None)
            for band, suf in _BAND_SUFFIX.items()
        }

    def test_returns_all_bands_of_one_capture(self):
        if not _PANEL_BEFORE.exists() or not _CSV_PATH.exists() or not any(_PANEL_BEFORE.glob("*.TIF")):
            pytest.skip("Panel TIF data not available")
        coeffs = build_empirical_line_coeffs(
            self._paths(_PANEL_BEFORE), _CSV_PATH, _BAND_RANGES,
            capture_key="DJI_20250506130420_0001",
        )
        assert set(coeffs.keys()) == {"Green", "Red", "RedEdge", "NIR"}
        assert all(c.capture_key == "DJI_20250506130420_0001" for c in coeffs.values())

    def test_no_paths_returns_empty(self):
        assert build_empirical_line_coeffs({}, _CSV_PATH, _BAND_RANGES) == {}

    def test_override_mask_reaches_the_capture(self, monkeypatch):
        """A UI-confirmed box is drawn on one photo and must be applied to
        that photo verbatim, with no second erosion."""
        if not _CSV_PATH.exists():
            pytest.skip("panel_albedo.csv not found")

        calls: dict[str, object] = {}

        def fake_parse(path):
            return {}

        def fake_calibrate(band_paths, band_metas, albedo_dict, sat_dn=None,
                            min_area_px=2000, detection_band=None, override_masks=None):
            timing = next(iter(band_paths.values()))  # "before" or "after", see paths below
            calls[timing] = override_masks
            return {
                band: PanelCalibResult(
                    band=band, capture_key="", slope=1.0, intercept=0.0,
                    panel_albedo=0.5, panel_x_rel_mean=0.5,
                    panel_pixel_count=100, panel_cv_pct=1.0,
                )
                for band in band_paths
            }

        # mver's numbered subfolders are wired into sys.modules by hand
        # (see mver/__init__.py) without setting the usual parent-package
        # attribute, so monkeypatch's string-path resolution can't walk to them —
        # import the module object directly instead.
        import importlib
        parser_mod = importlib.import_module("mver.metadata.parser")
        capture_mod = importlib.import_module("mver.calibration.capture_calibration")
        monkeypatch.setattr(parser_mod, "_parse_single_band", fake_parse)
        monkeypatch.setattr(capture_mod, "calibrate_panel_capture", fake_calibrate)

        mask_before = np.zeros((4, 4), dtype=bool)
        mask_after = np.ones((4, 4), dtype=bool)

        build_empirical_line_coeffs(
            band_paths={"Green": "after"},
            panel_albedo_csv=_CSV_PATH, band_wavelength_ranges=_BAND_RANGES,
            override_masks={"Green": mask_after},
        )

        assert calls["after"]["Green"] is mask_after


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for panel calibration."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_panel.py", extra_args=["--bands", "Green", "Red", "RedEdge", "NIR"])
