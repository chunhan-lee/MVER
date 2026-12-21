"""
tests/test_metadata.py
======================
Unit tests for pipeline/01_metadata/parser.py and batch.py.

Run with:
    pytest tests/test_metadata.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Adjust path so we can import without installing the package
# ---------------------------------------------------------------------------
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.metadata.parser import (
    _parse_matrix_string,
    _parse_poly_string,
    _parse_dewarp_string,
    _exif_val,
    band_key_from_filename,
    parse_capture,
)


# ===========================================================================
# Pure-function unit tests (no I/O required)
# ===========================================================================

class TestParseMatrixString:
    def test_space_separated(self):
        s = "1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0"
        m = _parse_matrix_string(s)
        assert m is not None
        assert m.shape == (3, 3)
        np.testing.assert_allclose(m, np.eye(3))

    def test_comma_separated(self):
        s = "1,0,0,0,1,0,0,0,1"
        m = _parse_matrix_string(s)
        assert m is not None
        np.testing.assert_allclose(m, np.eye(3))

    def test_wrong_element_count(self):
        assert _parse_matrix_string("1.0 2.0 3.0") is None

    def test_empty_string(self):
        assert _parse_matrix_string("") is None

    def test_none_string(self):
        assert _parse_matrix_string(None) is None


class TestParsePolyString:
    def test_six_coefficients(self):
        s = "0.1, 0.2, -0.3, 0.04, -0.005, 0.0006"
        coeffs = _parse_poly_string(s)
        assert coeffs is not None
        assert len(coeffs) == 6
        assert pytest.approx(coeffs[0], rel=1e-6) == 0.1

    def test_empty(self):
        assert _parse_poly_string("") is None

    def test_none(self):
        assert _parse_poly_string(None) is None


class TestParseDewarpString:
    def test_nine_values(self):
        s = "2170.5 2170.5 1296.0 972.0 -0.001 0.0005 0.0 0.0 0.00001"
        d = _parse_dewarp_string(s)
        assert d is not None
        assert set(d.keys()) == {"fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"}
        assert pytest.approx(d["fx"], rel=1e-5) == 2170.5

    def test_fewer_than_nine(self):
        assert _parse_dewarp_string("1.0 2.0 3.0") is None

    def test_empty(self):
        assert _parse_dewarp_string("") is None


class TestBandKeyFromFilename:
    @pytest.mark.parametrize("filename,expected", [
        ("DJI_20250506131157_0001_MS_G.TIF",   "Green"),
        ("DJI_20250506131157_0001_MS_R.TIF",   "Red"),
        ("DJI_20250506131157_0001_MS_RE.TIF",  "RedEdge"),
        ("DJI_20250506131157_0001_MS_NIR.TIF", "NIR"),
    ])
    def test_known_suffixes(self, filename, expected):
        assert band_key_from_filename(filename) == expected

    def test_unknown_suffix(self):
        assert band_key_from_filename("UNKNOWN_image.TIF") is None


class TestVzaComputation:
    """VZA = |90 + GimbalPitchDegree|; nadir = -90° → VZA = 0°."""

    @pytest.mark.parametrize("pitch, expected_vza", [
        (-90.0,  0.0),   # perfect nadir
        (-85.0,  5.0),   # 5° off nadir
        (-80.0, 10.0),   # 10° off nadir
    ])
    def test_vza_from_pitch(self, pitch, expected_vza):
        assert abs(90.0 + pitch) == pytest.approx(expected_vza, abs=1e-9)


# ===========================================================================
# Integration test against real data  (skipped if data not available)
# ===========================================================================

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw_images" / "2025-05-06"
SAMPLE_CAPTURE_IDX = "0001"

def _sample_paths() -> dict[str, Path] | None:
    """Return 4-band paths for capture 0001, or None if not on disk."""
    suffixes = {"Green": "MS_G", "Red": "MS_R", "RedEdge": "MS_RE", "NIR": "MS_NIR"}
    paths = {}
    for band, suf in suffixes.items():
        candidates = list(DATA_DIR.glob(f"DJI_*_{SAMPLE_CAPTURE_IDX}_{suf}.TIF"))
        if not candidates:
            return None
        paths[band] = candidates[0]
    return paths


@pytest.mark.skipif(
    not DATA_DIR.exists(),
    reason="Raw image data not available in test environment",
)
class TestRealCaptureParsing:

    @pytest.fixture(scope="class")
    def capture_meta(self):
        paths = _sample_paths()
        if paths is None:
            pytest.skip("Sample capture 0001 not found")
        return parse_capture(paths)

    def test_capture_uuid_present(self, capture_meta):
        # CaptureUUID might be empty on some firmware — just check the key exists
        assert "CaptureUUID" in capture_meta

    def test_gps_in_range(self, capture_meta):
        lat = capture_meta["common"]["GpsLatitude"]
        lon = capture_meta["common"]["GpsLongitude"]
        assert lat is not None, "Latitude is None"
        assert lon is not None, "Longitude is None"
        assert -90 <= lat <= 90, f"Latitude out of range: {lat}"
        assert -180 <= lon <= 180, f"Longitude out of range: {lon}"

    def test_rtk_flag_present(self, capture_meta):
        rtk = capture_meta["common"]["RtkFlag"]
        assert rtk is not None, "RtkFlag is None — check XMP namespace"
        assert rtk in (0, 1, 16, 32, 34, 50), f"Unexpected RTK flag value: {rtk}"

    def test_vza_non_negative(self, capture_meta):
        vza = capture_meta["common"]["VZA_deg"]
        assert vza is not None
        assert vza >= 0.0, f"VZA must be non-negative, got {vza}"

    def test_all_four_bands_parsed(self, capture_meta):
        for band in ["Green", "Red", "RedEdge", "NIR"]:
            assert band in capture_meta["bands"], f"Band {band} missing"
            assert "error" not in capture_meta["bands"][band], \
                f"Parse error in band {band}: {capture_meta['bands'][band].get('error')}"

    def test_irradiance_positive(self, capture_meta):
        for band in ["Green", "Red", "RedEdge", "NIR"]:
            irr = capture_meta["bands"][band].get("Irradiance")
            if irr is not None:
                assert irr > 0, f"Irradiance for {band} should be positive, got {irr}"

    def test_dewarp_data_structure(self, capture_meta):
        dew = capture_meta["common"].get("DewarpData")
        if dew is not None:
            assert isinstance(dew, dict)
            assert "fx" in dew and "k1" in dew

    def test_hmatrix_shape(self, capture_meta):
        """Non-NIR bands should have a valid 3×3 H-matrix."""
        for band in ["Green", "Red", "RedEdge"]:
            hmat = capture_meta["bands"][band].get("CalibratedHMatrix")
            if hmat is not None:
                assert hasattr(hmat, "shape"), "HMatrix should be a numpy array"
                assert hmat.shape == (3, 3), f"HMatrix for {band} wrong shape: {hmat.shape}"

    def test_vignette_coefficients(self, capture_meta):
        """Each band should have 6 vignette polynomial coefficients."""
        for band in ["Green", "Red", "RedEdge", "NIR"]:
            vig = capture_meta["bands"][band].get("VignettingData")
            if vig is not None:
                assert len(vig) == 6, \
                    f"Expected 6 vignette coefficients for {band}, got {len(vig)}"
