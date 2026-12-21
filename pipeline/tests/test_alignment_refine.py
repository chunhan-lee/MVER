"""
tests/test_alignment_refine.py
===============================
Unit tests for centroid-scaling and CV-based polygon alignment refinement.

Test classes
------------
TestScalePolygonByCentroid   — polygon scaling around centroid
TestRefineProjectedPolygon   — CV-based alignment correction
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon, box

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.plot_extraction.extractor import scale_polygon_by_centroid
from pipeline.plot_extraction.alignment_refine import (
    refine_projected_polygon,
    correct_plot_boundary_from_ndvi,
    lock_polygon_to_canopy_from_ndvi,
    _long_axis_angle,
    _normalize_angle,
    _apply_rotation_translation,
)


# ====================================================================
# TestScalePolygonByCentroid
# ====================================================================


class TestScalePolygonByCentroid:
    """Test centroid-based polygon scaling."""

    def _make_polygon(
        self,
        center_e: float = 500000.0,
        center_n: float = 5400000.0,
        width: float = 1.5,
        height: float = 6.0,
    ) -> Polygon:
        return box(
            center_e - width / 2,
            center_n - height / 2,
            center_e + width / 2,
            center_n + height / 2,
        )

    def test_centroid_preserved(self):
        """Centroid should remain the same after scaling."""
        poly = self._make_polygon()
        scaled = scale_polygon_by_centroid(poly, factor=0.8)
        np.testing.assert_allclose(
            [scaled.centroid.x, scaled.centroid.y],
            [poly.centroid.x, poly.centroid.y],
            atol=1e-6,
        )

    def test_area_scaled_correctly(self):
        """Area should be 0.8^2 = 0.64 of original."""
        poly = self._make_polygon()
        scaled = scale_polygon_by_centroid(poly, factor=0.8)
        expected_area = poly.area * 0.8 ** 2
        np.testing.assert_allclose(scaled.area, expected_area, rtol=1e-6)

    def test_factor_one_returns_same(self):
        """Factor 1.0 should return the same polygon."""
        poly = self._make_polygon()
        scaled = scale_polygon_by_centroid(poly, factor=1.0)
        assert poly.equals(scaled)

    def test_factor_zero_returns_empty(self):
        """Factor 0.0 should return a degenerate polygon (zero area)."""
        poly = self._make_polygon()
        scaled = scale_polygon_by_centroid(poly, factor=0.0)
        assert scaled.area == 0.0

    def test_different_factors(self):
        """Various scaling factors should produce correct areas."""
        poly = self._make_polygon()
        for factor in [0.5, 0.6, 0.7, 0.8, 0.9]:
            scaled = scale_polygon_by_centroid(poly, factor=factor)
            expected = poly.area * factor ** 2
            np.testing.assert_allclose(scaled.area, expected, rtol=1e-6)

    def test_non_rectangular_polygon(self):
        """Should work with non-rectangular polygons."""
        coords = [(0, 0), (4, 0), (3, 3), (1, 4), (0, 0)]
        poly = Polygon(coords)
        scaled = scale_polygon_by_centroid(poly, factor=0.8)
        assert scaled.area == pytest.approx(poly.area * 0.64, rel=1e-6)
        np.testing.assert_allclose(
            [scaled.centroid.x, scaled.centroid.y],
            [poly.centroid.x, poly.centroid.y],
            atol=1e-6,
        )


# ====================================================================
# TestHelpers
# ====================================================================


class TestLongAxisAngle:
    """Test _long_axis_angle helper."""

    def test_horizontal_rectangle(self):
        """Horizontal rect: width > height → angle ≈ 0."""
        rect = ((50, 50), (100, 20), 0.0)
        angle = _long_axis_angle(rect)
        assert abs(angle) < 1.0

    def test_vertical_rectangle(self):
        """Vertical rect: height > width → angle ≈ 90 or -90."""
        rect = ((50, 50), (20, 100), 0.0)
        angle = _long_axis_angle(rect)
        assert abs(abs(angle) - 90.0) < 1.0 or abs(angle) < 1.0

    def test_square_returns_angle(self):
        """Square: width == height → returns base angle."""
        rect = ((50, 50), (50, 50), -30.0)
        angle = _long_axis_angle(rect)
        assert isinstance(angle, float)


class TestNormalizeAngle:
    """Test angle normalization to [-90, 90)."""

    def test_within_range(self):
        assert _normalize_angle(45.0) == pytest.approx(45.0)

    def test_positive_wrap(self):
        assert _normalize_angle(135.0) == pytest.approx(-45.0)

    def test_negative_wrap(self):
        assert _normalize_angle(-135.0) == pytest.approx(45.0)

    def test_edge_case_90(self):
        assert _normalize_angle(90.0) == pytest.approx(-90.0)


class TestApplyRotationTranslation:
    """Test affine correction helper."""

    def test_identity_transform(self):
        """Zero rotation and zero shift should return original."""
        pts = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
        center = np.array([30.0, 40.0])
        result = _apply_rotation_translation(pts, center, 0.0, 0.0, 0.0)
        np.testing.assert_allclose(result, pts, atol=1e-10)

    def test_pure_translation(self):
        """Apply only translation (no rotation)."""
        pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        center = np.array([5.0, 5.0])
        result = _apply_rotation_translation(pts, center, 0.0, 3.0, 4.0)
        expected = pts + np.array([3.0, 4.0])
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_90_degree_rotation(self):
        """90° rotation around (0,0) should swap axes."""
        pts = np.array([[1.0, 0.0]])
        center = np.array([0.0, 0.0])
        result = _apply_rotation_translation(pts, center, 90.0, 0.0, 0.0)
        np.testing.assert_allclose(result, [[0.0, 1.0]], atol=1e-10)

    def test_nan_vertices_preserved(self):
        """NaN vertices should remain NaN after transform."""
        pts = np.array([[1.0, 2.0], [np.nan, np.nan], [3.0, 4.0]])
        center = np.array([2.0, 3.0])
        result = _apply_rotation_translation(pts, center, 5.0, 1.0, 1.0)
        assert np.isnan(result[1]).all()
        assert np.isfinite(result[0]).all()
        assert np.isfinite(result[2]).all()


# ====================================================================
# TestRefineProjectedPolygon
# ====================================================================


class TestRefineProjectedPolygon:
    """Test CV-based polygon alignment refinement."""

    def _make_centered_vegetation(
        self,
        height: int = 200,
        width: int = 200,
        veg_r_min: int = 40,
        veg_r_max: int = 160,
        veg_c_min: int = 80,
        veg_c_max: int = 120,
        nir_val: float = 0.7,
        red_val: float = 0.2,
        soil_nir: float = 0.2,
        soil_red: float = 0.2,
    ) -> dict[str, np.ndarray]:
        """Create bands with a rectangular vegetation patch."""
        bands = {
            "Green": np.full((height, width), 0.2, dtype=np.float32),
            "Red": np.full((height, width), soil_red, dtype=np.float32),
            "RedEdge": np.full((height, width), 0.3, dtype=np.float32),
            "NIR": np.full((height, width), soil_nir, dtype=np.float32),
        }
        bands["NIR"][veg_r_min:veg_r_max, veg_c_min:veg_c_max] = nir_val
        bands["Red"][veg_r_min:veg_r_max, veg_c_min:veg_c_max] = red_val
        return bands

    def test_no_correction_when_aligned(self):
        """If polygon already matches vegetation, correction should be minimal."""
        bands = self._make_centered_vegetation()
        # Polygon that closely matches the vegetation patch
        polygon_px = np.array([
            [80.0, 40.0], [120.0, 40.0],
            [120.0, 160.0], [80.0, 160.0],
        ])

        corrected, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
        )

        assert meta["applied"]
        # Corrections should be very small
        assert abs(meta["rotation_deg"]) < 2.0
        assert abs(meta["shift_col"]) < 5.0
        assert abs(meta["shift_row"]) < 5.0

    def test_translation_correction(self):
        """Polygon offset from vegetation should be shifted toward it."""
        bands = self._make_centered_vegetation()
        # Polygon displaced to the right
        polygon_px = np.array([
            [90.0, 40.0], [130.0, 40.0],
            [130.0, 160.0], [90.0, 160.0],
        ])

        corrected, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
        )

        assert meta["applied"]
        # Should shift leftward (negative col shift)
        assert meta["shift_col"] < 0

    def test_missing_bands_returns_unchanged(self):
        """Without NIR/Red, should return original polygon."""
        bands = {
            "Green": np.full((100, 100), 0.3, dtype=np.float32),
        }
        polygon_px = np.array([
            [20.0, 20.0], [80.0, 20.0],
            [80.0, 80.0], [20.0, 80.0],
        ])

        corrected, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
        )

        assert not meta["applied"]
        assert "NIR/Red" in meta["reason"]
        np.testing.assert_array_equal(corrected, polygon_px)

    def test_too_few_vertices_returns_unchanged(self):
        """Fewer than 3 valid vertices should skip refinement."""
        bands = self._make_centered_vegetation()
        polygon_px = np.array([
            [50.0, 50.0],
            [np.nan, np.nan],
        ])

        corrected, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
        )

        assert not meta["applied"]
        assert "fewer than 3" in meta["reason"]

    def test_no_vegetation_returns_unchanged(self):
        """All-soil image should return original polygon."""
        bands = {
            "Green": np.full((100, 100), 0.2, dtype=np.float32),
            "Red": np.full((100, 100), 0.3, dtype=np.float32),
            "RedEdge": np.full((100, 100), 0.3, dtype=np.float32),
            "NIR": np.full((100, 100), 0.3, dtype=np.float32),
        }
        # NDVI = (0.3 - 0.3)/(0.3 + 0.3) = 0.0 → no vegetation
        polygon_px = np.array([
            [20.0, 20.0], [80.0, 20.0],
            [80.0, 80.0], [20.0, 80.0],
        ])

        corrected, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
        )

        assert not meta["applied"]
        assert "no vegetation" in meta["reason"] or "no suitable" in meta["reason"]

    def test_max_rotation_clamped(self):
        """Rotation correction should be clamped to max_rotation_deg."""
        bands = self._make_centered_vegetation()
        polygon_px = np.array([
            [80.0, 40.0], [120.0, 40.0],
            [120.0, 160.0], [80.0, 160.0],
        ])

        _, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            max_rotation_deg=1.0,
        )

        if meta["applied"]:
            assert abs(meta["rotation_deg"]) <= 1.0 + 1e-6

    def test_max_shift_clamped(self):
        """Translation should be clamped to max_shift_px."""
        bands = self._make_centered_vegetation()
        polygon_px = np.array([
            [90.0, 40.0], [130.0, 40.0],
            [130.0, 160.0], [90.0, 160.0],
        ])

        _, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            max_shift_px=3.0,
        )

        if meta["applied"]:
            shift = np.sqrt(meta["shift_col"] ** 2 + meta["shift_row"] ** 2)
            assert shift <= 3.0 + 1e-6

    def test_meta_keys(self):
        """Returned metadata should have all expected keys."""
        bands = self._make_centered_vegetation()
        polygon_px = np.array([
            [80.0, 40.0], [120.0, 40.0],
            [120.0, 160.0], [80.0, 160.0],
        ])

        _, meta = refine_projected_polygon(
            reflectance_bands=bands,
            polygon_px=polygon_px,
        )

        for key in ("rotation_deg", "shift_col", "shift_row", "applied", "reason"):
            assert key in meta


class TestCorrectPlotBoundaryFromNDVI:
    """Test NDVI-based 4-corner boundary correction with inward inset."""

    def _make_vegetation_patch(self) -> dict[str, np.ndarray]:
        bands = {
            "Green": np.full((200, 200), 0.2, dtype=np.float32),
            "Red": np.full((200, 200), 0.2, dtype=np.float32),
            "RedEdge": np.full((200, 200), 0.3, dtype=np.float32),
            "NIR": np.full((200, 200), 0.2, dtype=np.float32),
        }
        bands["NIR"][50:150, 80:140] = 0.7
        bands["Red"][50:150, 80:140] = 0.2
        return bands

    def test_boundary_correction_returns_four_corners(self):
        bands = self._make_vegetation_patch()
        polygon_px = np.array([
            [70.0, 40.0], [150.0, 40.0], [150.0, 170.0], [70.0, 170.0],
        ])

        corrected, meta = correct_plot_boundary_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )

        assert meta["applied"]
        assert corrected.shape == (4, 2)

    def test_inset_reduces_boundary_size(self):
        bands = self._make_vegetation_patch()
        polygon_px = np.array([
            [70.0, 40.0], [150.0, 40.0], [150.0, 170.0], [70.0, 170.0],
        ])

        corrected_no_inset, _ = correct_plot_boundary_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )
        corrected_with_inset, meta = correct_plot_boundary_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.25,
        )

        area_no_inset = Polygon(corrected_no_inset).area
        area_inset = Polygon(corrected_with_inset).area
        assert area_inset < area_no_inset
        assert meta["inset_applied"]

    def test_correction_does_not_expand_plot_area(self):
        """Boundary correction should not inflate polygon area."""
        bands = {
            "Green": np.full((220, 220), 0.2, dtype=np.float32),
            "Red": np.full((220, 220), 0.2, dtype=np.float32),
            "RedEdge": np.full((220, 220), 0.3, dtype=np.float32),
            "NIR": np.full((220, 220), 0.2, dtype=np.float32),
        }
        # Very large vegetation patch around the target plot (can over-expand if buggy)
        bands["NIR"][20:200, 20:200] = 0.7
        bands["Red"][20:200, 20:200] = 0.2

        polygon_px = np.array([
            [90.0, 80.0], [130.0, 80.0], [130.0, 150.0], [90.0, 150.0],
        ])

        corrected, meta = correct_plot_boundary_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )

        area_orig = Polygon(polygon_px).area
        area_corr = Polygon(corrected).area
        assert meta["applied"]
        assert area_corr <= area_orig * 1.05

    def test_shift_is_clamped_for_far_contour(self):
        """Shift from NDVI contour should be limited to small adjustment."""
        bands = {
            "Green": np.full((240, 240), 0.2, dtype=np.float32),
            "Red": np.full((240, 240), 0.2, dtype=np.float32),
            "RedEdge": np.full((240, 240), 0.3, dtype=np.float32),
            "NIR": np.full((240, 240), 0.2, dtype=np.float32),
        }
        # Vegetation far from projected plot center
        bands["NIR"][30:110, 150:230] = 0.7
        bands["Red"][30:110, 150:230] = 0.2

        polygon_px = np.array([
            [40.0, 150.0], [90.0, 150.0], [90.0, 210.0], [40.0, 210.0],
        ])

        _corrected, meta = correct_plot_boundary_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
            max_shift_px=8.0,
        )

        shift = np.hypot(meta["shift_col"], meta["shift_row"])
        assert shift <= 8.0 + 1e-6


class TestLockPolygonToCanopyFromNDVI:
    """Test aggressive NDVI canopy-lock correction."""

    def _make_two_patch_scene(self) -> dict[str, np.ndarray]:
        bands = {
            "Green": np.full((220, 240), 0.2, dtype=np.float32),
            "Red": np.full((220, 240), 0.2, dtype=np.float32),
            "RedEdge": np.full((220, 240), 0.3, dtype=np.float32),
            "NIR": np.full((220, 240), 0.2, dtype=np.float32),
        }
        # Target canopy near projected polygon
        bands["NIR"][60:150, 95:145] = 0.7
        bands["Red"][60:150, 95:145] = 0.2
        # Distractor canopy elsewhere (larger)
        bands["NIR"][20:120, 170:230] = 0.7
        bands["Red"][20:120, 170:230] = 0.2
        return bands

    def test_lock_selects_nearby_target_canopy(self):
        bands = self._make_two_patch_scene()
        polygon_px = np.array([
            [88.0, 56.0], [152.0, 56.0], [152.0, 156.0], [88.0, 156.0],
        ])

        corrected, meta = lock_polygon_to_canopy_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )

        assert meta["applied"]
        assert corrected.shape[0] >= 3
        corrected_poly = Polygon(corrected)
        assert corrected_poly.is_valid

        # Target patch center at (120, 105)
        cx, cy = corrected_poly.centroid.x, corrected_poly.centroid.y
        assert abs(cx - 120.0) < 20.0
        assert abs(cy - 105.0) < 20.0
        assert meta["selected_overlap_ratio"] > 0.2

    def test_lock_inset_reduces_area(self):
        bands = self._make_two_patch_scene()
        polygon_px = np.array([
            [88.0, 56.0], [152.0, 56.0], [152.0, 156.0], [88.0, 156.0],
        ])

        corrected_no_inset, _ = lock_polygon_to_canopy_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )
        corrected_with_inset, meta = lock_polygon_to_canopy_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.25,
        )

        area_no_inset = Polygon(corrected_no_inset).area
        area_with_inset = Polygon(corrected_with_inset).area
        assert area_with_inset < area_no_inset
        assert meta["applied"]

    def test_lock_rejects_oversized_connected_contour(self):
        """Should reject giant connected vegetation contour to avoid huge boxes."""
        bands = {
            "Green": np.full((260, 260), 0.2, dtype=np.float32),
            "Red": np.full((260, 260), 0.2, dtype=np.float32),
            "RedEdge": np.full((260, 260), 0.3, dtype=np.float32),
            "NIR": np.full((260, 260), 0.7, dtype=np.float32),
        }
        # Whole image is vegetation -> one giant contour.
        polygon_px = np.array([
            [110.0, 90.0], [150.0, 90.0], [150.0, 170.0], [110.0, 170.0],
        ])

        corrected, meta = lock_polygon_to_canopy_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )

        assert not meta["applied"]
        assert meta["rejected"]
        assert (
            "too large" in meta["reason"]
            or "similarity" in meta["reason"]
            or "contrast" in meta["reason"]
        )
        np.testing.assert_allclose(corrected, polygon_px)

    def test_small_canopy_can_fail_lock_but_pass_boundary(self):
        """Lock uses stricter area prior; boundary correction can still apply."""
        bands = {
            "Green": np.full((220, 220), 0.2, dtype=np.float32),
            "Red": np.full((220, 220), 0.2, dtype=np.float32),
            "RedEdge": np.full((220, 220), 0.3, dtype=np.float32),
            "NIR": np.full((220, 220), 0.2, dtype=np.float32),
        }
        # Small canopy patch: area ratio ~0.14 relative to projected polygon.
        bands["NIR"][100:140, 100:135] = 0.7
        bands["Red"][100:140, 100:135] = 0.2

        polygon_px = np.array([
            [70.0, 70.0], [150.0, 70.0], [150.0, 170.0], [70.0, 170.0],
        ])

        _lock_corr, lock_meta = lock_polygon_to_canopy_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )
        _boundary_corr, boundary_meta = correct_plot_boundary_from_ndvi(
            reflectance_bands=bands,
            polygon_px=polygon_px,
            polygon_area_m2=8.0,
            inset_distance_m=0.0,
        )

        assert not lock_meta["applied"]
        assert boundary_meta["applied"]
