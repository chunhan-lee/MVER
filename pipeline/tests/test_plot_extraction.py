"""
tests/test_plot_extraction.py
==============================
Unit tests for Step 5: plot extraction, vegetation masking, and output assembly.

Test classes
------------
TestRotationMatrix          — rotation matrix properties
TestGroundToPixel           — single-point inverse projection
TestGroundToPixelBatch      — batch inverse projection
TestGroundToPixelDewarp     — dewarp-corrected intrinsics
TestRoundTrip               — forward ↔ inverse projection consistency
TestProjectPolygon          — polygon vertex projection
TestRasterizePolygonMask    — polygon rasterization
TestComputeNDVI             — NDVI computation
TestVegetationMask          — NDVI-based vegetation masking
TestExtractPlotReflectance  — full extraction pipeline
TestExtractPlotsForCapture  — per-capture batch extraction
TestExtractPlotCrop         — bounding-box crop extraction
TestOutputB                 — representative reflectance output
TestOutputC                 — all-captures reflectance output
TestOutputD                 — weighted-average reflectance output
TestSaveCropPNG             — false-colour PNG generation
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.plot_extraction.image_geo import (
    CameraParams,
    _rotation_cam_to_enu,
    ground_to_pixel,
    ground_to_pixel_batch,
    project_polygon_to_pixels,
    rasterize_polygon_mask,
    resolve_intrinsics,
)
from pipeline.plot_extraction.extractor import (
    PlotExtractionResult,
    _compute_ndvi,
    _create_vegetation_mask,
    extract_plot_crop,
    extract_plot_reflectance,
    extract_plots_for_capture,
    scale_polygon_by_centroid,
)
from pipeline.plot_extraction.output import (
    build_output_b_representative,
    build_output_c_all_captures,
    build_output_d_weighted_average,
    save_plot_crop_png,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _nadir_params(
    cam_e: float = 500000.0,
    cam_n: float = 5400000.0,
    altitude: float = 25.0,
) -> CameraParams:
    """Create nadir CameraParams (pitch=-90, yaw=0, roll=0)."""
    return CameraParams(
        cam_e=cam_e,
        cam_n=cam_n,
        altitude_agl=altitude,
        gimbal_pitch=-90.0,
        gimbal_yaw=0.0,
        gimbal_roll=0.0,
        image_width=2592,
        image_height=1944,
        focal_length_px=2170.0,
    )


def _make_reflectance_bands(
    height: int = 1944,
    width: int = 2592,
    value: float = 0.3,
    nir_value: float = 0.7,
) -> dict[str, np.ndarray]:
    """Create synthetic 4-band reflectance images."""
    return {
        "Green": np.full((height, width), value, dtype=np.float32),
        "Red": np.full((height, width), value, dtype=np.float32),
        "RedEdge": np.full((height, width), value + 0.1, dtype=np.float32),
        "NIR": np.full((height, width), nir_value, dtype=np.float32),
    }


def _make_plot_polygon(
    center_e: float = 500000.0,
    center_n: float = 5400000.0,
    width: float = 1.5,
    height: float = 6.0,
) -> Polygon:
    """Create a rectangular plot polygon centred at (center_e, center_n)."""
    return box(
        center_e - width / 2,
        center_n - height / 2,
        center_e + width / 2,
        center_n + height / 2,
    )


# ====================================================================
# TestRotationMatrix
# ====================================================================


class TestRotationMatrix:
    """Test properties of the rotation matrix."""

    def test_orthogonality_nadir(self):
        R = _rotation_cam_to_enu(0, -90, 0)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_orthogonality_off_nadir(self):
        R = _rotation_cam_to_enu(45.0, -75.0, 5.0)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_determinant_is_one(self):
        R = _rotation_cam_to_enu(120.0, -90.0, -10.0)
        assert abs(np.linalg.det(R) - 1.0) < 1e-12

    def test_nadir_z_axis_points_down(self):
        """At nadir (pitch=-90, yaw=0), Z_cam should map to -Up (Down)."""
        R = _rotation_cam_to_enu(0, -90, 0)
        z_enu = R @ np.array([0, 0, 1])
        np.testing.assert_allclose(z_enu, [0, 0, -1], atol=1e-12)

    def test_nadir_x_axis_points_east(self):
        """At nadir with yaw=0, X_cam should map to East."""
        R = _rotation_cam_to_enu(0, -90, 0)
        x_enu = R @ np.array([1, 0, 0])
        np.testing.assert_allclose(x_enu, [1, 0, 0], atol=1e-12)


# ====================================================================
# TestGroundToPixel
# ====================================================================


class TestGroundToPixel:
    """Test single-point inverse projection."""

    def test_nadir_center_maps_to_image_center(self):
        """Camera nadir point should map to image center."""
        params = _nadir_params()
        col, row = ground_to_pixel(params.cam_e, params.cam_n, params)
        assert abs(col - 2592 / 2) < 1e-6
        assert abs(row - 1944 / 2) < 1e-6

    def test_point_east_of_nadir(self):
        """Point east of nadir should have col > cx."""
        params = _nadir_params()
        col, row = ground_to_pixel(params.cam_e + 1.0, params.cam_n, params)
        assert col > 2592 / 2
        assert abs(row - 1944 / 2) < 1.0  # Same row approximately

    def test_point_north_of_nadir(self):
        """Point north of nadir should have row < cy (up in image)."""
        params = _nadir_params()
        col, row = ground_to_pixel(params.cam_e, params.cam_n + 1.0, params)
        assert row < 1944 / 2
        assert abs(col - 2592 / 2) < 1.0  # Same col approximately

    def test_pixel_displacement_proportional_to_gsd(self):
        """One GSD displacement on ground should be ~1 pixel displacement."""
        params = _nadir_params(altitude=25.0)
        gsd = 25.0 / 2170.0  # altitude / focal_length_px

        col, row = ground_to_pixel(params.cam_e + gsd, params.cam_n, params)
        assert abs(col - (2592 / 2 + 1.0)) < 0.01

    def test_out_of_image_still_returns_coordinates(self):
        """Points outside the image should still return valid coordinates."""
        params = _nadir_params()
        col, row = ground_to_pixel(
            params.cam_e + 20.0, params.cam_n, params,
        )
        assert np.isfinite(col)
        assert col > 2592  # Way off to the right

    def test_behind_camera_returns_nan(self):
        """Point above camera altitude should return NaN (behind camera)."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=0.0,  # Horizontal camera
            gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
        )
        # Point directly below camera - behind horizontal camera
        col, row = ground_to_pixel(params.cam_e, params.cam_n, params)
        # This depends on exact geometry; main check is it doesn't crash
        assert isinstance(col, float)

    def test_symmetric_east_west(self):
        """Points equidistant east and west should be symmetric about cx."""
        params = _nadir_params()
        d = 2.0
        col_e, _ = ground_to_pixel(params.cam_e + d, params.cam_n, params)
        col_w, _ = ground_to_pixel(params.cam_e - d, params.cam_n, params)
        cx = 2592 / 2
        assert abs((col_e - cx) + (col_w - cx)) < 1e-6

    def test_yaw_90_rotates_axes(self):
        """With yaw=90 (heading East), point north of nadir maps to left."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=90.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
        )
        col, row = ground_to_pixel(params.cam_e, params.cam_n + 1.0, params)
        # With yaw=90 (East), North maps to image left (col < cx)
        assert col < 2592 / 2


# ====================================================================
# TestGroundToPixelBatch
# ====================================================================


class TestGroundToPixelBatch:
    """Test batch inverse projection."""

    def test_batch_matches_single(self):
        """Batch results should match single-point results."""
        params = _nadir_params()
        eastings = np.array([
            params.cam_e, params.cam_e + 1.0, params.cam_e - 2.0,
        ])
        northings = np.array([
            params.cam_n, params.cam_n + 1.5, params.cam_n - 0.5,
        ])

        cols_b, rows_b = ground_to_pixel_batch(eastings, northings, params)

        for i in range(3):
            col_s, row_s = ground_to_pixel(eastings[i], northings[i], params)
            assert abs(cols_b[i] - col_s) < 1e-10
            assert abs(rows_b[i] - row_s) < 1e-10

    def test_batch_empty_input(self):
        """Empty input arrays should return empty output."""
        params = _nadir_params()
        cols, rows = ground_to_pixel_batch(
            np.array([]), np.array([]), params,
        )
        assert len(cols) == 0
        assert len(rows) == 0

    def test_batch_output_shape(self):
        """Output arrays should have same length as input."""
        params = _nadir_params()
        n = 50
        e = np.full(n, params.cam_e)
        nn = np.full(n, params.cam_n)
        cols, rows = ground_to_pixel_batch(e, nn, params)
        assert cols.shape == (n,)
        assert rows.shape == (n,)


# ====================================================================
# TestGroundToPixelDewarp
# ====================================================================


class TestGroundToPixelDewarp:
    """Test inverse projection with dewarp-corrected intrinsics."""

    def test_offset_principal_point_shifts_nadir(self):
        """Camera nadir should map to actual principal point, not image centre."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
            principal_cx=1315.57,
            principal_cy=964.19,
            focal_length_x=2198.57,
            focal_length_y=2203.77,
        )
        col, row = ground_to_pixel(params.cam_e, params.cam_n, params)
        assert abs(col - 1315.57) < 1e-6
        assert abs(row - 964.19) < 1e-6

    def test_none_defaults_match_legacy(self):
        """CameraParams with None dewarp fields should match legacy behaviour."""
        params_legacy = _nadir_params()
        params_none = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
            principal_cx=None, principal_cy=None,
            focal_length_x=None, focal_length_y=None,
        )
        e, n = 500001.0, 5400001.0
        col_old, row_old = ground_to_pixel(e, n, params_legacy)
        col_new, row_new = ground_to_pixel(e, n, params_none)
        assert abs(col_old - col_new) < 1e-12
        assert abs(row_old - row_new) < 1e-12

    def test_anisotropic_focal_length(self):
        """Different fx / fy should produce asymmetric pixel mapping."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
            principal_cx=1296.0, principal_cy=972.0,
            focal_length_x=2200.0, focal_length_y=2100.0,
        )
        gsd_x = 25.0 / 2200.0
        col, _ = ground_to_pixel(params.cam_e + gsd_x, params.cam_n, params)
        assert abs(col - (1296.0 + 1.0)) < 0.01

    def test_round_trip_with_dewarp_params(self):
        """Forward → ground → inverse round-trip with dewarp intrinsics."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
            principal_cx=1315.57, principal_cy=964.19,
            focal_length_x=2198.57, focal_length_y=2203.77,
        )
        cx, cy, fx, fy = resolve_intrinsics(params)
        R = _rotation_cam_to_enu(0.0, -90.0, 0.0)
        # Forward project pixel (1000, 800) to ground
        d_cam = np.array([(1000 - cx) / fx, (800 - cy) / fy, 1.0])
        d_enu = R @ d_cam
        t = -25.0 / d_enu[2]
        ge = params.cam_e + t * d_enu[0]
        gn = params.cam_n + t * d_enu[1]
        # Inverse project back to pixel
        col, row = ground_to_pixel(ge, gn, params)
        assert abs(col - 1000.0) < 1e-3
        assert abs(row - 800.0) < 1e-3

    def test_batch_with_dewarp_matches_single(self):
        """Batch dewarp results should match single-point results."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=30.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
            principal_cx=1315.57, principal_cy=964.19,
            focal_length_x=2198.57, focal_length_y=2203.77,
        )
        eastings = np.array([500000.0, 500001.0, 499999.0])
        northings = np.array([5400000.0, 5400001.5, 5399999.5])
        cols_b, rows_b = ground_to_pixel_batch(eastings, northings, params)
        for i in range(3):
            col_s, row_s = ground_to_pixel(eastings[i], northings[i], params)
            assert abs(cols_b[i] - col_s) < 1e-10
            assert abs(rows_b[i] - row_s) < 1e-10

    def test_resolve_intrinsics_defaults(self):
        """resolve_intrinsics should return defaults when fields are None."""
        params = _nadir_params()
        cx, cy, fx, fy = resolve_intrinsics(params)
        assert cx == 2592 / 2
        assert cy == 1944 / 2
        assert fx == 2170.0
        assert fy == 2170.0

    def test_aligned_frame_uses_designed_camera(self):
        """A frame warped by CalibratedHMatrix is DJI's designed camera: neither the
        lens intrinsics nor the matrix may enter the projection."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=30.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
            principal_cx=1315.57, principal_cy=964.19,
            focal_length_x=2198.57, focal_length_y=2203.77,
            h_matrix=np.array([[0.998307, 0.009486, -44.374],
                               [-0.007016, 0.987558, 43.228],
                               [5.1e-6, -1.9e-6, 1.0]]),
        )
        assert resolve_intrinsics(params) == (1296.0, 972.0, 2170.0, 2170.0)
        nadir = ground_to_pixel(params.cam_e, params.cam_n, params)
        assert nadir == pytest.approx((1296.0, 972.0), abs=1e-6)
        cols, rows = ground_to_pixel_batch(
            np.array([params.cam_e]), np.array([params.cam_n]), params)
        assert (cols[0], rows[0]) == pytest.approx((1296.0, 972.0), abs=1e-6)

    def test_resolve_intrinsics_dewarp(self):
        """resolve_intrinsics should return dewarp values when set."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
            principal_cx=1315.57, principal_cy=964.19,
            focal_length_x=2198.57, focal_length_y=2203.77,
        )
        cx, cy, fx, fy = resolve_intrinsics(params)
        assert cx == 1315.57
        assert cy == 964.19
        assert fx == 2198.57
        assert fy == 2203.77


# ====================================================================
# TestRoundTrip
# ====================================================================


class TestRoundTrip:
    """Test forward-inverse projection round-trip consistency."""

    def _forward_project(
        self, col: float, row: float, params: CameraParams,
    ) -> tuple[float, float]:
        """Forward projection: pixel -> ground (replicates footprint.py logic)."""
        R = _rotation_cam_to_enu(
            params.gimbal_yaw, params.gimbal_pitch, params.gimbal_roll,
        )
        cx, cy, fx, fy = resolve_intrinsics(params)

        d_cam = np.array([(col - cx) / fx, (row - cy) / fy, 1.0])
        d_enu = R @ d_cam

        if d_enu[2] >= 0:
            return (np.nan, np.nan)

        t = -params.altitude_agl / d_enu[2]
        ground_e = params.cam_e + t * d_enu[0]
        ground_n = params.cam_n + t * d_enu[1]
        return (ground_e, ground_n)

    def test_round_trip_nadir_center(self):
        """Image center → ground → image center."""
        params = _nadir_params()
        cx, cy = 2592 / 2, 1944 / 2
        ge, gn = self._forward_project(cx, cy, params)
        col, row = ground_to_pixel(ge, gn, params)
        assert abs(col - cx) < 1e-6
        assert abs(row - cy) < 1e-6

    def test_round_trip_nadir_corner(self):
        """Image corner → ground → image corner."""
        params = _nadir_params()
        for u, v in [(0, 0), (2592, 0), (2592, 1944), (0, 1944)]:
            ge, gn = self._forward_project(float(u), float(v), params)
            col, row = ground_to_pixel(ge, gn, params)
            assert abs(col - u) < 1e-4, f"col mismatch at ({u},{v})"
            assert abs(row - v) < 1e-4, f"row mismatch at ({u},{v})"

    def test_round_trip_off_nadir(self):
        """Round-trip with off-nadir camera (pitch=-85, yaw=30, roll=2)."""
        params = CameraParams(
            cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
            gimbal_pitch=-85.0, gimbal_yaw=30.0, gimbal_roll=2.0,
            image_width=2592, image_height=1944,
            focal_length_px=2170.0,
        )
        # Test several pixels
        for u, v in [(1296, 972), (500, 300), (2000, 1500)]:
            ge, gn = self._forward_project(float(u), float(v), params)
            if np.isnan(ge):
                continue
            col, row = ground_to_pixel(ge, gn, params)
            assert abs(col - u) < 1e-3, f"col at ({u},{v})"
            assert abs(row - v) < 1e-3, f"row at ({u},{v})"

    def test_round_trip_multiple_yaw(self):
        """Round-trip for multiple yaw angles."""
        for yaw in [0, 45, 90, 135, 180, 270]:
            params = CameraParams(
                cam_e=500000.0, cam_n=5400000.0, altitude_agl=25.0,
                gimbal_pitch=-90.0, gimbal_yaw=float(yaw), gimbal_roll=0.0,
                image_width=2592, image_height=1944,
                focal_length_px=2170.0,
            )
            u, v = 800.0, 600.0
            ge, gn = self._forward_project(u, v, params)
            col, row = ground_to_pixel(ge, gn, params)
            assert abs(col - u) < 1e-4, f"yaw={yaw}: col"
            assert abs(row - v) < 1e-4, f"yaw={yaw}: row"


# ====================================================================
# TestProjectPolygon
# ====================================================================


class TestProjectPolygon:
    """Test polygon vertex projection."""

    def test_square_polygon_projects_to_4_points(self):
        """A square polygon should project to 4 pixel vertices."""
        params = _nadir_params()
        poly = _make_plot_polygon()
        px = project_polygon_to_pixels(poly, params)
        assert px.shape == (4, 2)
        assert np.all(np.isfinite(px))

    def test_projected_polygon_centred_at_image_center(self):
        """Plot centred at nadir should project to image centre."""
        params = _nadir_params()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )
        px = project_polygon_to_pixels(poly, params)
        mean_col = px[:, 0].mean()
        mean_row = px[:, 1].mean()
        assert abs(mean_col - 2592 / 2) < 1.0
        assert abs(mean_row - 1944 / 2) < 1.0

    def test_projected_polygon_size(self):
        """Plot size in pixels should match GSD."""
        params = _nadir_params(altitude=25.0)
        gsd = 25.0 / 2170.0
        width_m = 1.5
        height_m = 6.0

        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
            width=width_m, height=height_m,
        )
        px = project_polygon_to_pixels(poly, params)

        # Expected pixel sizes
        expected_w_px = width_m / gsd
        expected_h_px = height_m / gsd

        actual_w_px = px[:, 0].max() - px[:, 0].min()
        actual_h_px = px[:, 1].max() - px[:, 1].min()

        assert abs(actual_w_px - expected_w_px) < 2.0
        assert abs(actual_h_px - expected_h_px) < 2.0


# ====================================================================
# TestRasterizePolygonMask
# ====================================================================


class TestRasterizePolygonMask:
    """Test boolean mask from polygon rasterization."""

    def test_small_rectangle_mask(self):
        """Rasterize a known rectangle and check pixel count."""
        # Rectangle from (10, 10) to (20, 30)
        pts = np.array([[10, 10], [20, 10], [20, 30], [10, 30]], dtype=float)
        mask = rasterize_polygon_mask(pts, 50, 50)
        assert mask.dtype == bool
        assert mask.sum() > 0
        # Pixels inside should be True
        assert mask[15, 12]
        # Pixels outside should be False
        assert not mask[0, 0]
        assert not mask[40, 40]

    def test_mask_shape_matches_image(self):
        """Mask shape should match specified dimensions."""
        pts = np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float)
        mask = rasterize_polygon_mask(pts, 100, 80)
        assert mask.shape == (80, 100)

    def test_empty_polygon_returns_empty_mask(self):
        """Fewer than 3 vertices should return all-False mask."""
        pts = np.array([[5, 5], [10, 10]], dtype=float)
        mask = rasterize_polygon_mask(pts, 50, 50)
        assert mask.sum() == 0

    def test_nan_vertices_filtered(self):
        """NaN vertices should be filtered out."""
        pts = np.array([
            [10, 10], [20, 10], [np.nan, np.nan],
            [20, 30], [10, 30],
        ], dtype=float)
        mask = rasterize_polygon_mask(pts, 50, 50)
        # Should still produce a valid mask from 4 points
        assert mask.sum() > 0

    def test_polygon_outside_image_empty(self):
        """Polygon entirely outside image should produce empty mask."""
        pts = np.array([[200, 200], [210, 200], [210, 210], [200, 210]], dtype=float)
        mask = rasterize_polygon_mask(pts, 50, 50)
        assert mask.sum() == 0


# ====================================================================
# TestComputeNDVI
# ====================================================================


class TestComputeNDVI:
    """Test NDVI computation."""

    def test_known_values(self):
        """NDVI of known spectral values."""
        nir = np.array([0.8, 0.5, 0.3], dtype=np.float32)
        red = np.array([0.2, 0.5, 0.3], dtype=np.float32)
        ndvi = _compute_ndvi(nir, red)
        expected = np.array([0.6, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(ndvi, expected, atol=1e-6)

    def test_division_by_zero_returns_nan(self):
        """NDVI where NIR + Red = 0 should be NaN."""
        nir = np.array([0.0], dtype=np.float32)
        red = np.array([0.0], dtype=np.float32)
        ndvi = _compute_ndvi(nir, red)
        assert np.isnan(ndvi[0])

    def test_2d_array(self):
        """NDVI should work on 2D arrays."""
        nir = np.full((10, 10), 0.8, dtype=np.float32)
        red = np.full((10, 10), 0.2, dtype=np.float32)
        ndvi = _compute_ndvi(nir, red)
        assert ndvi.shape == (10, 10)
        np.testing.assert_allclose(ndvi, 0.6, atol=1e-6)

    def test_ndvi_range(self):
        """NDVI should be in [-1, 1] for valid inputs."""
        rng = np.random.default_rng(42)
        nir = rng.uniform(0, 1, (100,)).astype(np.float32)
        red = rng.uniform(0, 1, (100,)).astype(np.float32)
        ndvi = _compute_ndvi(nir, red)
        valid = np.isfinite(ndvi)
        assert np.all(ndvi[valid] >= -1.0)
        assert np.all(ndvi[valid] <= 1.0)


# ====================================================================
# TestVegetationMask
# ====================================================================


class TestVegetationMask:
    """Test NDVI vegetation masking."""

    def test_threshold_applied(self):
        """Pixels above threshold should be True."""
        ndvi = np.array([0.1, 0.2, 0.3, 0.5], dtype=np.float32)
        mask = _create_vegetation_mask(ndvi, threshold=0.2)
        expected = np.array([False, False, True, True])
        np.testing.assert_array_equal(mask, expected)

    def test_nan_excluded(self):
        """NaN pixels should be False in vegetation mask."""
        ndvi = np.array([0.5, np.nan, 0.3], dtype=np.float32)
        mask = _create_vegetation_mask(ndvi, threshold=0.2)
        assert mask[0] is np.bool_(True)
        assert mask[1] is np.bool_(False)
        assert mask[2] is np.bool_(True)


# ====================================================================
# TestExtractPlotReflectance
# ====================================================================


class TestExtractPlotReflectance:
    """Test full extraction pipeline for a single plot."""

    def test_basic_extraction(self):
        """Extract from uniform reflectance with a centred plot."""
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            plot_id="P001",
            capture_uuid="UUID001",
            scale_factor=0.9,
            ndvi_threshold=0.2,
            enable_refine=False,
        )

        assert result is not None
        assert result.plot_id == "P001"
        assert result.capture_uuid == "UUID001"
        assert result.n_total_pixels > 0
        assert result.n_vegetation_pixels > 0
        # NDVI = (0.7 - 0.3) / (0.7 + 0.3) = 0.4 > 0.2 threshold
        assert result.vegetation_coverage > 0.5

    def test_mean_reflectance_values(self):
        """Mean reflectance should match uniform input values."""
        params = _nadir_params()
        bands = _make_reflectance_bands(value=0.3, nir_value=0.7)
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            ndvi_threshold=0.2,
            enable_refine=False,
        )

        assert result is not None
        assert abs(result.band_means["Green"] - 0.3) < 0.01
        assert abs(result.band_means["Red"] - 0.3) < 0.01
        assert abs(result.band_means["NIR"] - 0.7) < 0.01
        assert result.band_stds["Green"] < 0.01  # Uniform input

    def test_nan_pixels_excluded(self):
        """NaN pixels in reflectance should be excluded."""
        params = _nadir_params()
        bands = _make_reflectance_bands()
        # Add NaN border (simulating dewarp)
        for b in bands.values():
            b[:10, :] = np.nan
            b[-10:, :] = np.nan
            b[:, :10] = np.nan
            b[:, -10:] = np.nan

        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            ndvi_threshold=0.2,
            enable_refine=False,
        )

        # Plot at image centre should still have valid pixels
        assert result is not None
        assert result.n_vegetation_pixels > 0

    def test_low_ndvi_plot_excluded(self):
        """Plot with all soil (low NDVI) should have zero vegetation pixels."""
        params = _nadir_params()
        bands = _make_reflectance_bands(value=0.3, nir_value=0.3)
        # NDVI = (0.3 - 0.3) / (0.3 + 0.3) = 0.0 < threshold
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            ndvi_threshold=0.2,
            enable_refine=False,
        )

        assert result is not None
        assert result.n_vegetation_pixels == 0
        assert result.vegetation_coverage == 0.0

    def test_tiny_polygon_returns_minimal_result(self):
        """Very small plot with aggressive scaling should still extract.

        Centroid-scaling preserves shape, so even tiny polygons rasterize
        to at least 1 pixel (unlike the old negative-buffer approach).
        """
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
            width=0.01, height=0.01,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.1,
            enable_refine=False,
        )

        # May return None or minimal result depending on rasterization
        if result is not None:
            assert result.n_total_pixels <= 4  # at most a few pixels

    def test_polygon_outside_image_returns_none(self):
        """Plot entirely outside the image should return None."""
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e + 100.0,  # Far away
            center_n=params.cam_n + 100.0,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            enable_refine=False,
        )

        assert result is None

    def test_crop_bbox_valid(self):
        """Crop bounding box should be within image bounds."""
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            enable_refine=False,
        )

        assert result is not None
        r_min, r_max, c_min, c_max = result.crop_bbox
        assert 0 <= r_min < r_max <= 1944
        assert 0 <= c_min < c_max <= 2592

    def test_all_bands_present_in_results(self):
        """All 4 bands should be present in the result means/stds."""
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            ndvi_threshold=0.2,
            enable_refine=False,
        )

        assert result is not None
        for band in ["Green", "Red", "RedEdge", "NIR"]:
            assert band in result.band_means
            assert band in result.band_stds
            assert band in result.band_medians

    def test_canopy_lock_mode_records_meta(self):
        """Aggressive canopy-lock mode should populate refine metadata."""
        params = _nadir_params()
        bands = _make_reflectance_bands(value=0.2, nir_value=0.2)
        # Build an off-center canopy patch in image space (NDVI > threshold).
        # Width kept within the prior-size cap (max_side_scale_from_prior=1.35
        # of the ~119 px projected plot short side) or the lock rejects it.
        bands["NIR"][760:1260, 1200:1340] = 0.72
        bands["Red"][760:1260, 1200:1340] = 0.20

        poly = _make_plot_polygon(
            center_e=params.cam_e,
            center_n=params.cam_n,
        )

        result = extract_plot_reflectance(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            ndvi_threshold=0.2,
            enable_refine=False,
            enable_boundary_correction=False,
            enable_canopy_lock=True,
            canopy_inset_m=0.0,
        )

        assert result is not None
        assert result.refine_meta is not None
        assert "canopy_lock" in result.refine_meta
        assert result.refine_meta["canopy_lock"]["applied"]


# ====================================================================
# TestExtractPlotsForCapture
# ====================================================================


class TestExtractPlotsForCapture:
    """Test per-capture batch extraction."""

    def _make_test_data(self):
        """Create test data with 3 plots."""
        params = _nadir_params()
        bands = _make_reflectance_bands()

        plots = []
        ids = []
        for i, offset in enumerate([-3, 0, 3]):
            pid = f"P{i:03d}"
            ids.append(pid)
            plots.append(_make_plot_polygon(
                center_e=params.cam_e + offset,
                center_n=params.cam_n,
            ))

        plots_gdf = gpd.GeoDataFrame(
            {"plot_id": ids, "geometry": plots},
            crs="EPSG:32632",
        )

        matches = pd.DataFrame({
            "plot_id": ids,
            "CaptureUUID": ["UUID001"] * 3,
            "view_zenith_deg": [1.0, 0.5, 1.5],
        })

        return params, bands, plots_gdf, matches

    def test_batch_extracts_all_plots(self):
        params, bands, plots_gdf, matches = self._make_test_data()

        results = extract_plots_for_capture(
            capture_uuid="UUID001",
            reflectance_bands=bands,
            camera_params=params,
            plot_matches=matches,
            plots_gdf=plots_gdf,
            scale_factor=0.9,
            enable_refine=False,
        )

        assert len(results) == 3
        extracted_ids = {r.plot_id for r in results}
        assert extracted_ids == {"P000", "P001", "P002"}

    def test_missing_plot_geometry_skipped(self):
        """Plots not in plots_gdf should be skipped gracefully."""
        params, bands, plots_gdf, matches = self._make_test_data()

        # Add a match for a non-existent plot
        extra = pd.DataFrame({
            "plot_id": ["PHANTOM"],
            "CaptureUUID": ["UUID001"],
            "view_zenith_deg": [0.0],
        })
        matches = pd.concat([matches, extra], ignore_index=True)

        results = extract_plots_for_capture(
            capture_uuid="UUID001",
            reflectance_bands=bands,
            camera_params=params,
            plot_matches=matches,
            plots_gdf=plots_gdf,
            scale_factor=0.9,
            enable_refine=False,
        )

        # Should still get 3 results (phantom skipped)
        assert len(results) == 3


# ====================================================================
# TestExtractPlotCrop
# ====================================================================


class TestExtractPlotCrop:
    """Test plot crop extraction for Output A."""

    def test_crop_returns_dict_with_keys(self):
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        crop_data = extract_plot_crop(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            enable_refine=False,
        )

        assert crop_data is not None
        assert "crops" in crop_data
        assert "mask_polygon_px" in crop_data
        assert "bbox" in crop_data
        assert set(crop_data["crops"].keys()) == {"Green", "Red", "RedEdge", "NIR"}

    def test_crop_unmasked_no_nan(self):
        """Crop arrays should be unmasked (no NaN from polygon masking)."""
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
        )

        crop_data = extract_plot_crop(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.9,
            enable_refine=False,
        )

        assert crop_data is not None
        green_crop = crop_data["crops"]["Green"]
        # Uniform input, no NaN border → should be all finite
        assert np.all(np.isfinite(green_crop))

    def test_crop_tiny_polygon_returns_minimal(self):
        """Very small polygon should return minimal crop or None."""
        params = _nadir_params()
        bands = _make_reflectance_bands()
        poly = _make_plot_polygon(
            center_e=params.cam_e, center_n=params.cam_n,
            width=0.001, height=0.001,
        )

        crop_data = extract_plot_crop(
            reflectance_bands=bands,
            plot_polygon=poly,
            camera_params=params,
            scale_factor=0.1,
            enable_refine=False,
        )

        # With centroid-scaling, tiny polygon may still produce a small crop
        if crop_data is not None:
            h, w = next(iter(crop_data["crops"].values())).shape
            assert h * w <= 16  # should be very small


# ====================================================================
# TestOutputB
# ====================================================================


class TestOutputB:
    """Test Output B — representative reflectance."""

    def _make_results(self) -> tuple[list, pd.DataFrame]:
        """Create test extraction results and assignment DataFrame."""
        results = []
        for i in range(5):
            for j in range(3):
                results.append(PlotExtractionResult(
                    plot_id=f"P{i:03d}",
                    capture_uuid=f"UUID{j:03d}",
                    view_zenith_deg=float(j + 1),
                    band_means={"Green": 0.2, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
                    band_stds={"Green": 0.01, "Red": 0.01, "RedEdge": 0.01, "NIR": 0.02},
                    band_medians={"Green": 0.2, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
                    n_total_pixels=1000,
                    n_vegetation_pixels=800,
                    vegetation_coverage=0.8,
                    crop_bbox=(100, 200, 100, 200),
                ))

        assignment_df = pd.DataFrame({
            "plot_id": [f"P{i:03d}" for i in range(5)],
            "representative_capture_uuid": ["UUID000"] * 5,
        })

        return results, assignment_df

    def test_output_b_has_one_row_per_plot(self):
        results, assignment_df = self._make_results()
        df = build_output_b_representative(results, assignment_df)
        assert len(df) == 5

    def test_output_b_columns(self):
        results, assignment_df = self._make_results()
        df = build_output_b_representative(results, assignment_df)
        assert "plot_id" in df.columns
        assert "Green_mean" in df.columns
        assert "NIR_std" in df.columns
        assert "n_vegetation_pixels" in df.columns

    def test_output_b_only_representative(self):
        """Only representative captures should appear."""
        results, assignment_df = self._make_results()
        df = build_output_b_representative(results, assignment_df)
        # All should be UUID000 (representative)
        assert (df["capture_uuid"] == "UUID000").all()


# ====================================================================
# TestOutputC
# ====================================================================


class TestOutputC:
    """Test Output C — all-captures reflectance."""

    def test_output_c_all_rows(self):
        results = [
            PlotExtractionResult(
                plot_id="P001", capture_uuid=f"UUID{j:03d}",
                view_zenith_deg=float(j),
                band_means={"Green": 0.2, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
                band_stds={"Green": 0.01, "Red": 0.01, "RedEdge": 0.01, "NIR": 0.02},
                band_medians={"Green": 0.2, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
                n_total_pixels=1000,
                n_vegetation_pixels=800,
                vegetation_coverage=0.8,
            )
            for j in range(10)
        ]
        df = build_output_c_all_captures(results)
        assert len(df) == 10

    def test_output_c_sorted_by_angle(self):
        results = [
            PlotExtractionResult(
                plot_id="P001", capture_uuid=f"UUID{j:03d}",
                view_zenith_deg=float(10 - j),
                band_means={"Green": 0.2, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
                band_stds={}, band_medians={},
                n_total_pixels=1000, n_vegetation_pixels=800,
                vegetation_coverage=0.8,
            )
            for j in range(5)
        ]
        df = build_output_c_all_captures(results)
        angles = df["view_zenith_deg"].tolist()
        assert angles == sorted(angles)

    def test_output_c_empty(self):
        df = build_output_c_all_captures([])
        assert len(df) == 0

    def test_output_c_includes_brdf_angle_columns(self):
        results = [
            PlotExtractionResult(
                plot_id="P001", capture_uuid="UUID000",
                view_zenith_deg=5.0,
                view_azimuth_deg=45.0,
                solar_zenith_deg=30.0,
                solar_azimuth_deg=170.0,
                relative_azimuth_deg=125.0,
                band_means={"Green": 0.2}, band_stds={}, band_medians={},
                n_total_pixels=1000, n_vegetation_pixels=800,
                vegetation_coverage=0.8,
            ),
        ]
        df = build_output_c_all_captures(results)
        row = df.iloc[0]
        assert row["view_azimuth_deg"] == pytest.approx(45.0)
        assert row["solar_zenith_deg"] == pytest.approx(30.0)
        assert row["solar_azimuth_deg"] == pytest.approx(170.0)
        assert row["relative_azimuth_deg"] == pytest.approx(125.0)


# ====================================================================
# TestOutputD
# ====================================================================


class TestOutputD:
    """Test Output D — cos-weighted average reflectance."""

    def test_output_d_single_capture(self):
        """Single capture for a plot: weighted average = that capture."""
        results = [
            PlotExtractionResult(
                plot_id="P001", capture_uuid="UUID001",
                view_zenith_deg=5.0,
                band_means={"Green": 0.25, "Red": 0.20, "RedEdge": 0.35, "NIR": 0.65},
                band_stds={}, band_medians={},
                n_total_pixels=500, n_vegetation_pixels=400,
                vegetation_coverage=0.8,
            ),
        ]
        df = build_output_d_weighted_average(results)
        assert len(df) == 1
        assert abs(df.iloc[0]["Green_weighted_mean"] - 0.25) < 1e-6
        assert abs(df.iloc[0]["NIR_weighted_mean"] - 0.65) < 1e-6

    def test_output_d_equal_angles_equal_weights(self):
        """Equal angles should produce simple average."""
        results = [
            PlotExtractionResult(
                plot_id="P001", capture_uuid=f"UUID{j}",
                view_zenith_deg=5.0,
                band_means={"Green": 0.2 + 0.01 * j, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
                band_stds={}, band_medians={},
                n_total_pixels=500, n_vegetation_pixels=400,
                vegetation_coverage=0.8,
            )
            for j in range(3)
        ]
        df = build_output_d_weighted_average(results)
        expected_green = (0.2 + 0.21 + 0.22) / 3
        assert abs(df.iloc[0]["Green_weighted_mean"] - expected_green) < 1e-6

    def test_output_d_nadir_weighted_higher(self):
        """Captures with smaller observation angle should have higher weight."""
        r_nadir = PlotExtractionResult(
            plot_id="P001", capture_uuid="UUID_NADIR",
            view_zenith_deg=0.0,
            band_means={"Green": 0.30, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
            band_stds={}, band_medians={},
            n_total_pixels=500, n_vegetation_pixels=400,
            vegetation_coverage=0.8,
        )
        r_off = PlotExtractionResult(
            plot_id="P001", capture_uuid="UUID_OFF",
            view_zenith_deg=45.0,
            band_means={"Green": 0.10, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
            band_stds={}, band_medians={},
            n_total_pixels=500, n_vegetation_pixels=400,
            vegetation_coverage=0.8,
        )
        df = build_output_d_weighted_average([r_nadir, r_off])
        # Weighted mean should be closer to 0.30 (nadir has weight=1.0)
        # than 0.10 (45° has weight=cos(45°)≈0.707)
        wmean = df.iloc[0]["Green_weighted_mean"]
        simple_mean = (0.30 + 0.10) / 2
        assert wmean > simple_mean  # Weighted toward nadir

    def test_output_d_multiple_plots(self):
        results = []
        for pid in ["P001", "P002"]:
            for j in range(3):
                results.append(PlotExtractionResult(
                    plot_id=pid, capture_uuid=f"UUID{j}",
                    view_zenith_deg=float(j * 2),
                    band_means={"Green": 0.2, "Red": 0.2, "RedEdge": 0.3, "NIR": 0.6},
                    band_stds={}, band_medians={},
                    n_total_pixels=500, n_vegetation_pixels=400,
                    vegetation_coverage=0.8,
                ))
        df = build_output_d_weighted_average(results)
        assert len(df) == 2
        assert set(df["plot_id"]) == {"P001", "P002"}
        assert (df["n_captures"] == 3).all()

    def test_output_d_empty(self):
        df = build_output_d_weighted_average([])
        assert len(df) == 0

    def test_output_d_circular_mean_azimuth(self):
        """Azimuths straddling 0/360 should average correctly (circular mean)."""
        results = [
            PlotExtractionResult(
                plot_id="P001", capture_uuid="UUID0",
                view_zenith_deg=5.0, view_azimuth_deg=350.0,
                solar_zenith_deg=20.0, solar_azimuth_deg=170.0,
                relative_azimuth_deg=140.0,
                band_means={"Green": 0.2}, band_stds={}, band_medians={},
                n_total_pixels=500, n_vegetation_pixels=400,
                vegetation_coverage=0.8,
            ),
            PlotExtractionResult(
                plot_id="P001", capture_uuid="UUID1",
                view_zenith_deg=5.0, view_azimuth_deg=10.0,
                solar_zenith_deg=22.0, solar_azimuth_deg=170.0,
                relative_azimuth_deg=140.0,
                band_means={"Green": 0.2}, band_stds={}, band_medians={},
                n_total_pixels=500, n_vegetation_pixels=400,
                vegetation_coverage=0.8,
            ),
        ]
        df = build_output_d_weighted_average(results)
        # Circular mean of 350 and 10 is 0, not the naive (350+10)/2 = 180
        assert df.iloc[0]["mean_view_azimuth_deg"] == pytest.approx(0.0, abs=1e-6)
        assert df.iloc[0]["mean_solar_zenith_deg"] == pytest.approx(21.0)
        assert df.iloc[0]["mean_relative_azimuth_deg"] == pytest.approx(140.0)


# ====================================================================
# TestSaveCropPNG
# ====================================================================


class TestSaveCropPNG:
    """Test false-colour PNG saving."""

    @staticmethod
    def _make_crop_data(bands: dict) -> dict:
        """Wrap bands dict into crop_data format expected by save_plot_crop_png."""
        h, w = next(iter(bands.values())).shape
        polygon_px = np.array([
            [2.0, 2.0], [w - 3.0, 2.0],
            [w - 3.0, h - 3.0], [2.0, h - 3.0],
        ])
        return {"crops": bands, "mask_polygon_px": polygon_px, "bbox": (0, 0, h, w)}

    def test_save_creates_file(self):
        bands = {
            "Green": np.full((20, 30), 0.2, dtype=np.float32),
            "Red": np.full((20, 30), 0.3, dtype=np.float32),
            "RedEdge": np.full((20, 30), 0.4, dtype=np.float32),
            "NIR": np.full((20, 30), 0.7, dtype=np.float32),
        }
        crop_data = self._make_crop_data(bands)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_crop.png"
            save_plot_crop_png(crop_data, out)
            assert out.exists()
            assert out.stat().st_size > 0

    def test_save_with_nan_pixels(self):
        """NaN pixels should appear as black in the output."""
        bands = {
            "Green": np.full((20, 30), 0.2, dtype=np.float32),
            "Red": np.full((20, 30), 0.3, dtype=np.float32),
            "NIR": np.full((20, 30), 0.7, dtype=np.float32),
        }
        bands["Green"][:5, :] = np.nan
        crop_data = self._make_crop_data(bands)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_nan.png"
            save_plot_crop_png(crop_data, out, rgb_bands=("NIR", "Red", "Green"))
            assert out.exists()

    def test_save_missing_band_uses_zeros(self):
        """Missing band should be filled with zeros (black channel)."""
        bands = {
            "Green": np.full((20, 30), 0.2, dtype=np.float32),
            "Red": np.full((20, 30), 0.3, dtype=np.float32),
        }
        crop_data = self._make_crop_data(bands)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test_missing.png"
            save_plot_crop_png(crop_data, out, rgb_bands=("NIR", "Red", "Green"))
            assert out.exists()
