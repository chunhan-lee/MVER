"""
tests/test_footprint.py
=======================
Unit tests for mver/03_geolocation/footprint.py.

Covers:
    - compute_footprint: nadir footprint area, center, VZA, GSD, polygon validity
    - _rotation_cam_to_enu: nadir/off-nadir/yaw rotation directions
    - Corner positions: yaw=0 → NW/NE/SE/SW quadrants
    - Off-nadir: larger footprint area than nadir
    - Yaw rotation: rotated footprint vs. nadir
    - batch_compute_footprints: basic DataFrame processing
    - Edge cases: invalid altitude, upward-looking ray

Run with:
    pytest mver/tests/test_footprint.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyproj import Geod, Proj, Transformer
from shapely.geometry import Polygon

import mver  # noqa: F401 — triggers submodule registration
from mver.geolocation.footprint import (
    FootprintResult,
    _rotation_cam_to_enu,
    batch_compute_footprints,
    compute_footprint,
)

# ---------------------------------------------------------------------------
# Shared sensor constants (DJI M3M multispectral)
# ---------------------------------------------------------------------------

FOCAL_LEN_PX  = 2170.0
PIXEL_SIZE_M  = 2.0e-6
IMAGE_W       = 2592
IMAGE_H       = 1944
ALT_AGL       = 25.0
EPSG          = 32632

# Reference GPS position (central Germany, UTM Zone 32N)
LAT = 51.0
LON = 10.0

# Expected nadir footprint dimensions (m) at ALT_AGL=25m
EXPECTED_GSD         = ALT_AGL / FOCAL_LEN_PX          # ≈ 0.009677 m/px
EXPECTED_WIDTH_M     = IMAGE_W  * EXPECTED_GSD          # ≈ 25.08 m
EXPECTED_HEIGHT_M    = IMAGE_H  * EXPECTED_GSD          # ≈ 18.81 m
EXPECTED_AREA_M2     = EXPECTED_WIDTH_M * EXPECTED_HEIGHT_M  # ≈ 472 m²


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _nadir_footprint(**kwargs) -> FootprintResult:
    """Compute a standard nadir footprint with given overrides."""
    defaults = dict(
        lat=LAT, lon=LON,
        altitude_agl=ALT_AGL,
        gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
        image_width=IMAGE_W, image_height=IMAGE_H,
        focal_length_px=FOCAL_LEN_PX, pixel_size_m=PIXEL_SIZE_M,
        epsg=EPSG,
    )
    defaults.update(kwargs)
    return compute_footprint(**defaults)


# ---------------------------------------------------------------------------
# _rotation_cam_to_enu
# ---------------------------------------------------------------------------


class TestRotationMatrix:
    """Verify the camera-to-ENU rotation matrix."""

    def test_nadir_optical_axis_points_down(self):
        """For nadir (pitch=-90°), Z_cam must map to (0,0,-1) in ENU."""
        R = _rotation_cam_to_enu(yaw_deg=0.0, pitch_deg=-90.0, roll_deg=0.0)
        z_cam_in_enu = R @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(z_cam_in_enu, [0.0, 0.0, -1.0], atol=1e-9)

    def test_nadir_x_cam_points_east_at_yaw0(self):
        """For nadir at yaw=0°, X_cam (image right) must map to East."""
        R = _rotation_cam_to_enu(yaw_deg=0.0, pitch_deg=-90.0, roll_deg=0.0)
        x_cam_in_enu = R @ np.array([1.0, 0.0, 0.0])
        # East = (1, 0, 0) in ENU
        np.testing.assert_allclose(x_cam_in_enu, [1.0, 0.0, 0.0], atol=1e-9)

    def test_nadir_y_cam_points_south_at_yaw0(self):
        """For nadir at yaw=0°, Y_cam (image down) must map to South (-N)."""
        R = _rotation_cam_to_enu(yaw_deg=0.0, pitch_deg=-90.0, roll_deg=0.0)
        y_cam_in_enu = R @ np.array([0.0, 1.0, 0.0])
        # South = -North = (0, -1, 0) in ENU
        np.testing.assert_allclose(y_cam_in_enu, [0.0, -1.0, 0.0], atol=1e-9)

    def test_horizontal_camera_optical_axis_north_at_yaw0(self):
        """For horizontal camera (pitch=0°) at yaw=0°, Z_cam → North."""
        R = _rotation_cam_to_enu(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0)
        z_cam_in_enu = R @ np.array([0.0, 0.0, 1.0])
        # North = (0, 1, 0) in ENU
        np.testing.assert_allclose(z_cam_in_enu, [0.0, 1.0, 0.0], atol=1e-9)

    def test_rotation_is_orthogonal(self):
        """R must be a proper rotation matrix (R @ R.T ≈ I, det ≈ +1)."""
        R = _rotation_cam_to_enu(yaw_deg=45.0, pitch_deg=-85.0, roll_deg=2.0)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert abs(np.linalg.det(R) - 1.0) < 1e-9

    def test_yaw90_x_cam_points_south(self):
        """For nadir at yaw=90° (East), X_cam (image right) → South."""
        R = _rotation_cam_to_enu(yaw_deg=90.0, pitch_deg=-90.0, roll_deg=0.0)
        x_cam_in_enu = R @ np.array([1.0, 0.0, 0.0])
        # South = (0, -1, 0) in ENU
        np.testing.assert_allclose(x_cam_in_enu, [0.0, -1.0, 0.0], atol=1e-9)


# ---------------------------------------------------------------------------
# compute_footprint — basic geometry
# ---------------------------------------------------------------------------


class TestComputeFootprintBasic:
    """Basic footprint geometry for nadir images."""

    def test_returns_footprint_result(self):
        result = _nadir_footprint()
        assert isinstance(result, FootprintResult)

    def test_footprint_is_valid_polygon(self):
        result = _nadir_footprint()
        assert isinstance(result.footprint, Polygon)
        assert result.footprint.is_valid

    def test_footprint_has_four_corners(self):
        result = _nadir_footprint()
        coords = list(result.footprint.exterior.coords)
        # Shapely closes the ring: 4 corners + 1 repeat = 5 points
        assert len(coords) == 5

    def test_nadir_footprint_area(self):
        """Nadir footprint area must match W×H×GSD² within 1%."""
        result = _nadir_footprint()
        area = result.footprint.area
        assert abs(area - EXPECTED_AREA_M2) / EXPECTED_AREA_M2 < 0.01, (
            f"Area {area:.1f} m² differs from expected {EXPECTED_AREA_M2:.1f} m²"
        )

    def test_nadir_vza_is_zero(self):
        result = _nadir_footprint()
        assert result.vza_deg == pytest.approx(0.0, abs=1e-9)

    def test_off_nadir_vza(self):
        """VZA = |90 + pitch|."""
        result = _nadir_footprint(gimbal_pitch=-80.0)
        assert result.vza_deg == pytest.approx(10.0, abs=1e-9)

    def test_gsd(self):
        """GSD = altitude_agl / focal_length_px."""
        result = _nadir_footprint()
        assert result.gsd_m == pytest.approx(EXPECTED_GSD, rel=1e-6)

    def test_center_coordinates_reasonable(self):
        """Center must be within ~1 m of camera GPS projected to UTM."""
        result = _nadir_footprint()
        # Footprint centroid should be close to camera nadir
        centroid = result.footprint.centroid
        assert abs(centroid.x - result.center_e) < 1.0
        assert abs(centroid.y - result.center_n) < 1.0

    def test_gps_passthrough(self):
        result = _nadir_footprint(lat=LAT, lon=LON)
        assert result.center_lat == LAT
        assert result.center_lon == LON

    def test_altitude_stored(self):
        result = _nadir_footprint(altitude_agl=25.0)
        assert result.altitude_agl == 25.0

    def test_epsg_stored(self):
        result = _nadir_footprint(epsg=32632)
        assert result.epsg == 32632


# ---------------------------------------------------------------------------
# compute_footprint — corner quadrant test (yaw = 0°, nadir)
# ---------------------------------------------------------------------------


class TestFootprintCorners:
    """Verify corner positions relative to camera nadir (yaw=0°)."""

    def setup_method(self):
        self.result = _nadir_footprint(gimbal_yaw=0.0)
        coords = list(self.result.footprint.exterior.coords)
        # Order: TL, TR, BR, BL, (TL again to close)
        self.tl = coords[0]  # top-left  → NW
        self.tr = coords[1]  # top-right → NE
        self.br = coords[2]  # bottom-right → SE
        self.bl = coords[3]  # bottom-left  → SW
        self.ce = self.result.center_e
        self.cn = self.result.center_n

    def test_tl_is_northwest(self):
        assert self.tl[0] < self.ce, "TL should be West of center"
        assert self.tl[1] > self.cn, "TL should be North of center"

    def test_tr_is_northeast(self):
        assert self.tr[0] > self.ce, "TR should be East of center"
        assert self.tr[1] > self.cn, "TR should be North of center"

    def test_br_is_southeast(self):
        assert self.br[0] > self.ce, "BR should be East of center"
        assert self.br[1] < self.cn, "BR should be South of center"

    def test_bl_is_southwest(self):
        assert self.bl[0] < self.ce, "BL should be West of center"
        assert self.bl[1] < self.cn, "BL should be South of center"

    def test_footprint_width_and_height(self):
        """North extent ≈ EXPECTED_HEIGHT_M, East extent ≈ EXPECTED_WIDTH_M."""
        east_extent  = self.tr[0] - self.tl[0]
        north_extent = self.tl[1] - self.bl[1]
        assert abs(east_extent  - EXPECTED_WIDTH_M)  < 0.1
        assert abs(north_extent - EXPECTED_HEIGHT_M) < 0.1


# ---------------------------------------------------------------------------
# compute_footprint — off-nadir and yaw effects
# ---------------------------------------------------------------------------


class TestFootprintGeometry:
    """Off-nadir and yaw effects on footprint geometry."""

    def test_off_nadir_footprint_larger(self):
        """Slight pitch offset should produce a larger footprint area."""
        nadir   = _nadir_footprint(gimbal_pitch=-90.0)
        offnadir = _nadir_footprint(gimbal_pitch=-80.0)  # VZA = 10°
        assert offnadir.footprint.area > nadir.footprint.area

    def test_yaw90_footprint_area_unchanged(self):
        """Yaw rotation should not change footprint area."""
        yaw0  = _nadir_footprint(gimbal_yaw=0.0)
        yaw90 = _nadir_footprint(gimbal_yaw=90.0)
        assert abs(yaw90.footprint.area - yaw0.footprint.area) < 0.5  # m²

    def test_yaw90_corners_rotated(self):
        """At yaw=90°, the footprint should be rotated ~90° from yaw=0°."""
        yaw0  = _nadir_footprint(gimbal_yaw=0.0)
        # yaw is measured from true north; add the UTM grid convergence at the
        # test position so the camera is square to the grid
        gamma = Proj("EPSG:32632").get_factors(LON, LAT).meridian_convergence
        yaw90 = _nadir_footprint(gimbal_yaw=90.0 + gamma)
        # At yaw=90° (facing East), the footprint's long axis switches to N-S
        # Check: N extent at yaw=90 ≈ EXPECTED_WIDTH_M (long axis along N)
        coords = list(yaw90.footprint.exterior.coords)
        n_extent = max(c[1] for c in coords) - min(c[1] for c in coords)
        e_extent = max(c[0] for c in coords) - min(c[0] for c in coords)
        # Expect N extent ≈ width (long axis) and E extent ≈ height (short axis)
        assert abs(n_extent - EXPECTED_WIDTH_M)  < 0.2
        assert abs(e_extent - EXPECTED_HEIGHT_M) < 0.2


def test_grid_yaw_matches_utm_azimuth_of_true_north():
    from mver.plot_extraction import grid_yaw_deg

    lat, lon = 51.857, 10.853
    lon2, lat2, _ = Geod(ellps="WGS84").fwd(lon, lat, 0.0, 200.0)  # 200 m true north
    to_utm = Transformer.from_crs(4326, 32632, always_xy=True)
    e1, n1 = to_utm.transform(lon, lat)
    e2, n2 = to_utm.transform(lon2, lat2)
    azimuth = np.degrees(np.arctan2(e2 - e1, n2 - n1))

    assert grid_yaw_deg(0.0, lat, lon) == pytest.approx(azimuth, abs=0.01)
    assert grid_yaw_deg(30.0, float("nan"), lon) == 30.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_invalid_altitude_raises(self):
        with pytest.raises(ValueError, match="altitude_agl"):
            compute_footprint(
                lat=LAT, lon=LON,
                altitude_agl=0.0,
                gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
                image_width=IMAGE_W, image_height=IMAGE_H,
                focal_length_px=FOCAL_LEN_PX, pixel_size_m=PIXEL_SIZE_M,
            )

    def test_negative_altitude_raises(self):
        with pytest.raises(ValueError):
            compute_footprint(
                lat=LAT, lon=LON,
                altitude_agl=-5.0,
                gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
                image_width=IMAGE_W, image_height=IMAGE_H,
                focal_length_px=FOCAL_LEN_PX, pixel_size_m=PIXEL_SIZE_M,
            )

    def test_high_altitude_larger_footprint(self):
        """Doubling altitude should approximately double footprint linear dimensions."""
        low  = _nadir_footprint(altitude_agl=25.0)
        high = _nadir_footprint(altitude_agl=50.0)
        # Area should be ~4× larger (2× linear dimensions)
        assert abs(high.footprint.area / low.footprint.area - 4.0) < 0.05


# ---------------------------------------------------------------------------
# batch_compute_footprints
# ---------------------------------------------------------------------------


class TestBatchCompute:
    """Verify batch processing from a metadata DataFrame."""

    def _make_df(self, n: int = 3) -> pd.DataFrame:
        return pd.DataFrame({
            "CaptureUUID":      [f"uuid-{i}" for i in range(n)],
            "GpsLatitude":      [LAT] * n,
            "GpsLongitude":     [LON + i * 0.001 for i in range(n)],
            "RelativeAltitude": [ALT_AGL] * n,
            "GimbalPitchDegree": [-90.0] * n,
            "GimbalYawDegree":   [0.0] * n,
            "GimbalRollDegree":  [0.0] * n,
        })

    def test_returns_correct_count(self):
        df = self._make_df(3)
        results = batch_compute_footprints(df, epsg=EPSG)
        assert len(results) == 3

    def test_skips_missing_gps(self):
        df = self._make_df(3)
        df.loc[1, "GpsLatitude"] = None
        results = batch_compute_footprints(df, epsg=EPSG)
        assert len(results) == 2

    def test_skips_missing_altitude(self):
        df = self._make_df(3)
        df.loc[0, "RelativeAltitude"] = float("nan")
        results = batch_compute_footprints(df, epsg=EPSG)
        assert len(results) == 2

    def test_all_results_are_footprint_results(self):
        df = self._make_df(2)
        results = batch_compute_footprints(df, epsg=EPSG)
        assert all(isinstance(r, FootprintResult) for r in results)

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=[
            "CaptureUUID", "GpsLatitude", "GpsLongitude",
            "RelativeAltitude", "GimbalPitchDegree",
            "GimbalYawDegree", "GimbalRollDegree",
        ])
        results = batch_compute_footprints(df, epsg=EPSG)
        assert results == []


# ---------------------------------------------------------------------------
# Dewarp-corrected intrinsics
# ---------------------------------------------------------------------------


class TestFootprintDewarpIntrinsics:
    """Test footprint with dewarp-corrected camera intrinsics."""

    def test_dewarp_params_shift_footprint_centroid(self):
        """Offset principal point should shift footprint centroid."""
        result_default = _nadir_footprint()
        result_dewarp = _nadir_footprint(
            principal_cx=1315.57,    # CenterX + dewarp_cx
            principal_cy=964.19,     # CenterY + dewarp_cy
            focal_length_x=2198.57,  # dewarp_fx
            focal_length_y=2203.77,  # dewarp_fy
        )
        centroid_d = result_default.footprint.centroid
        centroid_w = result_dewarp.footprint.centroid
        shift = (
            (centroid_d.x - centroid_w.x) ** 2
            + (centroid_d.y - centroid_w.y) ** 2
        ) ** 0.5
        # 偏移應非零但很小（< 1m）
        assert shift > 0.01
        assert shift < 1.0

    def test_none_dewarp_matches_legacy(self):
        """None dewarp parameters should give identical footprint."""
        result_legacy = _nadir_footprint()
        result_none = compute_footprint(
            lat=LAT, lon=LON,
            altitude_agl=ALT_AGL,
            gimbal_pitch=-90.0, gimbal_yaw=0.0, gimbal_roll=0.0,
            image_width=IMAGE_W, image_height=IMAGE_H,
            focal_length_px=FOCAL_LEN_PX, pixel_size_m=PIXEL_SIZE_M,
            principal_cx=None, principal_cy=None,
            focal_length_x=None, focal_length_y=None,
            epsg=EPSG,
        )
        assert abs(result_legacy.footprint.area - result_none.footprint.area) < 1e-6

    def test_dewarp_gsd_uses_geometric_mean(self):
        """GSD should use sqrt(fx*fy) as effective focal length."""
        result = _nadir_footprint(
            focal_length_x=2200.0,
            focal_length_y=2100.0,
        )
        f_eff = (2200.0 * 2100.0) ** 0.5
        expected_gsd = ALT_AGL / f_eff
        assert result.gsd_m == pytest.approx(expected_gsd, rel=1e-6)

    def test_dewarp_footprint_still_valid(self):
        """Dewarp-corrected footprint should be a valid polygon."""
        result = _nadir_footprint(
            principal_cx=1315.57,
            principal_cy=964.19,
            focal_length_x=2198.57,
            focal_length_y=2203.77,
        )
        assert result.footprint.is_valid
        assert result.footprint.area > 0


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for footprint computation."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_footprint.py")


def test_aligned_capture_footprint_ignores_lens_intrinsics():
    """With a complete NIR CalibratedHMatrix the frame is the designed camera."""
    base = {
        "GpsLatitude": 51.5, "GpsLongitude": 11.9, "RelativeAltitude": 25.0,
        "GimbalPitchDegree": -90.0, "GimbalYawDegree": 0.0, "GimbalRollDegree": 0.0,
        "nir_CalibratedFocalLength": 2170.0,
    }
    lens = {
        "dewarp_fx": 2198.57, "dewarp_fy": 2203.77, "dewarp_cx": 19.57, "dewarp_cy": -7.81,
        "nir_CalibratedOpticalCenterX": 1296.0, "nir_CalibratedOpticalCenterY": 972.0,
    }
    hmat = {f"nir_hmat_{i}": v for i, v in enumerate(np.eye(3).ravel())}
    designed = batch_compute_footprints(pd.DataFrame([base]))[0]
    aligned = batch_compute_footprints(pd.DataFrame([{**base, **lens, **hmat}]))[0]
    unaligned = batch_compute_footprints(pd.DataFrame([{**base, **lens}]))[0]

    assert aligned.footprint.equals_exact(designed.footprint, 1e-6)
    assert not unaligned.footprint.equals_exact(designed.footprint, 0.05)
    assert aligned.gsd_m == pytest.approx(25.0 / 2170.0)

