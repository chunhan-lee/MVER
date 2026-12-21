"""Camera detection, the backend switch, and the Altum backend's maths and file grouping."""
import importlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pipeline.cameras import (
    CAMERAS, DJI_M3M, MICASENSE_ALTUM, CameraDetectionError, active_backend, camera_for,
    detect_camera, set_active,
)

footprint = importlib.import_module("pipeline.geolocation.footprint")
meta = importlib.import_module("pipeline.cameras.micasense_altum.metadata")
captures = importlib.import_module("pipeline.cameras.micasense_altum.captures")
height = importlib.import_module("pipeline.cameras.micasense_altum.height")


def _tif(path, make=None):
    """A tiny TIFF, with an EXIF Make when given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("L", (4, 4))
    exif = Image.Exif()
    if make:
        exif[271] = make
    im.save(path, exif=exif)
    return path


@pytest.fixture(autouse=True)
def _reset_camera():
    yield
    set_active(DJI_M3M)


# --- detection ---------------------------------------------------------------------------------

def test_m3m_folder(tmp_path):
    _tif(tmp_path / "DJI_20250506_0001_MS_G.TIF", "DJI")
    _tif(tmp_path / "DJI_20250506_0001_MS_NIR.TIF", "DJI")
    assert detect_camera(tmp_path) is DJI_M3M


@pytest.mark.parametrize("sub", [None, "000"])
def test_altum_folder_flat_or_in_card_folders(tmp_path, sub):
    folder = tmp_path / sub if sub else tmp_path
    _tif(folder / "IMG_0001_1.tif", "MicaSense")
    assert detect_camera(tmp_path) is MICASENSE_ALTUM


def test_empty_or_missing_folder_is_not_recognised(tmp_path):
    assert detect_camera(tmp_path) is None
    assert detect_camera(tmp_path / "nothing") is None
    assert camera_for({}, tmp_path) is DJI_M3M   # the M3M is the default


def test_mixed_folder_is_an_error(tmp_path):
    _tif(tmp_path / "DJI_20250506_0001_MS_G.TIF", "DJI")
    _tif(tmp_path / "000" / "IMG_0001_1.tif", "MicaSense")
    with pytest.raises(CameraDetectionError, match="own folder"):
        detect_camera(tmp_path)


def test_exif_make_contradicting_the_file_names_is_an_error(tmp_path):
    _tif(tmp_path / "IMG_0001_1.tif", "DJI")
    with pytest.raises(CameraDetectionError, match="EXIF Make"):
        detect_camera(tmp_path)


def test_unreadable_header_keeps_the_file_name_guess(tmp_path):
    (tmp_path / "IMG_0001_1.tif").write_bytes(b"not a tiff")
    assert detect_camera(tmp_path) is MICASENSE_ALTUM


def test_config_overrides_detection(tmp_path):
    _tif(tmp_path / "IMG_0001_1.tif", "MicaSense")
    assert camera_for({"sensor": {"camera": "dji_m3m"}}, tmp_path) is DJI_M3M
    assert camera_for({"sensor": {"camera": "auto"}}, tmp_path) is MICASENSE_ALTUM
    with pytest.raises(CameraDetectionError, match="sensor.camera"):
        camera_for({"sensor": {"camera": "gopro"}}, tmp_path)


def test_set_active_switches_the_backend_and_the_band_columns():
    from pipeline.vi_calculation import aggregator

    assert active_backend() is None
    default = list(aggregator._BAND_ORDER)
    set_active(MICASENSE_ALTUM)
    assert active_backend().__name__ == "pipeline.cameras.micasense_altum"
    assert CAMERAS["micasense_altum"] is MICASENSE_ALTUM
    set_active(DJI_M3M)
    assert active_backend() is None and aggregator._BAND_ORDER == default


# --- Altum backend -------------------------------------------------------------------------------

def _mainline_rotation(yaw, pitch, roll):
    return footprint._rotation_cam_to_enu(yaw, pitch, roll)


@pytest.mark.parametrize("yaw,pitch,roll", [(0, -90, 0), (30, -83, 4), (200, -80, -7), (-120, -85, 12), (359, -89.5, 0)])
def test_dji_angles_reproduce_the_rotation(yaw, pitch, roll):
    R = _mainline_rotation(yaw, pitch, roll)
    again = _mainline_rotation(*meta.dji_angles(R))
    assert np.allclose(R, again, atol=1e-9)


def test_dji_angles_off_nadir_is_the_real_tilt():
    R = meta.rotation_enu(20.0, 5.0, 6.0, meta.Attitude())
    _, pitch, _ = meta.dji_angles(R)
    assert abs(90 + pitch) == pytest.approx(captures.tilt_deg(5.0, 6.0), abs=1e-6)


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (178, 6, 0), (-2, -3, 5), (91, 12, -8), (250, -7, 4)])
def test_configured_attitude_is_the_pix4d_definition(yaw, pitch, roll):
    """The XMP tags are in Pix4D's ``Camera`` namespace, so Pix4D's definition applies.

    Pix4D, "Yaw, Pitch, Roll and Omega, Phi, Kappa angles and conversion" (2021):
    ``C_nb = Rz(yaw) Ry(pitch) Rx(roll)`` body (front, right, down) -> NED, and a camera looking
    down with the image top towards the body front.
    """
    c, s = np.cos(np.radians([yaw, pitch, roll])), np.sin(np.radians([yaw, pitch, roll]))
    rz = np.array([[c[0], -s[0], 0], [s[0], c[0], 0], [0, 0, 1]])
    ry = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
    rx = np.array([[1, 0, 0], [0, c[2], -s[2]], [0, s[2], c[2]]])
    ned_to_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    cam_to_body = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])   # camera is x right, y down, z forward
    expected = ned_to_enu @ rz @ ry @ rx @ cam_to_body
    conv = meta.Attitude(yaw_sign=1, yaw_offset=0, pitch_sign=1, roll_sign=-1, roll_first=False)
    assert np.allclose(meta.rotation_enu(yaw, pitch, roll, conv), expected, atol=1e-9)


def test_list_captures_keeps_complete_captures_and_numbers_folders(tmp_path):
    for folder, n in (("000", 2), ("001", 1)):
        (tmp_path / folder).mkdir()
        for band in range(1, 8):
            (tmp_path / folder / f"IMG_{n:04d}_{band}.tif").touch()
    (tmp_path / "000" / "IMG_0009_1.tif").touch()   # a capture with one band only
    assert list(captures.list_captures(tmp_path)) == ["0002", "10001"]


def test_pan_referenced_alignment_is_returned_on_the_nir_grid():
    """Band -> Pan maps are re-expressed as band -> NIR, and Pan gets the inverse of NIR's map."""
    align = importlib.import_module("pipeline.cameras.micasense_altum.alignment")
    shift = lambda dx, dy: np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])   # noqa: E731
    out = align.to_nir({"NIR": shift(3, -1), "Red": shift(5, 4)}, "Pan")
    assert set(out) == {"Red", "Pan"}
    assert np.allclose(out["Red"], shift(2, 5))
    assert np.allclose(out["Pan"], shift(-3, 1))


def test_plot_scale_recovers_the_ratio_of_detected_to_projected_spacing():
    """A grid detected 4 % larger than projected, shifted and slightly rotated: scale 1.04."""
    rows = []
    turn = 1.04 * np.exp(1j * 0.02)
    for cap in range(12):
        for row in range(2):
            for col in range(4):
                z = complex(100 + 130 * col, 300 + 600 * row)
                w = turn * z + complex(40, -70)
                rows.append((cap, col, "matched", 1.0, z.real, z.imag, w.real, w.imag))
    trace = pd.DataFrame(rows, columns=["capture_idx", "COL", "origin", "visible_ratio",
                                        "gps_cx", "gps_cy", "cor_cx", "cor_cy"])
    scale, n = height.mver_scale(trace)
    assert n == 12 and scale == pytest.approx(1.04, abs=1e-9)


def test_classify_uses_the_airframe_heading_when_the_camera_records_one():
    """Altum: the gimbal-yaw column holds a constant, the flight lines follow ``xmp_yaw``."""
    from pipeline.ml_canopy.flight_classify import classify_captures

    yaws = [90.0] * 6 + [180.0] * 3 + [270.0] * 6          # out, short turn, back
    df = pd.DataFrame({"capture_idx": [f"{i:04d}" for i in range(15)],
                       "GimbalYawDegree": [0.0] * 15, "xmp_yaw": yaws})
    out = classify_captures(df, line_heading_deg=90.0)
    assert out["is_inline"].tolist() == [True] * 6 + [False] * 3 + [True] * 6
    assert not classify_captures(df.drop(columns="xmp_yaw"), line_heading_deg=90.0)["is_inline"].any()


# --- dispatch ------------------------------------------------------------------------------------

def test_the_run_itself_detects_the_camera(tmp_path):
    """The UI runs the pipeline in a spawned process, so the switch lives in run_pipeline_for_date."""
    import run_pipeline as base
    from pipeline.cameras import active_camera

    raw = tmp_path / "2026-06-25"
    _tif(raw / "000" / "IMG_0001_1.tif", "MicaSense")
    cfg = base.load_config(base.Path(base.__file__).parent / "config.yaml")
    base.run_pipeline_for_date(cfg, "20260625", [1], tmp_path / "out", dry_run=True, raw_dir_override=raw)
    assert active_camera() is MICASENSE_ALTUM
    _tif(raw / "DJI_20260625_0001_MS_G.TIF", "DJI")
    result = base.run_pipeline_for_date(cfg, "20260625", [1], tmp_path / "out", dry_run=True, raw_dir_override=raw)
    assert "own folder" in result["error"]   # mixed folder stops the run, no guessing


def test_step1_is_routed_to_the_backend(tmp_path, monkeypatch):
    import run_pipeline as base

    raw = tmp_path / "2026-06-25"
    _tif(raw / "IMG_0001_1.tif", "MicaSense")
    seen = {}
    backend = importlib.import_module("pipeline.cameras.micasense_altum")
    monkeypatch.setattr(backend, "step1", lambda cfg, raw_dir, out, progress=None: seen.setdefault("raw", raw_dir)
                        or pd.DataFrame())
    base.run_step_1({"sensor": {}}, raw, tmp_path / "out")
    assert seen["raw"] == raw
