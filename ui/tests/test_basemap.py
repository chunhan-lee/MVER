"""T039 [US4] — basemap resolution priority order (FR-011).

TDD red until BasemapPreference/BasemapChoice (T040) and
ui/services/basemap.py (T041) land.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ui.services import basemap
from ui.services.basemap import custom_overlay_png, resolve_basemap
from ui.state import BasemapChoice, BasemapPreference


def _valid_image(tmp_path: Path) -> Path:
    path = tmp_path / "custom_basemap.png"
    Image.new("RGB", (8, 8), color="white").save(path)
    return path


def _corrupt_image(tmp_path: Path) -> Path:
    path = tmp_path / "corrupt_basemap.png"
    path.write_bytes(b"not a real image")
    return path


def test_custom_basemap_used_when_loadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(basemap, "_tile_reachable", lambda url: True)
    custom = _valid_image(tmp_path)
    pref = BasemapPreference(online_source="esri_satellite", custom_basemap_path=custom)

    choice = resolve_basemap(pref)

    assert choice == BasemapChoice(
        kind="custom", image_path=custom, tile_url=None, unavailable_reason=None,
    )


def test_falls_back_to_online_when_no_custom(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(basemap, "_tile_reachable", lambda url: True)
    pref = BasemapPreference(online_source="osm", custom_basemap_path=None)

    choice = resolve_basemap(pref)

    assert choice.kind == "tile"
    assert choice.image_path is None
    assert choice.unavailable_reason is None
    assert choice.tile_url is not None and "openstreetmap" in choice.tile_url.lower()


def test_esri_satellite_is_default_online_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(basemap, "_tile_reachable", lambda url: True)
    pref = BasemapPreference()

    choice = resolve_basemap(pref)

    assert choice.kind == "tile"
    assert choice.tile_url is not None and "arcgisonline" in choice.tile_url.lower()


def test_unloadable_custom_file_falls_through_to_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(basemap, "_tile_reachable", lambda url: True)
    pref = BasemapPreference(
        online_source="osm", custom_basemap_path=_corrupt_image(tmp_path),
    )

    choice = resolve_basemap(pref)

    assert choice.kind == "tile"
    assert choice.tile_url is not None


def test_missing_custom_file_falls_through_to_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(basemap, "_tile_reachable", lambda url: True)
    pref = BasemapPreference(
        online_source="osm", custom_basemap_path=tmp_path / "does_not_exist.png",
    )

    choice = resolve_basemap(pref)

    assert choice.kind == "tile"


def test_none_when_no_custom_and_online_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(basemap, "_tile_reachable", lambda url: False)
    pref = BasemapPreference(online_source="esri_satellite", custom_basemap_path=None)

    choice = resolve_basemap(pref)

    assert choice.kind == "none"
    assert choice.image_path is None
    assert choice.tile_url is None
    assert choice.unavailable_reason  # non-empty, human-readable


def test_unreachable_online_falls_through_to_none_even_with_bad_custom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(basemap, "_tile_reachable", lambda url: False)
    pref = BasemapPreference(
        online_source="osm", custom_basemap_path=_corrupt_image(tmp_path),
    )

    choice = resolve_basemap(pref)

    assert choice.kind == "none"
    assert choice.unavailable_reason


def _geotiff(tmp_path: Path, n_bands: int = 3) -> Path:
    """A tiny georeferenced raster in EPSG:32632 near 9°E / 45°N."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    path = tmp_path / f"custom_{n_bands}b.tif"
    data = np.arange(n_bands * 8 * 8, dtype="uint16").reshape(n_bands, 8, 8)
    with rasterio.open(
        path, "w", driver="GTiff", height=8, width=8, count=n_bands,
        dtype="uint16", crs="EPSG:32632", transform=from_origin(500000, 5000000, 1, 1),
    ) as dst:
        dst.write(data)
    return path


def test_custom_overlay_png_returns_png_and_wgs84_bounds(tmp_path: Path) -> None:
    png, (south, west, north, east) = custom_overlay_png(_geotiff(tmp_path))

    assert png.exists()
    assert south < north and west < east
    assert 8.0 < west < 10.0 and 44.0 < south < 46.0  # UTM 32N 500000E/5000000N
    with Image.open(png) as img:
        assert img.mode == "RGB" and img.size == (8, 8)


def test_custom_overlay_png_handles_four_band_false_colour(tmp_path: Path) -> None:
    png, _ = custom_overlay_png(_geotiff(tmp_path, n_bands=4))

    assert png.exists()


def test_custom_overlay_png_rejects_ungeoreferenced_image(tmp_path: Path) -> None:
    pytest.importorskip("rasterio")
    with pytest.raises(ValueError):
        custom_overlay_png(_valid_image(tmp_path))


def test_resolve_basemap_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(url: str) -> bool:
        raise OSError("network stack exploded")

    monkeypatch.setattr(basemap, "_tile_reachable", _boom)
    pref = BasemapPreference(online_source="esri_satellite", custom_basemap_path=None)

    choice = resolve_basemap(pref)

    assert choice.kind == "none"
    assert choice.unavailable_reason
