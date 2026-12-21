"""Basemap resolution + tool-level preference persistence (FR-011/FR-012).

Priority order: researcher-supplied custom image (if loadable) > preferred
online XYZ tile source (if reachable) > none (vector overlay only).
"""
from __future__ import annotations

import hashlib
import logging
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from ui.services.config import UI_SETTINGS_PATH, read_ui_settings, update_ui_settings
from ui.state import BasemapChoice, BasemapPreference

logger = logging.getLogger(__name__)

_SETTINGS_PATH = UI_SETTINGS_PATH
_PNG_CACHE_DIR = Path(tempfile.gettempdir()) / "mver_ui_basemap"

_TILE_URLS: dict[str, str] = {
    "esri_satellite": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}"
    ),
    "osm": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}


def _is_loadable_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _tile_reachable(url_template: str, timeout: float = 2.0) -> bool:
    sample = url_template.format(z=0, x=0, y=0)
    req = urllib.request.Request(sample, headers={"User-Agent": "mver-ui"})
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def resolve_basemap(pref: BasemapPreference) -> BasemapChoice:
    """Custom image (if loadable) > online tile source (if reachable) > none.
    Never raises — any failure (bad file, DNS, timeout) degrades to the next
    tier in the priority order."""
    if pref.custom_basemap_path is not None:
        try:
            loadable = _is_loadable_image(pref.custom_basemap_path)
        except Exception:
            loadable = False
        if loadable:
            return BasemapChoice(
                kind="custom", image_path=pref.custom_basemap_path,
                tile_url=None, unavailable_reason=None,
            )

    url = _TILE_URLS[pref.online_source]
    try:
        reachable = _tile_reachable(url)
    except Exception:
        reachable = False
    if reachable:
        return BasemapChoice(
            kind="tile", image_path=None, tile_url=url, unavailable_reason=None,
        )

    return BasemapChoice(
        kind="none", image_path=None, tile_url=None,
        unavailable_reason="basemap unavailable — no custom image and the "
                            "online imagery source could not be reached",
    )


def _stretch(band: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    lo, hi = np.nanpercentile(band, [lo_pct, hi_pct])
    if hi - lo < 1e-9:
        return np.zeros_like(band)
    return np.clip((band - lo) / (hi - lo), 0, 1)


def custom_overlay_png(
    image_path: Path, max_px: int = 2048,
) -> tuple[Path, tuple[float, float, float, float]]:
    """Render a georeferenced custom basemap to a browser-displayable PNG.

    Returns ``(png_path, (south, west, north, east))`` in WGS84, ready for
    Leaflet's ``imageOverlay``. Raises for unreadable or non-georeferenced
    input — a browser can only place an image that carries a CRS, so callers
    fall back to the online source. Band choice matches
    ``visualization._render_basemap``: 4+ bands → false-colour NIR-R-G,
    3 → true colour, else greyscale.
    """
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(image_path) as src:
        if src.crs is None:
            raise ValueError("image has no CRS (not georeferenced)")
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        bounds = (south, west, north, east)
        key = hashlib.md5(
            f"{image_path}|{src.width}x{src.height}|{max_px}".encode()
        ).hexdigest()[:12]
        png = _PNG_CACHE_DIR / f"basemap_{key}.png"
        if png.exists() and png.stat().st_mtime >= Path(image_path).stat().st_mtime:
            return png, bounds
        # Basemap GeoTIFFs run to hundreds of MB — decimate on read.
        scale = min(1.0, max_px / max(src.width, src.height))
        shape = (max(1, int(src.height * scale)), max(1, int(src.width * scale)))
        idx = (4, 2, 1) if src.count >= 4 else (1, 2, 3) if src.count == 3 else (1, 1, 1)
        channels = [src.read(i, out_shape=shape).astype(np.float32) for i in idx]

    rgb = np.stack([_stretch(c) for c in channels], axis=-1)
    _PNG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(png)
    logger.info("Custom basemap rendered → %s", png)
    return png, bounds


def load_preference(settings_path: Path | None = None) -> BasemapPreference:
    """Read the tool-level basemap preference; defaults if absent/invalid."""
    data = read_ui_settings(settings_path or _SETTINGS_PATH)
    try:
        custom = data.get("custom_basemap_path")
        return BasemapPreference(
            online_source=data.get("online_source", "esri_satellite"),
            custom_basemap_path=Path(custom) if custom else None,
        )
    except Exception:
        logger.warning("Failed to read basemap settings — using defaults")
        return BasemapPreference()


def save_preference(pref: BasemapPreference, settings_path: Path | None = None) -> Path:
    """Persist the tool-level basemap preference; returns the settings path.

    Merges into the shared settings file — other sections' keys (e.g. the panel
    albedo CSV) must survive a basemap save.
    """
    path = update_ui_settings(
        {
            "online_source": pref.online_source,
            "custom_basemap_path": (
                str(pref.custom_basemap_path) if pref.custom_basemap_path else None
            ),
        },
        settings_path or _SETTINGS_PATH,
    )
    logger.info("Saved basemap preference → %s", path)
    return path
