"""Interactive Leaflet maps: resolved basemap (custom image > online tiles >
none) under either a choropleth plot overlay or the metadata-review
flight-path/plot overlay.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize, to_hex
from nicegui import app, ui

from ui.services.basemap import custom_overlay_png, load_preference, resolve_basemap
from ui.state import BasemapPreference

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)

_PATH_COLOR, _PLOT_COLOR = "#E0592B", "#2F6DB0"


def _attach_basemap(leaflet_map: ui.leaflet, pref: BasemapPreference) -> str | None:
    """Add the resolved basemap layer. Returns a reason string when the map
    ends up with no basemap (caller shows it next to the map)."""
    choice = resolve_basemap(pref)

    if choice.kind == "custom":
        try:
            png, (south, west, north, east) = custom_overlay_png(choice.image_path)
        except Exception as exc:  # noqa: BLE001 — any unusable custom image
            logger.warning("Custom basemap unusable (%s) — falling back online", exc)
            choice = resolve_basemap(BasemapPreference(online_source=pref.online_source))
        else:
            leaflet_map.generic_layer(name="imageOverlay", args=[
                app.add_static_file(local_file=png),
                [[south, west], [north, east]],
            ])
            return None

    if choice.kind == "tile":
        leaflet_map.tile_layer(
            url_template=choice.tile_url,
            options={"maxZoom": 22, "attribution": "Basemap tiles"},
        )
        return None
    return choice.unavailable_reason


def _plot_rings(shapefile: Path | str | None) -> list[list[list[float]]]:
    """Plot-boundary exteriors as [[lat, lon], ...] rings; [] if unreadable."""
    if not shapefile:
        return []
    try:
        # Reuse the pipeline's loader: it accepts the extension-less config path
        # as well as a picked .shp, and normalises the CRS.
        from pipeline.plot_selection import load_plot_boundaries

        gdf = load_plot_boundaries(shapefile).to_crs("EPSG:4326")
    except Exception as exc:  # noqa: BLE001 — a bad shapefile must not kill review
        logger.warning("Plot overlay unavailable (%s)", exc)
        return []
    rings = []
    for geom in gdf.geometry:
        if geom is None:
            continue
        parts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
        for poly in parts:
            rings.append([[lat, lon] for lon, lat in poly.exterior.coords])
    return rings


def render_review_map(
    flight_path: tuple[tuple[float, float], ...],
    shapefile: Path | str | None = None,
    basemap_pref: BasemapPreference | None = None,
    height: str = "h-[360px]",
) -> ui.leaflet | None:
    """Metadata-review map: basemap under the flight path + plot boundaries.

    Renders vector-only with a visible note when no basemap is available
    (offline, no custom image) — FR-011.
    """
    track = [[lat, lon] for lon, lat in flight_path]
    rings = _plot_rings(shapefile)
    pts = track + [p for ring in rings for p in ring]
    if not pts:
        ui.label("No GPS in this date's metadata — map unavailable.") \
            .classes("text-sm text-muted")
        return None

    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    note = ui.label().classes("text-orange-700 text-sm")
    leaflet_map = ui.leaflet(
        center=(sum(lats) / len(lats), sum(lons) / len(lons)), zoom=17,
    ).classes(f"w-full {height}")
    leaflet_map.clear_layers()  # drop the library's built-in default OSM layer

    reason = _attach_basemap(leaflet_map, basemap_pref or load_preference())
    note.set_text(f"⚠ {reason}" if reason else "")

    for ring in rings:
        leaflet_map.generic_layer(name="polygon", args=[
            ring, {"color": _PLOT_COLOR, "weight": 1, "fill": False},
        ])
    if track:
        leaflet_map.generic_layer(name="polyline", args=[
            track, {"color": _PATH_COLOR, "weight": 2, "opacity": 0.9},
        ])
    # The map now shares its row with the DLS chart, so it is laid out at half
    # width after Leaflet has already measured the container. Without
    # invalidateSize it fits bounds against the stale size and clips the long,
    # thin plot block; padding keeps the outermost plots off the edge.
    leaflet_map.run_map_method("invalidateSize")
    leaflet_map.run_map_method(
        "fitBounds", [[min(lats), min(lons)], [max(lats), max(lons)]],
        {"padding": [12, 12]})
    return leaflet_map


def render_plot_map(
    gdf: "gpd.GeoDataFrame",
    value_col: str,
    plot_id_col: str = "plot_id",
    basemap_pref: BasemapPreference | None = None,
    cmap_name: str = "RdYlGn",
) -> ui.leaflet:
    """Render satellite/tile basemap with plot polygons colored by
    ``value_col`` (2nd-98th percentile clip, matching the static
    ndvi_spatial_map.png convention). Returns the ui.leaflet element."""
    wgs84 = gdf.to_crs("EPSG:4326")

    vmin = float(gdf[value_col].quantile(0.02))
    vmax = float(gdf[value_col].quantile(0.98))
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = colormaps[cmap_name]

    minx, miny, maxx, maxy = wgs84.total_bounds  # lon/lat after reprojection
    center = ((miny + maxy) / 2, (minx + maxx) / 2)

    leaflet_map = ui.leaflet(center=center, zoom=18)
    leaflet_map.clear_layers()  # drop the library's built-in default OSM layer

    reason = _attach_basemap(leaflet_map, basemap_pref or load_preference())
    if reason:
        ui.label(f"⚠ {reason}").classes("text-orange-700 text-sm")

    for _, row in wgs84.iterrows():
        value = row[value_col]
        color = to_hex(cmap(norm(value))) if np.isfinite(value) else "#999999"
        geom = row.geometry
        polygons = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polygons:
            latlngs = [[lat, lon] for lon, lat in poly.exterior.coords]
            layer = leaflet_map.generic_layer(name="polygon", args=[
                latlngs,
                {"color": "#000000", "weight": 1, "fillColor": color, "fillOpacity": 0.75},
            ])
            layer.run_method(
                "bindPopup", f"Plot {row[plot_id_col]}<br>{value_col}: {value:.3f}"
            )

    leaflet_map.run_map_method("fitBounds", [[miny, minx], [maxy, maxx]])
    return leaflet_map
