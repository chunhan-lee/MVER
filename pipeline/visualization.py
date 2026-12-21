"""
pipeline/visualization.py
==============================
Pipeline-level visualization utilities for ``--visualize`` mode.

Generates diagnostic figures for each pipeline step and saves them
to ``results/{date}/figures/``.

Figures produced
----------------
Step 2 — Calibration:
    - calibration_pipeline.png    : Empirical line slope + panel albedo per band.
    - panel_detection.png         : Panel CV%, pixel count, X_rel mean per band.
    - dls_irradiance.png          : DLS irradiance across captures per band.
    - band_alignment.png           : Checkerboard (NIR vs each band) + NaN border map (aligned space).

Step 3 — Geolocation:
    - footprint_map.png           : All capture footprints overlaid on plot boundaries.
    - vza_histogram.png           : VZA distribution for all captures.
    - gsd_histogram.png           : GSD distribution for retained captures.

Step 4 — Plot Selection:
    - spatial_matches_map.png     : Plots coloured by n_qualified captures.
    - nadir_distance_map.png      : Plots coloured by nadir distance.
    - representative_footprint_density_map.png : Capture footprints coloured by representative plot count.
    - observation_angle_histogram.png : Observation angle distribution.

Step 5+6 — Extraction & VI:
    - violin_reflectance_ndvi.png : Violin plot for reflectance and NDVI (Output D).
    - ndvi_spatial_map.png        : Per-plot NDVI spatial distribution.

Step 7 — QC:
    - qc_ndvi_heatmap.png        : NDVI heatmap.
    - qc_problem_map.png         : QC problem map.
    - qc_reflectance_quality.png : Per-band reflectance quality.
    - qc_summary_dashboard.png   : QC dashboard.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from pipeline.outlier_filter import replace_outliers_with_nan

try:
    import geopandas as gpd
    _HAS_GEOPANDAS = True
except ImportError:
    _HAS_GEOPANDAS = False

try:
    import rasterio
    _HAS_RASTERIO = True
except ImportError:
    _HAS_RASTERIO = False

logger = logging.getLogger(__name__)

__all__ = [
    "generate_step2_figures",
    "generate_step3_figures",
    "generate_step4_figures",
    "generate_step56_figures",
    "generate_step7_figures",
    "generate_all_figures",
    "_render_basemap",
]

_BAND_ORDER = ["Green", "Red", "RedEdge", "NIR"]
_BAND_COLORS = {
    "Green": "#27ae60",
    "Red": "#c0392b",
    "RedEdge": "#e67e22",
    "NIR": "#2c3e50",
}

# Unified font-size constants.  All figure functions use these values so
# that text appears visually consistent across the HTML report regardless
# of per-figure pixel dimensions.
_AXES_TITLE_FS: int = 10   # axes / subplot title
_SUPTITLE_FS: int = 12     # figure-level suptitle
_AXIS_LABEL_FS: int = 10   # x/y axis labels
_ANNO_FS: int = 9          # in-plot value annotations


# =====================================================================
# Map figure helpers
# =====================================================================


def _create_map_figure(
    ref_gdf: Optional["gpd.GeoDataFrame"],
    base_width: float = 10.0,
    max_height: float = 15.0,
    pad_pct: float = 0.03,
) -> tuple:
    """Create a figure sized to match the data extent aspect ratio.

    Avoids large left/right whitespace introduced by ``set_aspect('equal')``
    when the figure dimensions do not match the map's geographic aspect ratio.

    Args:
        ref_gdf: GeoDataFrame used to compute bounds (may be None).
        base_width: Figure width in inches.
        max_height: Maximum figure height in inches.
        pad_pct: Fractional padding added to each side of the bounds.

    Returns:
        ``(fig, ax)`` ready for geographic plotting.
    """
    if ref_gdf is not None and _HAS_GEOPANDAS and hasattr(ref_gdf, "total_bounds"):
        try:
            minx, miny, maxx, maxy = ref_gdf.total_bounds
            px = (maxx - minx) * pad_pct
            py = (maxy - miny) * pad_pct
            dx = (maxx - minx) + 2 * px
            dy = (maxy - miny) + 2 * py
            ratio = dy / dx if dx > 0 else 1.0
            fig_height = min(base_width * ratio, max_height)
            return plt.subplots(figsize=(base_width, fig_height))
        except Exception:
            pass
    return plt.subplots(figsize=(base_width, base_width))


def _apply_tight_map_limits(
    ax: plt.Axes,
    ref_gdf: Optional["gpd.GeoDataFrame"],
    pad_pct: float = 0.03,
) -> None:
    """Set axis limits to the GeoDataFrame total bounds with padding.

    Call this *after* all ``GeoDataFrame.plot()`` calls to enforce tight
    geographic limits (geopandas often widens limits slightly during
    plotting).  Combined with ``set_aspect('equal')`` on a proportionally
    sized figure, this minimises blank whitespace inside the axes.

    Args:
        ax: Target axes.
        ref_gdf: GeoDataFrame used to compute bounds.
        pad_pct: Fractional padding added to each side.
    """
    if ref_gdf is None or not _HAS_GEOPANDAS or not hasattr(ref_gdf, "total_bounds"):
        return
    try:
        minx, miny, maxx, maxy = ref_gdf.total_bounds
        px = (maxx - minx) * pad_pct
        py = (maxy - miny) * pad_pct
        ax.set_xlim(minx - px, maxx + px)
        ax.set_ylim(miny - py, maxy + py)
    except Exception:
        pass


# =====================================================================
# Basemap helper
# =====================================================================


def _render_basemap(
    ax: plt.Axes,
    basemap_path: Optional[Path],
    *,
    pct_lo: float = 2.0,
    pct_hi: float = 98.0,
) -> bool:
    """Render a basemap onto *ax*.

    Supports two basemap formats:
    - **3-band RGB** (uint8/uint16): rendered directly as true-colour.
    - **4+ band multispectral** (G, R, RE, NIR): rendered as false-colour
      NIR-Red-Green composite matching DJI M3M layout.

    Args:
        ax: Matplotlib axes.
        basemap_path: Path to a GeoTIFF basemap file.
            If *None* or the file does not exist, rendering is skipped.
        pct_lo: Lower percentile for contrast stretch (default 2.0).
        pct_hi: Upper percentile for contrast stretch (default 98.0).

    Returns:
        True if basemap was rendered, False otherwise.
    """
    if basemap_path is None or not Path(basemap_path).exists():
        return False
    if not _HAS_RASTERIO:
        logger.debug("rasterio unavailable — skipping basemap rendering.")
        return False

    try:
        with rasterio.open(basemap_path) as src:
            n_bands = src.count
            extent = [
                src.bounds.left, src.bounds.right,
                src.bounds.bottom, src.bounds.top,
            ]

            if n_bands >= 4:
                # 4+ band multispectral: false-colour NIR-Red-Green
                channels = [
                    src.read(4).astype(np.float32),  # NIR
                    src.read(2).astype(np.float32),  # Red
                    src.read(1).astype(np.float32),  # Green
                ]
                logger.debug("Basemap: %d bands → false-colour NIR-R-G", n_bands)
            elif n_bands == 3:
                # 3-band RGB: read directly as R-G-B
                channels = [
                    src.read(1).astype(np.float32),  # R
                    src.read(2).astype(np.float32),  # G
                    src.read(3).astype(np.float32),  # B
                ]
                logger.debug("Basemap: 3 bands → true-colour RGB")
            else:
                logger.warning(
                    "Basemap has %d band(s) — unsupported.", n_bands,
                )
                return False

        def _norm(band: np.ndarray) -> np.ndarray:
            lo = np.nanpercentile(band, pct_lo)
            hi = np.nanpercentile(band, pct_hi)
            if hi - lo < 1e-9:
                return np.zeros_like(band)
            return np.clip((band - lo) / (hi - lo), 0, 1)

        rgb = np.stack([_norm(ch) for ch in channels], axis=-1)
        ax.imshow(
            rgb, extent=extent, origin="upper",
            aspect="equal", zorder=0, interpolation="bilinear",
        )
        logger.debug("Basemap rendered from %s", basemap_path)
        return True

    except Exception as exc:
        logger.warning("Basemap rendering failed: %s", exc)
        return False


# =====================================================================
# Step 2: Radiometric Calibration Figures
# =====================================================================


def generate_step2_figures(
    calib_coeffs: dict,
    metadata_df: "pd.DataFrame",
    fig_dir: Path,
    panel_paths: Optional[dict[str, dict[str, Path]]] = None,
    reflectance_dict: Optional[dict[str, dict[str, np.ndarray]]] = None,
    override_masks: Optional[dict[str, np.ndarray]] = None,
    panel_irradiance: Optional[dict[str, dict[str, float]]] = None,
) -> list[Path]:
    """Generate Step 2 radiometric calibration figures.

    Args:
        calib_coeffs: {band_name: PanelCalibResult} calibration results.
        metadata_df: Metadata DataFrame with per-band Irradiance columns.
        fig_dir: Output directory for figures.
        panel_paths: Optional {"before": {band: Path}, "after": {band: Path}}
            for panel crop figures.
        reflectance_dict: Optional reflectance arrays per capture used for
            alignment checkerboard (expects calibrated + aligned arrays).
        override_masks: Optional {band: mask} — the UI-confirmed boxes for
            the selected panel capture.
        panel_irradiance: Optional panel-vs-flight DLS irradiance comparison,
            drawn onto the DLS figure as reference lines.

    Returns:
        List of saved figure paths.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Figure 1: Calibration pipeline summary (slope + albedo per band)
    try:
        path = _plot_calibration_pipeline(calib_coeffs, fig_dir)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Calibration pipeline figure failed: %s", exc)

    # Figure 2: Panel detection summary (CV + pixel count)
    try:
        path = _plot_panel_detection(calib_coeffs, fig_dir)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Panel detection figure failed: %s", exc)

    # Figure 3: DLS irradiance across captures per band
    try:
        path = _plot_dls_irradiance(metadata_df, fig_dir, panel_irradiance)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("DLS irradiance figure failed: %s", exc)

    # Figure 4: Dewarp displacement field (from metadata, no raw images)
    try:
        path = _plot_dewarp_displacement(metadata_df, fig_dir)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Dewarp displacement figure failed: %s", exc)

    # Figure 5: Vignette correction gain maps (from metadata)
    try:
        path = _plot_vignette_gain_maps(metadata_df, fig_dir)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Vignette gain maps figure failed: %s", exc)

    # Figure 6: Panel crops with detection overlay
    if panel_paths:
        try:
            path = _plot_panel_crops(panel_paths, calib_coeffs, fig_dir, override_masks)
            if path:
                saved.append(path)
        except Exception as exc:
            logger.warning("Panel crops figure failed: %s", exc)

    # Figure 7: Band alignment NMI + checkerboard overlay
    try:
        path = _plot_band_alignment(
            metadata_df=metadata_df,
            reflectance_dict=reflectance_dict,
            fig_dir=fig_dir,
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Band alignment figure failed: %s", exc)

    logger.info("Step 2 figures: %d saved to %s", len(saved), fig_dir)
    return saved


def _plot_calibration_pipeline(
    calib_coeffs: dict,
    fig_dir: Path,
) -> Optional[Path]:
    """Calibration summary: empirical line slope and panel albedo per band."""
    if not calib_coeffs:
        return None

    bands = [b for b in _BAND_ORDER if b in calib_coeffs]
    if not bands:
        return None

    slopes = [calib_coeffs[b].slope for b in bands]
    albedos = [calib_coeffs[b].panel_albedo for b in bands]
    colors = [_BAND_COLORS.get(b, "#3498db") for b in bands]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Empirical line slope per band
    bars1 = ax1.bar(bands, slopes, color=colors, edgecolor="black", alpha=0.85)
    ax1.set_ylabel("Empirical Line Slope", fontsize=_AXIS_LABEL_FS)
    ax1.set_title("Calibration Slope per Band", fontsize=_AXES_TITLE_FS)
    for bar, val in zip(bars1, slopes):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{val:.4f}", ha="center", va="bottom", fontsize=_ANNO_FS,
        )

    # Right: Panel albedo per band
    bars2 = ax2.bar(bands, albedos, color=colors, edgecolor="black", alpha=0.85)
    ax2.set_ylabel("Panel Albedo", fontsize=_AXIS_LABEL_FS)
    ax2.set_title("Reference Panel Albedo per Band", fontsize=_AXES_TITLE_FS)
    ax2.set_ylim(0, max(albedos) * 1.3 if albedos else 1.0)
    for bar, val in zip(bars2, albedos):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{val:.4f}", ha="center", va="bottom", fontsize=_ANNO_FS,
        )

    plt.tight_layout()
    out_path = fig_dir / "calibration_pipeline.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _plot_panel_detection(
    calib_coeffs: dict,
    fig_dir: Path,
) -> Optional[Path]:
    """Panel detection summary: CV% and pixel count per band."""
    if not calib_coeffs:
        return None

    bands = [b for b in _BAND_ORDER if b in calib_coeffs]
    if not bands:
        return None

    cvs = [calib_coeffs[b].panel_cv_pct for b in bands]
    pixel_counts = [calib_coeffs[b].panel_pixel_count for b in bands]
    x_rel_means = [calib_coeffs[b].panel_x_rel_mean for b in bands]
    colors = [_BAND_COLORS.get(b, "#3498db") for b in bands]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel CV%
    bars0 = axes[0].bar(bands, cvs, color=colors, edgecolor="black", alpha=0.85)
    axes[0].set_ylabel("CV [%]", fontsize=_AXIS_LABEL_FS)
    axes[0].set_title("Panel Region CV%", fontsize=_AXES_TITLE_FS)
    axes[0].axhline(5.0, color="red", ls="--", lw=1, label="5% threshold")
    axes[0].legend(fontsize=8)
    for bar, val in zip(bars0, cvs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{val:.1f}%", ha="center", va="bottom", fontsize=_ANNO_FS,
        )

    # Panel pixel count
    bars1 = axes[1].bar(
        bands, pixel_counts, color=colors, edgecolor="black", alpha=0.85,
    )
    axes[1].set_ylabel("Pixel Count", fontsize=_AXIS_LABEL_FS)
    axes[1].set_title("Panel Detection: Pixel Count", fontsize=_AXES_TITLE_FS)
    for bar, val in zip(bars1, pixel_counts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            str(val), ha="center", va="bottom", fontsize=_ANNO_FS,
        )

    # Panel X_rel mean
    bars2 = axes[2].bar(
        bands, x_rel_means, color=colors, edgecolor="black", alpha=0.85,
    )
    axes[2].set_ylabel("X_rel Mean", fontsize=_AXIS_LABEL_FS)
    axes[2].set_title("Panel DLS-Corrected Reflectance", fontsize=_AXES_TITLE_FS)
    for bar, val in zip(bars2, x_rel_means):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{val:.4f}", ha="center", va="bottom", fontsize=_ANNO_FS,
        )

    plt.tight_layout()
    out_path = fig_dir / "panel_detection.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _plot_dls_irradiance(
    metadata_df: "pd.DataFrame",
    fig_dir: Path,
    panel_irradiance: Optional[dict[str, dict[str, float]]] = None,
) -> Optional[Path]:
    """DLS irradiance per band across all captures.

    Args:
        metadata_df: Metadata with per-band ``*_Irradiance`` columns.
        fig_dir: Output directory.
        panel_irradiance: Optional ``{band: {"panel", "flight_median",
            "ratio", "suspect"}}`` from the panel/flight comparison. Each
            band's panel reading is drawn as a dashed horizontal line so it
            can be read against the flight trace directly; a panel reading
            far off the flight trace is called out on the figure, because it
            rescales that band's reflectance by the ratio between them.
    """
    # Map band names to metadata column prefixes
    band_prefix_map = {
        "Green": "green",
        "Red": "red",
        "RedEdge": "re",
        "NIR": "nir",
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    has_data = False

    for band_name in _BAND_ORDER:
        prefix = band_prefix_map.get(band_name)
        if prefix is None:
            continue
        col = f"{prefix}_Irradiance"
        if col not in metadata_df.columns:
            continue
        vals = metadata_df[col].dropna().values
        if len(vals) == 0:
            continue
        has_data = True
        x = np.arange(len(vals))
        ax.plot(
            x, vals,
            color=_BAND_COLORS.get(band_name, "#3498db"),
            label=band_name, linewidth=1.2, alpha=0.85,
        )

    if not has_data:
        plt.close(fig)
        return None

    suspect_bands: list[str] = []
    overridden = any(
        float((e or {}).get("overridden", 0.0))
        for e in (panel_irradiance or {}).values()
    )
    for band_name in _BAND_ORDER:
        entry = (panel_irradiance or {}).get(band_name)
        if not entry:
            continue
        ax.axhline(
            float(entry["panel"]),
            color=_BAND_COLORS.get(band_name, "#3498db"),
            linestyle="--", linewidth=1.0, alpha=0.75,
            label=f"{band_name} panel ({float(entry['panel']):.0f})",
        )
        if float(entry.get("suspect", 0.0)):
            suspect_bands.append(
                f"{band_name} {float(entry['ratio']):.1f}x"
            )

    ax.set_xlabel("Capture Index", fontsize=_AXIS_LABEL_FS)
    ax.set_ylabel("DLS Irradiance", fontsize=_AXIS_LABEL_FS)
    title = "DLS Irradiance Across Captures (All Bands)"
    if panel_irradiance:
        # Name the capture actually used. The rejected candidates are listed in
        # the run log, not drawn here — plotting all of them would read as
        # though all of them contributed to the calibration.
        entry = next(iter(panel_irradiance.values()), {})
        sel = str(entry.get("capture_key", ""))
        n = int(float(entry.get("n_candidates", 0)))
        title += "\ndashed = panel capture reading"
        if sel:
            title += f" ({sel}" + (f", selected from {n} candidates)"
                                   if n > 1 else ")")
    ax.set_title(title, fontsize=_AXES_TITLE_FS)
    ax.legend(fontsize=8, ncol=2 if panel_irradiance else 1)
    if suspect_bands:
        note = (
            "); replaced by the flight median, so the reflectance here is "
            "corrected -- see DLS_OVERRIDE_WARNING.txt."
            if overridden else
            "). Reflectance for these bands is scaled by that factor."
        )
        ax.text(
            0.5, -0.16,
            "WARNING: panel DLS reading disagrees with the flight ("
            + ", ".join(suspect_bands)
            + note,
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.5, color="#c0392b", fontweight="bold", wrap=True,
        )
    plt.tight_layout()

    out_path = fig_dir / "dls_irradiance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


# --- Band prefix map (shared by diagnostic figures) ---
_BAND_PREFIX_MAP = {
    "Green": "green",
    "Red": "red",
    "RedEdge": "re",
    "NIR": "nir",
}

# M3M multispectral image dimensions
_IMG_HEIGHT, _IMG_WIDTH = 1944, 2592


def _plot_dewarp_displacement(
    metadata_df: "pd.DataFrame",
    fig_dir: Path,
) -> Optional[Path]:
    """Lens distortion displacement magnitude for all 4 bands.

    Computes pixel displacement field from DewarpData and
    CalibratedOpticalCenter per band without loading raw images.
    """
    try:
        from pipeline.calibration.dewarp import build_dewarp_maps
    except ImportError:
        logger.warning("dewarp module unavailable — skipping displacement figure.")
        return None

    row = metadata_df.iloc[0]

    # Extract common DewarpData (shared across bands)
    dewarp_keys = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
    dewarp_params: dict[str, float] = {}
    for k in dewarp_keys:
        val = row.get(f"dewarp_{k}")
        if val is None:
            logger.warning("Missing dewarp_%s — skipping displacement figure.", k)
            return None
        dewarp_params[k] = float(val)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, band in enumerate(_BAND_ORDER):
        ax = axes[idx // 2, idx % 2]
        prefix = _BAND_PREFIX_MAP[band]
        cx = row.get(f"{prefix}_CalibratedOpticalCenterX")
        cy = row.get(f"{prefix}_CalibratedOpticalCenterY")

        if cx is None or cy is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            ax.set_title(band)
            continue

        map1, map2 = build_dewarp_maps(
            dewarp_params, float(cx), float(cy), _IMG_HEIGHT, _IMG_WIDTH,
        )
        cols = np.arange(_IMG_WIDTH, dtype=np.float32)
        rows_arr = np.arange(_IMG_HEIGHT, dtype=np.float32)
        xx, yy = np.meshgrid(cols, rows_arr)
        dx = xx - map1
        dy = yy - map2
        mag = np.sqrt(dx**2 + dy**2)

        # Display at 1/4 resolution for speed
        thumb = mag[::4, ::4]
        im = ax.imshow(thumb, cmap="inferno", origin="upper", aspect="equal")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03, label="[px]")
        ax.set_title(
            f"{band} — max={mag.max():.2f} px, mean={mag.mean():.2f} px",
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle("Lens Distortion Displacement Field (Dewarp)", fontsize=_SUPTITLE_FS)
    plt.tight_layout()
    out_path = fig_dir / "dewarp_displacement.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _plot_vignette_gain_maps(
    metadata_df: "pd.DataFrame",
    fig_dir: Path,
) -> Optional[Path]:
    """Vignette correction gain maps for all 4 bands.

    Builds gain maps from VignettingData and CalibratedOpticalCenter
    stored in the metadata DataFrame.
    """
    try:
        from pipeline.calibration.vignette import build_vignette_map
    except ImportError:
        logger.warning("vignette module unavailable — skipping gain map figure.")
        return None

    row = metadata_df.iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    has_any = False

    for idx, band in enumerate(_BAND_ORDER):
        ax = axes[idx // 2, idx % 2]
        prefix = _BAND_PREFIX_MAP[band]

        # Extract 6 vignette coefficients
        coeffs: list[float] = []
        for ki in range(6):
            val = row.get(f"{prefix}_vignette_k{ki}")
            if val is None:
                break
            coeffs.append(float(val))

        cx = row.get(f"{prefix}_CalibratedOpticalCenterX")
        cy = row.get(f"{prefix}_CalibratedOpticalCenterY")

        if len(coeffs) != 6 or cx is None or cy is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            ax.set_title(band)
            continue

        vmap = build_vignette_map(
            coeffs=coeffs, center_x=float(cx), center_y=float(cy),
            height=_IMG_HEIGHT, width=_IMG_WIDTH,
        )
        has_any = True

        # Display at 1/4 resolution
        thumb = vmap[::4, ::4]
        im = ax.imshow(
            thumb, cmap="RdYlGn",
            vmin=float(vmap.min()), vmax=float(vmap.max()),
            origin="upper", aspect="equal",
        )
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03, label="Gain factor")
        ax.set_title(
            f"{band} — min={vmap.min():.4f}, "
            f"centre≈{vmap[_IMG_HEIGHT // 2, _IMG_WIDTH // 2]:.4f}, "
            f"max={vmap.max():.4f}",
            fontsize=10,
        )
        ax.axis("off")

    if not has_any:
        plt.close(fig)
        return None

    fig.suptitle("Vignette Correction Gain Maps", fontsize=_SUPTITLE_FS)
    plt.tight_layout()
    out_path = fig_dir / "vignette_gain_maps.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _plot_panel_crops(
    panel_paths: Optional[dict[str, dict[str, Path]]],
    calib_coeffs: dict,
    fig_dir: Path,
    override_masks: Optional[dict[str, np.ndarray]] = None,
) -> Optional[Path]:
    """Panel detection crops with mask overlay for the selected panel capture.

    Shows the detected panel region for each band, with green contour
    outline and calibration statistics overlay.

    Args:
        panel_paths: {capture label: {band: Path}} — one capture is used.
        calib_coeffs: {band_name: PanelCalibResult}.
        fig_dir: Output directory.
        override_masks: {band: mask} — the UI-confirmed box for that capture.
            Boxes are drawn on one photo; never reuse them for another.
    """
    if not panel_paths or not calib_coeffs:
        return None

    try:
        import cv2 as _cv2
        from PIL import Image as PilImage
        from pipeline.calibration.panel_detection import detect_panel_region, erode_mask_to_fraction, trim_dark_intrusions
        from pipeline.metadata.parser import _parse_single_band as _parse_band_meta
    except ImportError:
        logger.warning("PIL or panel_detection unavailable — skipping panel crops.")
        return None

    timings = [t for t in ("before", "after") if t in panel_paths and panel_paths[t]]
    if not timings:
        return None

    bands = [b for b in _BAND_ORDER if b in calib_coeffs]
    if not bands:
        return None

    n_rows = len(timings)
    n_cols = len(bands)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    for r, timing in enumerate(timings):
        # Step A: load all band raws, parse H matrices, run per-band detection
        band_raws: dict[str, np.ndarray] = {}
        band_hmats: dict[str, Optional[np.ndarray]] = {}
        raw_masks: dict[str, np.ndarray] = {}
        # A band the user confirmed in the UI needs no detection at all — its
        # mask is decided below. Detecting anyway threw away the result but
        # still logged its warnings ("high CV ... may not be the actual
        # reflectance panel"), which reads as a live problem with a box the
        # user had already inspected and fixed by hand.
        confirmed = set(override_masks or {})
        for band in bands:
            path = panel_paths[timing].get(band)
            if path is None or not Path(path).is_file():
                continue
            try:
                band_raws[band] = np.array(PilImage.open(path), dtype=np.float32)
                if band not in confirmed:
                    raw_masks[band] = detect_panel_region(band_raws[band])
            except Exception:
                pass
            try:
                _bmeta = _parse_band_meta(Path(path))
                band_hmats[band] = _bmeta.get("CalibratedHMatrix")
            except Exception:
                band_hmats[band] = None

        # Step B: cross-band consensus — replace deviating band masks with H-warp
        display_masks: dict[str, Optional[np.ndarray]] = {}
        consensus_bands: set[str] = set()  # bands that used H-warp fallback

        if len(raw_masks) >= 2:
            _cx, _cy, _ar, _vb = [], [], [], []
            for b, m in raw_masks.items():
                ys, xs = np.where(m)
                if len(xs):
                    _cx.append(float(xs.mean()))
                    _cy.append(float(ys.mean()))
                    _ar.append(float(m.sum()))
                    _vb.append(b)
            if len(_vb) >= 2:
                med_cx = float(np.median(_cx))
                med_cy = float(np.median(_cy))
                med_area = float(np.median(_ar))
                radius_thresh = 0.5 * float(np.sqrt(med_area))
                agreeing: dict[str, np.ndarray] = {}
                for b, cx, cy, area in zip(_vb, _cx, _cy, _ar):
                    dist = float(np.hypot(cx - med_cx, cy - med_cy))
                    ratio = area / med_area if med_area > 0 else 0.0
                    if dist <= radius_thresh and 0.5 <= ratio <= 2.0:
                        agreeing[b] = raw_masks[b]
                ref_priority = ["NIR", "RedEdge", "Red", "Green"]
                ref_b = next((b for b in ref_priority if b in agreeing), None)
                consensus_mask = agreeing.get(ref_b) if ref_b else None
                for band in bands:
                    if band in raw_masks and band not in agreeing and consensus_mask is not None:
                        h_mat = band_hmats.get(band)
                        raw = band_raws.get(band)
                        if h_mat is not None and raw is not None and ref_b != band:
                            H_img, W_img = raw.shape[:2]
                            warped = _cv2.warpPerspective(
                                consensus_mask.astype(np.float32),
                                h_mat.astype(np.float64),
                                (W_img, H_img),
                                flags=_cv2.INTER_LINEAR | _cv2.WARP_INVERSE_MAP,
                                borderMode=_cv2.BORDER_CONSTANT,
                                borderValue=0.0,
                            )
                            # Exclude zero-DN dewarp border pixels, then trim dark intrusions
                            _dm = (warped > 0.5) & (raw > 0)
                            display_masks[band] = trim_dark_intrusions(_dm, raw)
                            consensus_bands.add(band)
                            logger.debug(
                                "panel_crops: band %s mask H-warped from consensus (%s)", band, ref_b,
                            )
                        else:
                            # Direct copy: exclude zero-DN border pixels, then trim dark intrusions
                            raw = band_raws.get(band)
                            if raw is not None:
                                _dm = consensus_mask & (raw > 0)
                                display_masks[band] = trim_dark_intrusions(_dm, raw)
                            else:
                                display_masks[band] = consensus_mask
                            consensus_bands.add(band)
                    else:
                        display_masks[band] = raw_masks.get(band)
            else:
                display_masks = dict(raw_masks)
        else:
            display_masks = dict(raw_masks)

        # Saturation % within the detected panel region (not the whole raw
        # frame — the panel occupies a small corner of it, so a whole-image
        # denominator dilutes a severely saturated panel down to a
        # reassuring-looking single-digit number that disagreed with the
        # "Panel Saturation Warning" figure, which is correctly panel-scoped
        # (pipeline/02_calibration/capture_calibration.py's sat_pct).
        sat_pcts: dict[str, float] = {}
        _sat_dn_viz = 65520.0
        for b, raw_b in band_raws.items():
            m = display_masks.get(b)
            region = raw_b[m] if m is not None and m.any() else raw_b
            sat_pcts[b] = float((region >= _sat_dn_viz).sum()) / region.size * 100.0

        # Step C: render each band
        for c, band in enumerate(bands):
            ax = axes[r, c]
            raw = band_raws.get(band)
            if raw is None:
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center")
                ax.set_title(f"{timing} — {band}", fontsize=_AXES_TITLE_FS)
                ax.axis("off")
                continue

            if override_masks and band in override_masks:
                # UI-confirmed box for THIS capture — draw exactly what the user
                # reviewed, no erosion.
                mask = override_masks[band]
            else:
                mask = display_masks.get(band)
                if mask is not None:
                    try:
                        mask = erode_mask_to_fraction(mask, target_fraction=0.80)
                    except Exception:
                        mask = None

            # Display image with percentile stretch
            vmin, vmax = np.nanpercentile(raw, [2, 98])
            ax.imshow(raw, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")

            if mask is not None and mask.any():
                # Green semi-transparent overlay on detected panel
                overlay = np.zeros((*raw.shape, 4), dtype=np.float32)
                overlay[mask] = [0.0, 1.0, 0.0, 0.25]
                ax.imshow(overlay, aspect="auto")

                # Crop to bounding box for zoom display
                ys, xs = np.where(mask)
                r0, r1 = max(ys.min() - 20, 0), min(ys.max() + 20, raw.shape[0])
                c0, c1 = max(xs.min() - 20, 0), min(xs.max() + 20, raw.shape[1])
                ax.set_xlim(c0, c1)
                ax.set_ylim(r1, r0)

            # Add calibration stats
            coeff = calib_coeffs.get(band)
            if coeff is not None:
                stats_text = (
                    f"slope={coeff.slope:.4f}\n"
                    f"CV={coeff.panel_cv_pct:.1f}%\n"
                    f"N={coeff.panel_pixel_count}"
                )
                ax.text(
                    0.02, 0.98, stats_text, transform=ax.transAxes,
                    fontsize=7, va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
                )

            # Diagnostic annotations
            sat_pct = sat_pcts.get(band, 0.0)
            label_parts = [f"{timing} — {band}"]
            if band in consensus_bands:
                label_parts.append("[consensus]")
            ax.set_title(" ".join(label_parts), fontsize=_AXES_TITLE_FS,
                         color="red" if band in consensus_bands else "black")

            if sat_pct >= 0.1:
                ax.text(
                    0.98, 0.98, f"sat={sat_pct:.1f}%",
                    transform=ax.transAxes, fontsize=7, va="top", ha="right",
                    color="darkorange",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
                )

            # Turn off axes first, then re-enable frame for consensus bands
            # so the red border is not overridden by axis("off").
            ax.axis("off")
            if band in consensus_bands:
                ax.set_frame_on(True)
                for spine in ax.spines.values():
                    spine.set_edgecolor("red")
                    spine.set_linewidth(2)
                    spine.set_linestyle("--")
                    spine.set_visible(True)

    fig.suptitle("Panel Detection & Calibration", fontsize=_SUPTITLE_FS)
    plt.tight_layout()
    out_path = fig_dir / "panel_crops.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _contrast_to_uint8(img: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    """Contrast-stretch a single-band image to uint8 for display."""
    arr = np.asarray(img, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    lo = float(np.percentile(finite, lo_pct))
    hi = float(np.percentile(finite, hi_pct))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    norm = np.where(np.isfinite(norm), norm, 0.0)
    return (norm * 255).astype(np.uint8)


def _checkerboard_overlay(img_a: np.ndarray, img_b: np.ndarray, n_tiles: int = 8) -> np.ndarray:
    """Alternate patches from two uint8 images in a checkerboard pattern."""
    if img_a.shape != img_b.shape:
        raise ValueError("Checkerboard inputs must share shape")

    h, w = img_a.shape
    tile_h = max(1, h // n_tiles)
    tile_w = max(1, w // n_tiles)

    overlay = np.empty_like(img_a)
    for r in range(n_tiles):
        for c in range(n_tiles):
            r0 = r * tile_h
            c0 = c * tile_w
            r1 = h if r == n_tiles - 1 else (r + 1) * tile_h
            c1 = w if c == n_tiles - 1 else (c + 1) * tile_w
            if (r + c) % 2 == 0:
                overlay[r0:r1, c0:c1] = img_a[r0:r1, c0:c1]
            else:
                overlay[r0:r1, c0:c1] = img_b[r0:r1, c0:c1]
    return overlay


def _plot_band_alignment(
    metadata_df: "pd.DataFrame",
    reflectance_dict: Optional[dict[str, dict[str, np.ndarray]]],
    fig_dir: Path,
) -> Optional[Path]:
    """Band alignment quality: checkerboard overlay + NaN border map.

    Row 1 — Checkerboard (NIR vs Green / Red / RedEdge) in aligned space:
    alternating tiles reveal any residual spatial offset between bands.
    Row 2 — NaN border map for all 4 aligned bands: shows the warped
    border region where pixels were set to NaN by the homography warp.
    """
    if not reflectance_dict:
        return None

    cap_key = sorted(reflectance_dict.keys())[0]
    bands = reflectance_dict[cap_key]
    non_nir = [b for b in ["Green", "Red", "RedEdge"] if b in bands]
    if "NIR" not in bands or not non_nir:
        return None

    nir_arr = bands["NIR"]
    nir_u8 = _contrast_to_uint8(nir_arr)
    all_bands_ordered = non_nir + ["NIR"]  # Green, Red, RedEdge, NIR

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    # --- Row 1: checkerboard NIR vs each non-NIR band (cols 0–2) ---
    for col, band in enumerate(non_nir):
        tgt_u8 = _contrast_to_uint8(bands[band])
        cb = _checkerboard_overlay(nir_u8, tgt_u8, n_tiles=8)
        ax = axes[0, col]
        ax.imshow(cb, cmap="gray")
        ax.set_title(f"Checkerboard: NIR vs {band}\n(aligned)", fontsize=10)
        ax.axis("off")

    # Hide the unused 4th subplot in row 1
    axes[0, 3].axis("off")
    axes[0, 3].text(
        0.5, 0.5,
        "NaN border coverage\n(see row below)",
        ha="center", va="center",
        transform=axes[0, 3].transAxes,
        fontsize=9, color="gray",
    )

    # --- Row 2: NaN border map for all 4 bands ---
    for col, band in enumerate(all_bands_ordered):
        arr = bands[band]
        valid_mask = np.isfinite(arr).astype(np.float32)
        nan_pct = (1.0 - float(valid_mask.mean())) * 100.0
        ax = axes[1, col]
        ax.imshow(valid_mask, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_title(
            f"{band}\nValid {valid_mask.mean() * 100:.1f}%  NaN {nan_pct:.1f}%",
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle(
        "Band Alignment — Checkerboard (row 1) & NaN Border Map (row 2)",
        fontsize=_SUPTITLE_FS, fontweight="bold",
    )
    fig.tight_layout()
    out_path = fig_dir / "band_alignment.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


# =====================================================================
# Step 3: Geolocation Figures
# =====================================================================


def generate_step3_figures(
    captures_gdf: "gpd.GeoDataFrame",
    plots_gdf: Optional["gpd.GeoDataFrame"],
    footprints: list,
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
) -> list[Path]:
    """Generate Step 3 geolocation figures.

    Args:
        captures_gdf: Capture GeoDataFrame with geometry + VZA_deg.
        plots_gdf: Plot boundaries (optional overlay).
        footprints: List of FootprintResult.
        fig_dir: Output directory for figures.
        basemap_path: Optional GeoTIFF basemap for spatial figures.

    Returns:
        List of saved figure paths.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Figure 1: Footprint map with plot overlay + flight path
    try:
        path = _plot_footprint_map(
            captures_gdf, plots_gdf, fig_dir,
            basemap_path=basemap_path, footprints=footprints,
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Footprint map failed: %s", exc)

    # Figure 2: VZA histogram (all captures including excluded)
    try:
        vza_all = [fp.vza_deg for fp in footprints]
        path = _plot_vza_histogram(vza_all, fig_dir)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("VZA histogram failed: %s", exc)

    # Figure 3: GSD histogram (retained)
    try:
        gsd_values = [fp.gsd_m for fp in footprints if fp.vza_deg < 10.0]
        path = _plot_gsd_histogram(gsd_values, fig_dir)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("GSD histogram failed: %s", exc)

    logger.info("Step 3 figures: %d saved to %s", len(saved), fig_dir)
    return saved


def _plot_footprint_map(
    captures_gdf: "gpd.GeoDataFrame",
    plots_gdf: Optional["gpd.GeoDataFrame"],
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
    footprints: Optional[list] = None,
) -> Optional[Path]:
    """All capture footprints with flight path and drone positions.

    Args:
        captures_gdf: Capture GeoDataFrame with geometry + VZA_deg.
        plots_gdf: Plot boundaries (optional overlay).
        fig_dir: Output directory for figures.
        basemap_path: Optional GeoTIFF basemap for spatial figures.
        footprints: List of FootprintResult (all captures, including
            excluded oblique ones) for flight path and drone positions.

    Returns:
        Path to saved figure, or None on failure.
    """
    # --- Compute combined extent that covers flight trajectory + plots ---
    # Start with GeoDataFrame bounds
    ref_gdf = plots_gdf if plots_gdf is not None else captures_gdf
    combined_bounds: list[tuple[float, float, float, float]] = []
    if ref_gdf is not None and _HAS_GEOPANDAS and hasattr(ref_gdf, "total_bounds"):
        combined_bounds.append(tuple(ref_gdf.total_bounds))
    if captures_gdf is not None and _HAS_GEOPANDAS and hasattr(captures_gdf, "total_bounds"):
        combined_bounds.append(tuple(captures_gdf.total_bounds))
    # Include all drone positions from footprints
    if footprints:
        fp_eastings = [fp.center_e for fp in footprints]
        fp_northings = [fp.center_n for fp in footprints]
        combined_bounds.append((
            min(fp_eastings), min(fp_northings),
            max(fp_eastings), max(fp_northings),
        ))

    # Merge all bounds into a single bounding box
    if combined_bounds:
        all_minx = min(b[0] for b in combined_bounds)
        all_miny = min(b[1] for b in combined_bounds)
        all_maxx = max(b[2] for b in combined_bounds)
        all_maxy = max(b[3] for b in combined_bounds)
        pad_pct = 0.05
        dx = all_maxx - all_minx
        dy = all_maxy - all_miny
        px, py = dx * pad_pct, dy * pad_pct
        ratio = (dy + 2 * py) / (dx + 2 * px) if (dx + 2 * px) > 0 else 1.0
        base_w = 12.0
        fig_h = min(base_w * ratio, 15.0)
        fig, ax = plt.subplots(figsize=(base_w, fig_h))
    else:
        fig, ax = _create_map_figure(ref_gdf, base_width=12.0, max_height=15.0)

    # Render basemap first (lowest z-order)
    has_basemap = _render_basemap(ax, basemap_path)

    # Plot footprints with uniform semi-transparent fill
    if _HAS_GEOPANDAS and hasattr(captures_gdf, "geometry"):
        captures_gdf.plot(
            ax=ax,
            facecolor="#4a90d9",
            alpha=0.15,
            edgecolor="gray",
            linewidth=0.5,
        )

    # Overlay plot boundaries
    if plots_gdf is not None and _HAS_GEOPANDAS:
        plots_gdf.plot(
            ax=ax, facecolor="none", edgecolor="black",
            linewidth=1.0, zorder=3, label="Plots",
        )

    # --- Flight path + drone positions (from all footprints) ---
    if footprints:
        eastings = [fp.center_e for fp in footprints]
        northings = [fp.center_n for fp in footprints]
        n_captures = len(footprints)
        indices = list(range(1, n_captures + 1))  # 1-based capture index

        # Flight path line connecting consecutive positions
        ax.plot(
            eastings, northings,
            color="white" if has_basemap else "gray",
            linewidth=1.2, alpha=0.7, zorder=4,
            linestyle="-",
        )

        # Drone positions coloured by capture index (enlarged markers)
        cmap = plt.cm.viridis
        sc = ax.scatter(
            eastings, northings,
            c=indices, cmap=cmap,
            s=60, edgecolor="white", linewidth=0.6,
            zorder=5, alpha=0.9,
        )
        cbar = plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
        cbar.set_label("Capture Index", fontsize=10)

        # Label first and last positions (enlarged text)
        ax.annotate(
            f"Start ({indices[0]:04d})",
            xy=(eastings[0], northings[0]),
            xytext=(10, 10), textcoords="offset points",
            fontsize=11, color="white" if has_basemap else "black",
            fontweight="bold", zorder=6,
            bbox=dict(
                boxstyle="round,pad=0.3", fc="green", alpha=0.8,
                ec="none",
            ),
        )
        ax.annotate(
            f"End ({indices[-1]:04d})",
            xy=(eastings[-1], northings[-1]),
            xytext=(10, -14), textcoords="offset points",
            fontsize=11, color="white", fontweight="bold", zorder=6,
            bbox=dict(
                boxstyle="round,pad=0.3", fc="red", alpha=0.8,
                ec="none",
            ),
        )

    ax.set_title("Capture Footprints, Flight Path & Drone Positions", fontsize=13)
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")

    # Apply combined extent limits (covers full flight trajectory)
    if combined_bounds:
        ax.set_xlim(all_minx - px, all_maxx + px)
        ax.set_ylim(all_miny - py, all_maxy + py)
    else:
        _apply_tight_map_limits(ax, ref_gdf)
    ax.set_aspect("equal")
    plt.tight_layout()

    out_path = fig_dir / "footprint_map.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _plot_vza_histogram(vza_values: list[float], fig_dir: Path) -> Optional[Path]:
    """VZA distribution histogram."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.hist(vza_values, bins=30, color="#3498db", edgecolor="white", alpha=0.85)
    data_xlim = ax.get_xlim()
    ax.axvline(10.0, color="red", ls="--", lw=1.5, label="VZA threshold (10°)")
    # axvline() autoscales x to include 10°; when all data sits well under
    # the threshold this stretches the axis and squashes the bars to an
    # invisible sliver. Restore the data-driven range (the line simply
    # falls outside the frame when it isn't relevant).
    ax.set_xlim(data_xlim)
    ax.set_xlabel("View Zenith Angle [°]", fontsize=_AXIS_LABEL_FS)
    ax.set_ylabel("Count", fontsize=_AXIS_LABEL_FS)
    ax.set_title("VZA Distribution (All Captures)", fontsize=_AXES_TITLE_FS)
    ax.legend()
    plt.tight_layout()

    out_path = fig_dir / "vza_histogram.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _plot_gsd_histogram(gsd_values: list[float], fig_dir: Path) -> Optional[Path]:
    """GSD distribution histogram."""
    if not gsd_values:
        return None
    fig, ax = plt.subplots(figsize=(5, 5))
    gsd_cm = [g * 100 for g in gsd_values]
    ax.hist(gsd_cm, bins=20, color="#2ecc71", edgecolor="white", alpha=0.85)
    ax.set_xlabel("GSD [cm/px]", fontsize=_AXIS_LABEL_FS)
    ax.set_ylabel("Count", fontsize=_AXIS_LABEL_FS)
    ax.set_title("GSD Distribution (Retained Captures)", fontsize=_AXES_TITLE_FS)
    plt.tight_layout()

    out_path = fig_dir / "gsd_histogram.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


# =====================================================================
# Step 4: Plot Selection Figures
# =====================================================================


def generate_step4_figures(
    plots_gdf: "gpd.GeoDataFrame",
    captures_gdf: "gpd.GeoDataFrame",
    assignment_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
) -> list[Path]:
    """Generate Step 4 plot selection figures.

    Args:
        plots_gdf: Plot boundaries GeoDataFrame.
        captures_gdf: Capture GeoDataFrame.
        assignment_df: Representative assignment DataFrame.
        matches_df: All qualified matches.
        fig_dir: Output directory.
        basemap_path: Optional GeoTIFF basemap for spatial figures.

    Returns:
        List of saved figure paths.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Figure 1: Spatial matches map
    try:
        path = _plot_spatial_matches(
            plots_gdf, assignment_df, fig_dir, basemap_path=basemap_path,
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Spatial matches map failed: %s", exc)

    # Figure 2: Nadir distance map
    try:
        path = _plot_nadir_distance(
            plots_gdf, assignment_df, fig_dir, basemap_path=basemap_path,
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Nadir distance map failed: %s", exc)

    # Figure 3: Representative footprint density map
    try:
        path = _plot_representative_footprint_density(
            plots_gdf, captures_gdf, assignment_df, fig_dir, basemap_path=basemap_path,
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Representative footprint density map failed: %s", exc)

    # Figure 4: Observation angle histogram
    try:
        path = _plot_observation_angle_hist(assignment_df, fig_dir)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Observation angle histogram failed: %s", exc)

    logger.info("Step 4 figures: %d saved to %s", len(saved), fig_dir)
    return saved


def _plot_spatial_matches(
    plots_gdf: "gpd.GeoDataFrame",
    assignment_df: pd.DataFrame,
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
) -> Optional[Path]:
    """Plots coloured by number of qualified captures."""
    if not _HAS_GEOPANDAS:
        return None

    fig, ax = _create_map_figure(plots_gdf)

    # Render basemap first (lowest z-order)
    _render_basemap(ax, basemap_path)

    merged = plots_gdf.copy()
    merged["plot_id"] = merged["plot_id"].astype(str)
    assign_tmp = assignment_df.copy()
    assign_tmp["plot_id"] = assign_tmp["plot_id"].astype(str)

    if "n_qualified_captures" in assign_tmp.columns:
        merged = merged.merge(
            assign_tmp[["plot_id", "n_qualified_captures"]],
            on="plot_id", how="left",
        )
        merged["n_qualified_captures"] = (
            merged["n_qualified_captures"].fillna(0).astype(int)
        )
        merged.plot(
            ax=ax, column="n_qualified_captures",
            cmap="YlGn", edgecolor="black", linewidth=0.5,
            legend=True,
            legend_kwds={"label": "# Qualified Captures", "shrink": 0.6},
        )
    else:
        merged.plot(ax=ax, facecolor="#cccccc", edgecolor="black", linewidth=0.5)

    ax.set_title("Spatial Matches: Qualified Captures per Plot", fontsize=13)
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    _apply_tight_map_limits(ax, plots_gdf)
    ax.set_aspect("equal")
    plt.tight_layout()

    out_path = fig_dir / "spatial_matches_map.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _plot_nadir_distance(
    plots_gdf: "gpd.GeoDataFrame",
    assignment_df: pd.DataFrame,
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
) -> Optional[Path]:
    """Plots coloured by nadir distance to representative capture."""
    if not _HAS_GEOPANDAS:
        return None

    fig, ax = _create_map_figure(plots_gdf)

    # Render basemap first (lowest z-order)
    _render_basemap(ax, basemap_path)

    merged = plots_gdf.copy()
    merged["plot_id"] = merged["plot_id"].astype(str)
    assign_tmp = assignment_df.copy()
    assign_tmp["plot_id"] = assign_tmp["plot_id"].astype(str)

    if "nadir_distance_m" in assign_tmp.columns:
        merged = merged.merge(
            assign_tmp[["plot_id", "nadir_distance_m"]],
            on="plot_id", how="left",
        )
        merged.plot(
            ax=ax, column="nadir_distance_m",
            cmap="RdYlBu_r", edgecolor="black", linewidth=0.5,
            legend=True,
            legend_kwds={"label": "Nadir Distance [m]", "shrink": 0.6},
        )
    else:
        merged.plot(ax=ax, facecolor="#cccccc", edgecolor="black", linewidth=0.5)

    ax.set_title("Representative Capture: Nadir Distance per Plot", fontsize=13)
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    _apply_tight_map_limits(ax, plots_gdf)
    ax.set_aspect("equal")
    plt.tight_layout()

    out_path = fig_dir / "nadir_distance_map.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _count_representative_plots_per_capture(
    assignment_df: pd.DataFrame,
) -> pd.Series:
    """Count how many plots assign each capture as representative."""
    if "representative_capture_uuid" not in assignment_df.columns:
        return pd.Series(dtype="int64")

    capture_ids = assignment_df["representative_capture_uuid"].dropna()
    if len(capture_ids) == 0:
        return pd.Series(dtype="int64")

    return capture_ids.astype(str).value_counts().astype("int64")


def _sort_captures_for_flight_path(
    captures_gdf: "gpd.GeoDataFrame",
) -> "gpd.GeoDataFrame":
    """Return captures ordered by capture_idx when available."""
    if "capture_idx" not in captures_gdf.columns:
        return captures_gdf.reset_index(drop=True)

    ordered = captures_gdf.copy()
    sort_key = pd.to_numeric(ordered["capture_idx"], errors="coerce")
    ordered["_capture_sort_key"] = sort_key
    ordered = ordered.sort_values(
        by=["_capture_sort_key", "capture_idx"],
        na_position="last",
        kind="stable",
    )
    ordered = ordered.drop(columns="_capture_sort_key")
    return ordered.reset_index(drop=True)


def _plot_representative_footprint_density(
    plots_gdf: "gpd.GeoDataFrame",
    captures_gdf: "gpd.GeoDataFrame",
    assignment_df: pd.DataFrame,
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
) -> Optional[Path]:
    """Capture footprints coloured by representative plot count."""
    if not _HAS_GEOPANDAS or captures_gdf is None or len(captures_gdf) == 0:
        return None

    rep_counts = _count_representative_plots_per_capture(assignment_df)

    merged = _sort_captures_for_flight_path(captures_gdf)
    merged = merged[merged["CaptureUUID"].notna()].copy()
    if len(merged) == 0:
        return None

    merged["CaptureUUID"] = merged["CaptureUUID"].astype(str)
    merged["representative_plot_count"] = (
        merged["CaptureUUID"].map(rep_counts).fillna(0).astype(int)
    )

    if {"center_e", "center_n"}.issubset(merged.columns):
        eastings = merged["center_e"].astype(float).tolist()
        northings = merged["center_n"].astype(float).tolist()
    else:
        centroids = merged.geometry.centroid
        eastings = centroids.x.tolist()
        northings = centroids.y.tolist()

    ref_gdf = plots_gdf if plots_gdf is not None else merged
    combined_bounds: list[tuple[float, float, float, float]] = []
    if ref_gdf is not None and hasattr(ref_gdf, "total_bounds"):
        combined_bounds.append(tuple(ref_gdf.total_bounds))
    if hasattr(merged, "total_bounds"):
        combined_bounds.append(tuple(merged.total_bounds))
    combined_bounds.append((
        min(eastings), min(northings),
        max(eastings), max(northings),
    ))

    all_minx = min(b[0] for b in combined_bounds)
    all_miny = min(b[1] for b in combined_bounds)
    all_maxx = max(b[2] for b in combined_bounds)
    all_maxy = max(b[3] for b in combined_bounds)
    pad_pct = 0.05
    dx = all_maxx - all_minx
    dy = all_maxy - all_miny
    px, py = dx * pad_pct, dy * pad_pct
    ratio = (dy + 2 * py) / (dx + 2 * px) if (dx + 2 * px) > 0 else 1.0
    base_w = 12.0
    fig_h = min(base_w * ratio, 15.0)
    fig, ax = plt.subplots(figsize=(base_w, fig_h))

    has_basemap = _render_basemap(ax, basemap_path)

    cmap = plt.cm.viridis
    max_count = max(int(merged["representative_plot_count"].max()), 1)
    color_norm = Normalize(vmin=0, vmax=max_count)

    merged.plot(
        ax=ax,
        column="representative_plot_count",
        cmap="viridis",
        vmin=0,
        vmax=max_count,
        alpha=0.20,
        edgecolor="gray",
        linewidth=0.5,
        zorder=1,
    )

    if plots_gdf is not None and _HAS_GEOPANDAS:
        plots_gdf.plot(
            ax=ax, facecolor="none", edgecolor="black",
            linewidth=1.0, zorder=3, label="Plots",
        )

    ax.plot(
        eastings,
        northings,
        color="white" if has_basemap else "gray",
        linewidth=1.2,
        alpha=0.7,
        linestyle="-",
        zorder=4,
    )

    sc = ax.scatter(
        eastings, northings,
        c=merged["representative_plot_count"], cmap=cmap,
        norm=color_norm,
        s=60, edgecolor="white", linewidth=0.6,
        zorder=5, alpha=0.9,
    )
    cbar = plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
    cbar.set_label("Representative Plot Count", fontsize=10)

    if "capture_idx" in merged.columns:
        indices = merged["capture_idx"].astype(str).tolist()
    else:
        indices = [f"{idx:04d}" for idx in range(1, len(merged) + 1)]
    ax.annotate(
        f"Start ({indices[0]})",
        xy=(eastings[0], northings[0]),
        xytext=(10, 10), textcoords="offset points",
        fontsize=11, color="white" if has_basemap else "black",
        fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.3", fc="green", alpha=0.8, ec="none"),
    )
    ax.annotate(
        f"End ({indices[-1]})",
        xy=(eastings[-1], northings[-1]),
        xytext=(10, -14), textcoords="offset points",
        fontsize=11, color="white", fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.3", fc="red", alpha=0.8, ec="none"),
    )

    ax.set_title(
        "Representative Plot Count per Capture Footprint",
        fontsize=13,
    )
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    ax.set_xlim(all_minx - px, all_maxx + px)
    ax.set_ylim(all_miny - py, all_maxy + py)
    ax.set_aspect("equal")
    plt.tight_layout()

    out_path = fig_dir / "representative_footprint_density_map.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug(
        "Saved %s (max representative plots per capture = %d)",
        out_path,
        int(merged["representative_plot_count"].max()),
    )
    return out_path


def _plot_observation_angle_hist(
    assignment_df: pd.DataFrame,
    fig_dir: Path,
) -> Optional[Path]:
    """Observation angle distribution for representative captures."""
    if "view_zenith_deg" not in assignment_df.columns:
        return None

    fig, ax = plt.subplots(figsize=(5, 5))
    angles = assignment_df["view_zenith_deg"].dropna().values
    ax.hist(angles, bins=20, color="#9b59b6", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Observation Angle [°]", fontsize=_AXIS_LABEL_FS)
    ax.set_ylabel("Count", fontsize=_AXIS_LABEL_FS)
    ax.set_title("Observation Angle Distribution (Representative Captures)", fontsize=_AXES_TITLE_FS)
    plt.tight_layout()

    out_path = fig_dir / "observation_angle_histogram.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


# =====================================================================
# Step 5+6: Extraction & VI Figures
# =====================================================================


def generate_step56_figures(
    refl_d: pd.DataFrame,
    vi_d: pd.DataFrame,
    plots_gdf: Optional["gpd.GeoDataFrame"],
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
    diagnostic_vi: str = "NDVI",
) -> list[Path]:
    """Generate Step 5+6 extraction and VI figures.

    Args:
        refl_d: Output D reflectance DataFrame.
        vi_d: Output D VI DataFrame.
        plots_gdf: Plot boundaries (optional, for spatial map).
        fig_dir: Output directory.
        basemap_path: Optional GeoTIFF basemap for spatial figures.

    Returns:
        List of saved figure paths.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Figure 1: Per-band reflectance & diagnostic-VI violin plot
    try:
        path = _plot_reflectance_violin(refl_d, vi_d, fig_dir, diagnostic_vi=diagnostic_vi)
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Reflectance violin failed: %s", exc)

    # Figure 2: diagnostic-VI spatial map
    try:
        path = _plot_ndvi_spatial_map(
            vi_d, plots_gdf, fig_dir, basemap_path=basemap_path,
            diagnostic_vi=diagnostic_vi,
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("NDVI spatial map failed: %s", exc)

    logger.info("Step 5+6 figures: %d saved to %s", len(saved), fig_dir)
    return saved


def _plot_reflectance_violin(
    refl_d: pd.DataFrame,
    vi_d: pd.DataFrame,
    fig_dir: Path,
    diagnostic_vi: str = "NDVI",
) -> Optional[Path]:
    """Per-band reflectance and NDVI distribution visualised as violin plots.

    Uses data-adaptive y-axis limits (1st–99th percentile) so extreme
    outliers do not compress the main distribution.  NDVI is appended as
    an extra violin when available from ``vi_d``.
    """
    available = [
        b for b in _BAND_ORDER
        if f"{b}_weighted_mean" in refl_d.columns
    ]
    if not available:
        logger.warning("No weighted_mean columns — skipping reflectance violin plot.")
        return None

    refl_result = replace_outliers_with_nan(
        refl_d,
        [f"{b}_weighted_mean" for b in available],
    )
    filtered_refl = refl_result.filtered_df

    labels: list[str] = list(available)
    data: list[np.ndarray] = [
        filtered_refl[f"{b}_weighted_mean"].dropna().values for b in available
    ]
    colors: list[str] = [_BAND_COLORS.get(b, "#3498db") for b in available]

    # Append the diagnostic VI if available
    ndvi_col = None
    for cand in (f"{diagnostic_vi}_weighted_mean", f"{diagnostic_vi}_mean"):
        if vi_d is not None and cand in vi_d.columns:
            ndvi_col = cand
            break
    if ndvi_col is not None:
        vi_result = replace_outliers_with_nan(vi_d, [ndvi_col])
        ndvi_vals = vi_result.filtered_df[ndvi_col].dropna().values
        if len(ndvi_vals) > 0:
            labels.append(diagnostic_vi)
            data.append(ndvi_vals)
            colors.append("#16a085")
        outlier_summary = pd.concat(
            [refl_result.summary_df, vi_result.summary_df],
            ignore_index=True,
        )
    else:
        outlier_summary = refl_result.summary_df

    summary_path = fig_dir.parent / "output_d_outlier_summary.csv"
    if outlier_summary.empty:
        # An empty frame writes a 2-byte, header-less file that the report then
        # logs as "Failed to read ... No columns to parse". Finding no outliers
        # is a valid outcome, not an artifact worth emitting.
        logger.info("No Output-D outliers detected; not writing %s", summary_path.name)
    else:
        outlier_summary.to_csv(summary_path, index=False)
        logger.info("Saved %s", summary_path)

    n = len(data)
    fig, ax = plt.subplots(figsize=(max(6, n * 1.6), 6))
    positions = list(range(1, n + 1))
    parts = ax.violinplot(data, positions=positions, showmedians=True, showextrema=True)

    for pc, color in zip(parts["bodies"], colors):
        pc.set_facecolor(color)
        pc.set_edgecolor("black")
        pc.set_alpha(0.75)
        pc.set_linewidth(0.8)

    for key in ("cmedians", "cmins", "cmaxes", "cbars"):
        if key in parts:
            parts[key].set_color("black")
            parts[key].set_linewidth(1.2)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Value")
    ax.set_title("Violin Plot for Reflectance and NDVI (Output D — Weighted Average, outliers filtered)")

    # Adaptive y-axis: pad 12 % beyond the 1st–99th-percentile range
    all_vals = np.concatenate([d for d in data if len(d) > 0])
    ymin = float(np.nanpercentile(all_vals, 1))
    ymax = float(np.nanpercentile(all_vals, 99))
    ypad = (ymax - ymin) * 0.12
    ax.set_ylim(ymin - ypad, ymax + ypad)

    ax.axhline(0, color="gray", ls="--", lw=0.5, alpha=0.5)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    plt.tight_layout()

    out_path = fig_dir / "violin_reflectance_ndvi.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


def _polygon_long_axis_angle(geom) -> float:
    """Compute the long-axis orientation of a polygon for label rotation.

    Returns the angle (degrees) of the longest edge of the minimum rotated
    bounding rectangle, normalised to the range (-90, 90] so that text
    stays upright regardless of polygon orientation.

    Falls back to 0 deg if the geometry has no ``minimum_rotated_rectangle``
    or if computation fails.
    """
    try:
        mrr = geom.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords[:4])   # 4 corners
        edges = [
            (coords[(i + 1) % 4][0] - coords[i][0],
             coords[(i + 1) % 4][1] - coords[i][1])
            for i in range(4)
        ]
        lengths = [np.hypot(dx, dy) for dx, dy in edges]
        dx, dy = edges[int(np.argmax(lengths))]
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Normalise to (-90, 90] so text is never upside-down
        if angle > 90.0:
            angle -= 180.0
        elif angle <= -90.0:
            angle += 180.0
        return angle
    except Exception:
        return 0.0


def _plot_ndvi_spatial_map(
    vi_d: pd.DataFrame,
    plots_gdf: Optional["gpd.GeoDataFrame"],
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
    diagnostic_vi: str = "NDVI",
) -> Optional[Path]:
    """Per-plot diagnostic-VI spatial distribution map."""
    # Find the diagnostic-VI column
    ndvi_col = None
    for candidate in [f"{diagnostic_vi}_weighted_mean", f"{diagnostic_vi}_mean"]:
        if candidate in vi_d.columns:
            ndvi_col = candidate
            break
    if ndvi_col is None:
        logger.warning("No %s column found — skipping spatial map.", diagnostic_vi)
        return None

    fig, ax = _create_map_figure(plots_gdf)

    # Render basemap first (lowest z-order)
    _render_basemap(ax, basemap_path)

    if (
        plots_gdf is not None
        and _HAS_GEOPANDAS
        and "geometry" in plots_gdf.columns
    ):
        merged = plots_gdf.copy()
        merged["plot_id"] = merged["plot_id"].astype(str)
        vi_tmp = vi_d.copy()
        vi_tmp["plot_id"] = vi_tmp["plot_id"].astype(str)
        merged = merged.merge(vi_tmp[["plot_id", ndvi_col]], on="plot_id", how="left")

        vmin = merged[ndvi_col].quantile(0.02)
        vmax = merged[ndvi_col].quantile(0.98)
        merged.plot(
            ax=ax, column=ndvi_col, cmap="RdYlGn",
            vmin=vmin, vmax=vmax,
            edgecolor="black", linewidth=0.5,
            legend=True,
            legend_kwds={"label": ndvi_col, "shrink": 0.6},
        )

        # Annotate plot IDs aligned to each polygon's long axis
        if "plot_id" in merged.columns:
            for _, row in merged.iterrows():
                centroid = row.geometry.centroid
                angle = _polygon_long_axis_angle(row.geometry)
                ax.annotate(
                    str(row["plot_id"]),
                    xy=(centroid.x, centroid.y),
                    fontsize=7, ha="center", va="center",
                    rotation=angle,
                    color="black", weight="bold",
                    clip_on=True,
                )
    else:
        # Scatter fallback
        if "plot_id" in vi_d.columns:
            vals = vi_d[ndvi_col].values
            x = np.arange(len(vi_d))
            sc = ax.scatter(x, vals, c=vals, cmap="RdYlGn", s=60, edgecolors="black")
            plt.colorbar(sc, ax=ax, label=ndvi_col, shrink=0.6)
            ax.set_xlabel("Plot index")

    ax.set_title(f"{diagnostic_vi} Spatial Distribution (Output D)", fontsize=13)
    _apply_tight_map_limits(ax, plots_gdf)
    ax.set_aspect("equal")
    plt.tight_layout()

    out_path = fig_dir / "ndvi_spatial_map.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved %s", out_path)
    return out_path


# =====================================================================
# Step 7: QC Figures (wrapper around 07_qc/visualizer.py)
# =====================================================================


def generate_step7_figures(
    plots_gdf: "gpd.GeoDataFrame",
    refl_d: pd.DataFrame,
    image_qc_summary: pd.DataFrame,
    plot_qc_summary: pd.DataFrame,
    fig_dir: Path,
) -> list[Path]:
    """Generate Step 7 QC figures using the visualizer module.

    Args:
        plots_gdf: Plot boundaries with geometry.
        refl_d: Output D reflectance DataFrame.
        image_qc_summary: Image QC summary.
        plot_qc_summary: Plot QC summary.
        fig_dir: Output directory.

    Returns:
        List of saved figure paths.
    """
    from pipeline.qc import (
        plot_ndvi_heatmap,
        plot_qc_problem_map,
        plot_reflectance_quality,
        plot_qc_summary_dashboard,
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Merge NDVI onto plots_gdf for heatmap
    plot_gdf_with_ndvi = _merge_ndvi_to_plots(plots_gdf, refl_d)

    # Figure 1: NDVI heatmap
    try:
        path = plot_ndvi_heatmap(
            plot_gdf=plot_gdf_with_ndvi,
            ndvi_col="NDVI_mean",
            out_dir=fig_dir,
            filename="qc_ndvi_heatmap.png",
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("NDVI heatmap failed: %s", exc)

    # Figure 2: QC problem map
    try:
        path = plot_qc_problem_map(
            plot_gdf=plots_gdf,
            qc_summary_df=plot_qc_summary,
            out_dir=fig_dir,
            filename="qc_problem_map.png",
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("QC problem map failed: %s", exc)

    # Figure 3: Reflectance quality
    try:
        path = plot_reflectance_quality(
            plot_df=refl_d,
            out_dir=fig_dir,
            filename="qc_reflectance_quality.png",
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("Reflectance quality failed: %s", exc)

    # Figure 4: QC dashboard
    try:
        path = plot_qc_summary_dashboard(
            image_qc_df=image_qc_summary,
            plot_qc_df=plot_qc_summary,
            out_dir=fig_dir,
            filename="qc_summary_dashboard.png",
        )
        if path:
            saved.append(path)
    except Exception as exc:
        logger.warning("QC dashboard failed: %s", exc)

    logger.info("Step 7 figures: %d saved to %s", len(saved), fig_dir)
    return saved


def _merge_ndvi_to_plots(
    plots_gdf: "gpd.GeoDataFrame",
    refl_d: pd.DataFrame,
) -> "gpd.GeoDataFrame":
    """Merge NDVI values from refl_d onto plots_gdf for visualization.

    Args:
        plots_gdf: Plot boundaries GeoDataFrame.
        refl_d: Output D reflectance with NDVI column.

    Returns:
        GeoDataFrame with NDVI_mean column.
    """
    merged = plots_gdf.copy()
    merged["plot_id"] = merged["plot_id"].astype(str)

    # Find NDVI column
    ndvi_col = None
    for candidate in ["NDVI_weighted_mean", "NDVI_mean"]:
        if candidate in refl_d.columns:
            ndvi_col = candidate
            break

    if ndvi_col is not None and "plot_id" in refl_d.columns:
        vi_tmp = refl_d[["plot_id", ndvi_col]].copy()
        vi_tmp["plot_id"] = vi_tmp["plot_id"].astype(str)
        vi_tmp = vi_tmp.rename(columns={ndvi_col: "NDVI_mean"})
        merged = merged.merge(vi_tmp, on="plot_id", how="left")

    return merged


# =====================================================================
# Master function: generate all figures
# =====================================================================


def generate_all_figures(
    state: dict,
    fig_dir: Path,
    basemap_path: Optional[Path] = None,
    diagnostic_vi: str = "NDVI",
) -> dict[str, list[Path]]:
    """Generate all pipeline visualization figures from state dict.

    Step-level figure groups run sequentially. Matplotlib's pyplot module
    keeps a global "current figure" registry (`Gcf`) that `plt.subplots()`/
    `plt.tight_layout()`/`plt.close()` all mutate; running groups
    concurrently in threads let one group's global call silently act on
    another thread's figure, producing corrupted/blank figures.

    Args:
        state: Pipeline state dictionary with intermediate results.
        fig_dir: Output directory for figures.
        basemap_path: Optional GeoTIFF basemap for spatial figures.

    Returns:
        Dict mapping step name to list of saved figure paths.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Build task list (only include steps with available state keys)
    footprints_key = "all_footprints" if "all_footprints" in state else "footprints"
    tasks: list[tuple[str, callable, dict]] = []

    if all(k in state for k in ("calib_coeffs", "metadata_df")):
        tasks.append(("step2", generate_step2_figures, dict(
            calib_coeffs=state["calib_coeffs"],
            metadata_df=state["metadata_df"],
            override_masks=state.get("panel_override_masks"),
            panel_irradiance=state.get("panel_irradiance"),
            fig_dir=fig_dir,
            panel_paths=state.get("panel_paths"),
            reflectance_dict=state.get("reflectance_dict"),
        )))

    if "captures_gdf" in state and footprints_key in state:
        tasks.append(("step3", generate_step3_figures, dict(
            captures_gdf=state["captures_gdf"],
            plots_gdf=state.get("plots_gdf"),
            footprints=state[footprints_key],
            fig_dir=fig_dir,
            basemap_path=basemap_path,
        )))

    if all(k in state for k in ("plots_gdf", "captures_gdf", "assignment_df")):
        tasks.append(("step4", generate_step4_figures, dict(
            plots_gdf=state["plots_gdf"],
            captures_gdf=state["captures_gdf"],
            assignment_df=state["assignment_df"],
            matches_df=state.get("matches_df", pd.DataFrame()),
            fig_dir=fig_dir,
            basemap_path=basemap_path,
        )))

    if all(k in state for k in ("refl_d", "vi_d")):
        tasks.append(("step56", generate_step56_figures, dict(
            refl_d=state["refl_d"],
            vi_d=state["vi_d"],
            plots_gdf=state.get("plots_gdf"),
            fig_dir=fig_dir,
            basemap_path=basemap_path,
            diagnostic_vi=diagnostic_vi,
        )))

    if all(k in state for k in ("plots_gdf", "refl_d", "image_qc_summary", "plot_qc_summary")):
        tasks.append(("step7", generate_step7_figures, dict(
            plots_gdf=state["plots_gdf"],
            refl_d=state["refl_d"],
            image_qc_summary=state["image_qc_summary"],
            plot_qc_summary=state["plot_qc_summary"],
            fig_dir=fig_dir,
        )))

    results: dict[str, list[Path]] = {}
    for name, fn, kwargs in tasks:
        try:
            results[name] = fn(**kwargs)
            # One line per step; per-figure "Saved ..." lines are DEBUG (hidden).
            logger.info("[Visualize] %s: %d figures saved to %s",
                        name, len(results[name]), fig_dir)
        except Exception as exc:
            logger.warning("%s figure generation failed: %s", name, exc)

    total = sum(len(v) for v in results.values())
    logger.info("[Visualize] Total figures: %d", total)
    return results
