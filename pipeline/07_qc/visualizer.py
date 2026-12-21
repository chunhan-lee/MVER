"""
07_qc/visualizer.py
====================
Step 7.3: QC visualisation report generation.

Produces diagnostic plots for field-level quality assessment:

1. **NDVI heatmap** — Field map coloured by plot mean NDVI.
2. **QC problem map** — Field map annotated with QC flag markers.
3. **Reflectance quality chart** — Per-band distribution for sampled plots.
4. **QC summary dashboard** — Flag frequency bar chart + pass/fail pie.

Typical usage
-------------
    from pipeline.qc.visualizer import (
        plot_ndvi_heatmap,
        plot_qc_problem_map,
        plot_reflectance_quality,
        plot_qc_summary_dashboard,
    )

    plot_ndvi_heatmap(plot_gdf, ndvi_col="NDVI_mean", out_dir=out)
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

try:
    import geopandas as gpd
    _HAS_GEOPANDAS = True
except ImportError:
    _HAS_GEOPANDAS = False

logger = logging.getLogger(__name__)

__all__ = [
    "plot_ndvi_heatmap",
    "plot_qc_problem_map",
    "plot_reflectance_quality",
    "plot_qc_summary_dashboard",
]

# M3M band ordering
_BAND_ORDER = ["Green", "Red", "RedEdge", "NIR"]
_BAND_COLORS = {
    "Green": "#27ae60",
    "Red": "#c0392b",
    "RedEdge": "#e67e22",
    "NIR": "#2c3e50",
}


# ---------------------------------------------------------------------------
# Figure 1: NDVI heatmap
# ---------------------------------------------------------------------------


def plot_ndvi_heatmap(
    plot_gdf: pd.DataFrame,
    ndvi_col: str = "NDVI_mean",
    out_dir: Optional[Path] = None,
    filename: str = "qc_ndvi_heatmap.png",
    title: str = "Field NDVI Map (Plot Level)",
    dpi: int = 150,
) -> Optional[Path]:
    """Generate a field map coloured by plot-level mean NDVI.

    Parameters
    ----------
    plot_gdf : GeoDataFrame or DataFrame
        Must have a geometry column and ``ndvi_col``.  If a plain
        DataFrame with ``centroid_x`` / ``centroid_y``, scatter plot
        is used as fallback.
    ndvi_col : str
        Column name for NDVI values.
    out_dir : Path or None
        Output directory.  If None, figure is not saved.
    filename : str
        Output filename.
    title : str
        Figure title.
    dpi : int
        Output DPI.

    Returns
    -------
    Path or None
        Path to the saved figure, or None.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    if _HAS_GEOPANDAS and hasattr(plot_gdf, "geometry") and plot_gdf.geometry is not None:
        # GeoDataFrame: polygon fill
        has_ndvi = ndvi_col in plot_gdf.columns
        if has_ndvi:
            vmin = plot_gdf[ndvi_col].quantile(0.02)
            vmax = plot_gdf[ndvi_col].quantile(0.98)
            plot_gdf.plot(
                column=ndvi_col,
                ax=ax,
                cmap="RdYlGn",
                vmin=vmin,
                vmax=vmax,
                edgecolor="black",
                linewidth=0.5,
                legend=True,
                legend_kwds={"label": ndvi_col, "shrink": 0.6},
            )
        else:
            plot_gdf.plot(ax=ax, facecolor="#cccccc", edgecolor="black",
                          linewidth=0.5)
            logger.warning("Column '%s' not found — plotting geometry only.", ndvi_col)

        # Annotate plot IDs
        if "plot_id" in plot_gdf.columns:
            for _, row in plot_gdf.iterrows():
                centroid = row.geometry.centroid if hasattr(row, "geometry") else None
                if centroid is not None:
                    ax.annotate(
                        str(row["plot_id"]),
                        xy=(centroid.x, centroid.y),
                        fontsize=5,
                        ha="center",
                        va="center",
                        color="black",
                        weight="bold",
                    )
    else:
        # Fallback: scatter plot with centroid coordinates
        if "centroid_x" in plot_gdf.columns and "centroid_y" in plot_gdf.columns:
            vals = plot_gdf.get(ndvi_col, pd.Series(dtype=float))
            sc = ax.scatter(
                plot_gdf["centroid_x"],
                plot_gdf["centroid_y"],
                c=vals if len(vals) > 0 else "gray",
                cmap="RdYlGn",
                s=80,
                edgecolors="black",
                linewidths=0.5,
            )
            plt.colorbar(sc, ax=ax, label=ndvi_col, shrink=0.6)
        else:
            logger.warning("No geometry or centroid columns — empty map.")

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    ax.set_aspect("equal")
    plt.tight_layout()

    saved_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_path = out_dir / filename
        fig.savefig(saved_path, dpi=dpi)
        logger.info("Saved %s.", saved_path)

    plt.close(fig)
    return saved_path


# ---------------------------------------------------------------------------
# Figure 2: QC problem map
# ---------------------------------------------------------------------------


def plot_qc_problem_map(
    plot_gdf: pd.DataFrame,
    qc_summary_df: pd.DataFrame,
    out_dir: Optional[Path] = None,
    filename: str = "qc_problem_map.png",
    title: str = "QC Problem Map",
    dpi: int = 150,
) -> Optional[Path]:
    """Generate a field map annotating plots with QC flags.

    Parameters
    ----------
    plot_gdf : GeoDataFrame or DataFrame
        Must have geometry and ``plot_id``.
    qc_summary_df : pd.DataFrame
        From ``build_plot_qc_summary()``.  Columns: plot_id, passed,
        FLAG_LOW_COVERAGE, FLAG_LOW_PIXEL, FLAG_HIGH_VZA, FLAG_OUTLIER_VI.
    out_dir, filename, title, dpi : standard plot params.

    Returns
    -------
    Path or None
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Merge QC info
    merged = plot_gdf.copy()
    if "plot_id" in merged.columns and "plot_id" in qc_summary_df.columns:
        merged["plot_id"] = merged["plot_id"].astype(str)
        qc_tmp = qc_summary_df.copy()
        qc_tmp["plot_id"] = qc_tmp["plot_id"].astype(str)
        merged = merged.merge(qc_tmp, on="plot_id", how="left")

    # Colour: green = pass, red = fail
    if "passed" in merged.columns:
        colors = merged["passed"].map({True: "#2ecc71", False: "#e74c3c"})
        colors = colors.fillna("#cccccc")
    else:
        colors = "#cccccc"

    if _HAS_GEOPANDAS and hasattr(merged, "geometry") and merged.geometry is not None:
        merged.plot(ax=ax, color=colors, edgecolor="black", linewidth=0.5)

        # Annotate flag symbols on failed plots
        flag_symbols = {
            "FLAG_LOW_COVERAGE": "C",
            "FLAG_LOW_PIXEL": "P",
            "FLAG_HIGH_VZA": "V",
            "FLAG_OUTLIER_VI": "O",
        }
        for _, row in merged.iterrows():
            if row.get("passed", True):
                continue
            centroid = row.geometry.centroid
            markers = []
            for flag_col, symbol in flag_symbols.items():
                if row.get(flag_col, False):
                    markers.append(symbol)
            label = ",".join(markers) if markers else "?"
            ax.annotate(
                label,
                xy=(centroid.x, centroid.y),
                fontsize=6,
                ha="center",
                va="center",
                color="white",
                weight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor="#e74c3c",
                    alpha=0.8,
                ),
            )
    else:
        # Fallback: scatter
        if "centroid_x" in merged.columns and "centroid_y" in merged.columns:
            ax.scatter(
                merged["centroid_x"],
                merged["centroid_y"],
                c=colors,
                s=80,
                edgecolors="black",
                linewidths=0.5,
            )

    # Legend
    legend_patches = [
        mpatches.Patch(color="#2ecc71", label="Pass"),
        mpatches.Patch(color="#e74c3c", label="Fail"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=9)

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    ax.set_aspect("equal")
    plt.tight_layout()

    saved_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_path = out_dir / filename
        fig.savefig(saved_path, dpi=dpi)
        logger.info("Saved %s.", saved_path)

    plt.close(fig)
    return saved_path


# ---------------------------------------------------------------------------
# Figure 3: Reflectance quality chart
# ---------------------------------------------------------------------------


def plot_reflectance_quality(
    plot_df: pd.DataFrame,
    n_samples: int = 10,
    out_dir: Optional[Path] = None,
    filename: str = "qc_reflectance_quality.png",
    title: str = "Reflectance Quality Check (Sampled Plots)",
    dpi: int = 150,
    seed: int = 42,
) -> Optional[Path]:
    """Per-band reflectance distribution for sampled plots.

    Parameters
    ----------
    plot_df : pd.DataFrame
        One row per plot with columns: plot_id,
        {band}_mean, {band}_std for each band.
    n_samples : int
        Number of plots to sample for the chart.
    out_dir, filename, title, dpi : standard plot params.
    seed : int
        Random seed for reproducible sampling.

    Returns
    -------
    Path or None
    """
    # Identify available bands
    available_bands = [
        b for b in _BAND_ORDER
        if f"{b}_mean" in plot_df.columns
    ]
    if not available_bands:
        logger.warning("No band columns found — skipping reflectance quality plot.")
        return None

    # Sample plots
    rng = np.random.RandomState(seed)
    n_sample = min(n_samples, len(plot_df))
    sample_idx = rng.choice(len(plot_df), size=n_sample, replace=False)
    sample_df = plot_df.iloc[sorted(sample_idx)]

    fig, axes = plt.subplots(
        1, len(available_bands),
        figsize=(4 * len(available_bands), 5),
        sharey=True,
    )
    if len(available_bands) == 1:
        axes = [axes]

    for ax, band in zip(axes, available_bands):
        means = sample_df[f"{band}_mean"].values
        stds_col = f"{band}_std"
        stds = (
            sample_df[stds_col].values
            if stds_col in sample_df.columns
            else np.zeros_like(means)
        )
        plot_ids = sample_df["plot_id"].values

        x = np.arange(n_sample)
        color = _BAND_COLORS.get(band, "#3498db")
        ax.bar(x, means, yerr=stds, color=color, alpha=0.85,
               capsize=3, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(plot_ids, rotation=45, fontsize=7, ha="right")
        ax.set_title(band, fontsize=11)
        ax.set_xlabel("Plot")

        # Reflectance range lines
        ax.axhline(0, color="gray", ls="--", lw=0.5)
        ax.axhline(1, color="gray", ls="--", lw=0.5, label="Max reflectance")

    axes[0].set_ylabel("Reflectance")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()

    saved_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_path = out_dir / filename
        fig.savefig(saved_path, dpi=dpi)
        logger.info("Saved %s.", saved_path)

    plt.close(fig)
    return saved_path


# ---------------------------------------------------------------------------
# Figure 4: QC summary dashboard
# ---------------------------------------------------------------------------


def plot_qc_summary_dashboard(
    image_qc_df: Optional[pd.DataFrame] = None,
    plot_qc_df: Optional[pd.DataFrame] = None,
    out_dir: Optional[Path] = None,
    filename: str = "qc_summary_dashboard.png",
    title: str = "QC Summary Dashboard",
    dpi: int = 150,
) -> Optional[Path]:
    """Generate a QC summary dashboard with flag frequency + pass/fail pie.

    Parameters
    ----------
    image_qc_df : pd.DataFrame or None
        From ``build_image_qc_summary()``.
    plot_qc_df : pd.DataFrame or None
        From ``build_plot_qc_summary()``.
    out_dir, filename, title, dpi : standard plot params.

    Returns
    -------
    Path or None
    """
    n_panels = sum([image_qc_df is not None, plot_qc_df is not None])
    if n_panels == 0:
        logger.warning("No QC data provided — skipping dashboard.")
        return None

    fig, axes = plt.subplots(2, n_panels, figsize=(6 * n_panels, 8))
    if n_panels == 1:
        axes = axes.reshape(2, 1)

    col_idx = 0

    # --- Image-level QC ---
    if image_qc_df is not None:
        _draw_flag_bars(
            axes[0, col_idx],
            image_qc_df,
            flag_columns=[
                "FLAG_RTK", "FLAG_SURVEY", "FLAG_VZA",
                "FLAG_ALIGN", "FLAG_REFLECTANCE", "FLAG_DLS",
            ],
            title="Image-Level Flag Frequency",
        )
        _draw_pass_fail_pie(
            axes[1, col_idx],
            image_qc_df,
            title="Image QC Pass/Fail",
        )
        col_idx += 1

    # --- Plot-level QC ---
    if plot_qc_df is not None:
        _draw_flag_bars(
            axes[0, col_idx],
            plot_qc_df,
            flag_columns=[
                "FLAG_LOW_COVERAGE", "FLAG_LOW_PIXEL",
                "FLAG_HIGH_VZA", "FLAG_OUTLIER_VI",
            ],
            title="Plot-Level Flag Frequency",
        )
        _draw_pass_fail_pie(
            axes[1, col_idx],
            plot_qc_df,
            title="Plot QC Pass/Fail",
        )

    fig.suptitle(title, fontsize=14, weight="bold")
    plt.tight_layout()

    saved_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_path = out_dir / filename
        fig.savefig(saved_path, dpi=dpi)
        logger.info("Saved %s.", saved_path)

    plt.close(fig)
    return saved_path


# ---------------------------------------------------------------------------
# Helper: bar chart of flag counts
# ---------------------------------------------------------------------------


def _draw_flag_bars(
    ax: plt.Axes,
    qc_df: pd.DataFrame,
    flag_columns: list[str],
    title: str = "",
) -> None:
    """Draw horizontal bar chart of flag counts."""
    available = [c for c in flag_columns if c in qc_df.columns]
    if not available:
        ax.set_visible(False)
        return

    counts = [int(qc_df[c].sum()) for c in available]
    labels = [c.replace("FLAG_", "") for c in available]
    colors = plt.cm.Set2(np.linspace(0, 1, len(available)))

    y = np.arange(len(available))
    ax.barh(y, counts, color=colors, edgecolor="white", height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Count")
    ax.set_title(title, fontsize=11)

    # Annotate counts
    for i, count in enumerate(counts):
        ax.text(count + 0.3, i, str(count), va="center", fontsize=9)


# ---------------------------------------------------------------------------
# Helper: pass/fail pie chart
# ---------------------------------------------------------------------------


def _draw_pass_fail_pie(
    ax: plt.Axes,
    qc_df: pd.DataFrame,
    title: str = "",
) -> None:
    """Draw pass/fail pie chart."""
    if "passed" not in qc_df.columns:
        ax.set_visible(False)
        return

    n_pass = int(qc_df["passed"].sum())
    n_fail = len(qc_df) - n_pass
    total = len(qc_df)

    if total == 0:
        ax.set_visible(False)
        return

    sizes = [n_pass, n_fail]
    labels = [f"Pass ({n_pass})", f"Fail ({n_fail})"]
    colors = ["#2ecc71", "#e74c3c"]
    explode = (0, 0.05) if n_fail > 0 else (0, 0)

    ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        explode=explode,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    ax.set_title(title, fontsize=11)
