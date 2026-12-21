"""
08_output/assembler.py
========================
Step 8.1: Assemble final pipeline outputs by merging reflectance,
vegetation-index, and quality-control DataFrames.

Three output levels (mirroring Step 5/6):

- **Output B** — Representative capture per plot.
- **Output C** — All qualified captures per (plot, capture).
- **Output D** — cos(obs_angle)-weighted average per plot.

Each merged DataFrame can be exported to CSV (R-ready) and/or
GeoPackage (QGIS-ready, with plot geometry attached).

Typical usage
-------------
    from pipeline.output.assembler import (
        assemble_output_b,
        assemble_output_c,
        assemble_output_d,
        export_csv,
        export_geopackage,
        assemble_and_export_all,
    )

    merged_b = assemble_output_b(refl_b, vi_b, plot_qc_summary)
    export_csv(merged_b, output_dir / "results_B.csv")
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "assemble_output_b",
    "assemble_output_c",
    "assemble_output_d",
    "export_csv",
    "export_geopackage",
    "assemble_and_export_all",
]

# M3M band ordering
_BAND_ORDER = ["Green", "Red", "RedEdge", "NIR"]


# ---------------------------------------------------------------------------
# Output B — Representative per plot
# ---------------------------------------------------------------------------


def assemble_output_b(
    refl_b: pd.DataFrame,
    vi_b: pd.DataFrame,
    plot_qc_summary: Optional[pd.DataFrame] = None,
    image_qc_summary: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merge reflectance Output B + VI Output B + QC into one DataFrame.

    Parameters
    ----------
    refl_b : pd.DataFrame
        From ``build_output_b_representative`` (Step 5.4).
        Columns: plot_id, capture_uuid, {band}_mean/std/median,
        n_vegetation_pixels, vegetation_coverage.
    vi_b : pd.DataFrame
        From ``build_vi_output_b`` (Step 6.2).
        Columns: plot_id, capture_uuid, {band}_mean/std/median,
        {VI}_mean/std/median, n_vegetation_pixels, vegetation_coverage.
    plot_qc_summary : pd.DataFrame or None
        From ``build_plot_qc_summary`` (Step 7.2).
        Columns: plot_id, n_flags, passed, FLAG_*.
    image_qc_summary : pd.DataFrame or None
        From ``build_image_qc_summary`` (Step 7.1).
        If provided, attaches image-level QC flags via capture_uuid.

    Returns
    -------
    pd.DataFrame
        Merged per-plot DataFrame sorted by plot_id.
    """
    # Start from VI output B (superset: has both band + VI columns)
    merged = vi_b.copy()

    # Supplement any reflectance columns missing from VI output
    merged = _merge_reflectance_columns(merged, refl_b)

    # Attach plot QC flags
    if plot_qc_summary is not None and len(plot_qc_summary) > 0:
        qc_cols = [c for c in plot_qc_summary.columns if c != "plot_id"]
        qc_prefixed = plot_qc_summary[["plot_id"] + qc_cols].copy()
        qc_prefixed = qc_prefixed.rename(
            columns={c: f"plot_qc_{c}" for c in qc_cols},
        )
        merged = merged.merge(qc_prefixed, on="plot_id", how="left")

    # Attach image QC flags
    if image_qc_summary is not None and len(image_qc_summary) > 0:
        merged = _attach_image_qc(merged, image_qc_summary)

    if len(merged) > 0:
        merged = merged.sort_values("plot_id").reset_index(drop=True)

    logger.info(
        "Assembled Output B: %d rows × %d columns.",
        len(merged), len(merged.columns),
    )
    return merged


# ---------------------------------------------------------------------------
# Output C — All captures per (plot, capture)
# ---------------------------------------------------------------------------


def assemble_output_c(
    refl_c: pd.DataFrame,
    vi_c: pd.DataFrame,
    image_qc_summary: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merge reflectance Output C + VI Output C into one DataFrame.

    Parameters
    ----------
    refl_c : pd.DataFrame
        From ``build_output_c_all_captures`` (Step 5.4).
    vi_c : pd.DataFrame
        From ``build_vi_output_c`` (Step 6.2).
    image_qc_summary : pd.DataFrame or None
        From ``build_image_qc_summary`` (Step 7.1).

    Returns
    -------
    pd.DataFrame
        Merged per-(plot, capture) DataFrame.
    """
    merged = vi_c.copy()

    # Supplement reflectance columns
    merged = _merge_reflectance_columns(merged, refl_c)

    # Attach image QC flags
    if image_qc_summary is not None and len(image_qc_summary) > 0:
        merged = _attach_image_qc(merged, image_qc_summary)

    if len(merged) > 0:
        merged = merged.sort_values(
            ["plot_id", "view_zenith_deg"],
        ).reset_index(drop=True)

    logger.info(
        "Assembled Output C: %d rows × %d columns.",
        len(merged), len(merged.columns),
    )
    return merged


# ---------------------------------------------------------------------------
# Output D — Weighted average per plot
# ---------------------------------------------------------------------------


def assemble_output_d(
    refl_d: pd.DataFrame,
    vi_d: pd.DataFrame,
    plot_qc_summary: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merge reflectance Output D + VI Output D + QC into one DataFrame.

    Parameters
    ----------
    refl_d : pd.DataFrame
        From ``build_output_d_weighted_average`` (Step 5.4).
    vi_d : pd.DataFrame
        From ``build_vi_output_d`` (Step 6.2).
    plot_qc_summary : pd.DataFrame or None
        From ``build_plot_qc_summary`` (Step 7.2).

    Returns
    -------
    pd.DataFrame
        Merged per-plot weighted-average DataFrame.
    """
    merged = vi_d.copy()

    # Supplement reflectance columns from refl_d
    merged = _merge_reflectance_columns(
        merged, refl_d, join_keys=["plot_id"],
    )

    # Attach plot QC flags
    if plot_qc_summary is not None and len(plot_qc_summary) > 0:
        qc_cols = [c for c in plot_qc_summary.columns if c != "plot_id"]
        qc_prefixed = plot_qc_summary[["plot_id"] + qc_cols].copy()
        qc_prefixed = qc_prefixed.rename(
            columns={c: f"plot_qc_{c}" for c in qc_cols},
        )
        merged = merged.merge(qc_prefixed, on="plot_id", how="left")

    if len(merged) > 0:
        merged = merged.sort_values("plot_id").reset_index(drop=True)

    logger.info(
        "Assembled Output D: %d rows × %d columns.",
        len(merged), len(merged.columns),
    )
    return merged


# ---------------------------------------------------------------------------
# Export — CSV
# ---------------------------------------------------------------------------


def export_csv(
    df: pd.DataFrame,
    output_path: Path | str,
    float_format: str = "%.6f",
) -> Path:
    """Export a DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Data to export.
    output_path : Path or str
        Output file path.
    float_format : str
        Format string for floating-point columns.

    Returns
    -------
    Path
        Absolute path of the saved CSV.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format=float_format)
    logger.info("Exported CSV: %s (%d rows).", out, len(df))
    return out.resolve()


# ---------------------------------------------------------------------------
# Export — GeoPackage
# ---------------------------------------------------------------------------


def export_geopackage(
    df: pd.DataFrame,
    plots_gdf: "gpd.GeoDataFrame",
    output_path: Path | str,
    layer_name: str = "results",
) -> Path:
    """Join results with plot geometry and export as GeoPackage.

    Parameters
    ----------
    df : pd.DataFrame
        Assembled results (must have ``plot_id`` column).
    plots_gdf : gpd.GeoDataFrame
        Plot boundaries from shapefile (must have ``plot_id`` and
        ``geometry`` columns).
    output_path : Path or str
        Output .gpkg file path.
    layer_name : str
        Layer name inside the GeoPackage.

    Returns
    -------
    Path
        Absolute path of the saved GeoPackage.

    Raises
    ------
    ImportError
        If geopandas is not installed.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            "geopandas is required for GeoPackage export. "
            "Install with: pip install geopandas"
        ) from exc

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Ensure plot_id types match
    df = df.copy()
    df["plot_id"] = df["plot_id"].astype(str)
    geom_df = plots_gdf[["plot_id", "geometry"]].copy()
    geom_df["plot_id"] = geom_df["plot_id"].astype(str)

    gdf = geom_df.merge(df, on="plot_id", how="right")
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=plots_gdf.crs)

    gdf.to_file(str(out), layer=layer_name, driver="GPKG")
    logger.info(
        "Exported GeoPackage: %s (layer='%s', %d features).",
        out, layer_name, len(gdf),
    )
    return out.resolve()


# ---------------------------------------------------------------------------
# High-level: assemble and export everything
# ---------------------------------------------------------------------------


def assemble_and_export_all(
    refl_b: pd.DataFrame,
    refl_c: pd.DataFrame,
    refl_d: pd.DataFrame,
    vi_b: pd.DataFrame,
    vi_c: pd.DataFrame,
    vi_d: pd.DataFrame,
    plot_qc_summary: Optional[pd.DataFrame] = None,
    image_qc_summary: Optional[pd.DataFrame] = None,
    plots_gdf: Optional["gpd.GeoDataFrame"] = None,
    output_dir: Path | str = "results",
    csv_prefix: str = "results",
    gpkg_prefix: str = "results",
    date_tag: Optional[str] = None,
) -> dict[str, Path]:
    """Assemble all outputs and export to CSV + optional GeoPackage.

    Parameters
    ----------
    refl_b, refl_c, refl_d : pd.DataFrame
        Reflectance Output B/C/D from Step 5.
    vi_b, vi_c, vi_d : pd.DataFrame
        VI Output B/C/D from Step 6.
    plot_qc_summary : pd.DataFrame or None
        Plot QC summary from Step 7.
    image_qc_summary : pd.DataFrame or None
        Image QC summary from Step 7.
    plots_gdf : gpd.GeoDataFrame or None
        Plot boundaries (for GeoPackage export).
    output_dir : Path or str
        Output directory.
    csv_prefix : str
        CSV filename prefix.
    gpkg_prefix : str
        GeoPackage filename prefix.
    date_tag : str or None
        Date string for filename (default: today YYYYMMDD).

    Returns
    -------
    dict[str, Path]
        Mapping of output name → file path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if date_tag is None:
        date_tag = datetime.now().strftime("%Y%m%d")

    exported: dict[str, Path] = {}

    # --- Assemble ---
    merged_b = assemble_output_b(
        refl_b, vi_b, plot_qc_summary, image_qc_summary,
    )
    merged_c = assemble_output_c(refl_c, vi_c, image_qc_summary)
    merged_d = assemble_output_d(refl_d, vi_d, plot_qc_summary)

    # Attach each plot's shapefile centroid so a plot_id built from ROW/COL
    # (see load_plot_boundaries's duplicate-plot_id fallback) can still be
    # traced back to a location on the ground.
    if plots_gdf is not None:
        merged_b = _attach_plot_centroid(merged_b, plots_gdf)
        merged_c = _attach_plot_centroid(merged_c, plots_gdf)
        merged_d = _attach_plot_centroid(merged_d, plots_gdf)

    # --- Export CSV ---
    csv_b = export_csv(
        merged_b, out_dir / f"{csv_prefix}_B_{date_tag}.csv",
    )
    csv_c = export_csv(
        merged_c, out_dir / f"{csv_prefix}_C_{date_tag}.csv",
    )
    csv_d = export_csv(
        merged_d, out_dir / f"{csv_prefix}_D_{date_tag}.csv",
    )
    exported["csv_b"] = csv_b
    exported["csv_c"] = csv_c
    exported["csv_d"] = csv_d

    # --- Export GeoPackage (B and D only — per-plot) ---
    if plots_gdf is not None:
        try:
            gpkg_b = export_geopackage(
                merged_b, plots_gdf,
                out_dir / f"{gpkg_prefix}_B_{date_tag}.gpkg",
                layer_name="output_b_representative",
            )
            gpkg_d = export_geopackage(
                merged_d, plots_gdf,
                out_dir / f"{gpkg_prefix}_D_{date_tag}.gpkg",
                layer_name="output_d_weighted_avg",
            )
            exported["gpkg_b"] = gpkg_b
            exported["gpkg_d"] = gpkg_d
        except ImportError:
            logger.warning(
                "geopandas not available — skipping GeoPackage export.",
            )
        except Exception:
            logger.exception("GeoPackage export failed.")

    # --- Export image QC summary CSV ---
    if image_qc_summary is not None and len(image_qc_summary) > 0:
        csv_img_qc = export_csv(
            image_qc_summary,
            out_dir / f"image_qc_summary_{date_tag}.csv",
        )
        exported["csv_image_qc"] = csv_img_qc

    # --- Export plot QC summary CSV ---
    if plot_qc_summary is not None and len(plot_qc_summary) > 0:
        csv_plot_qc = export_csv(
            plot_qc_summary,
            out_dir / f"plot_qc_summary_{date_tag}.csv",
        )
        exported["csv_plot_qc"] = csv_plot_qc

    logger.info(
        "All outputs exported: %d files to %s.",
        len(exported), out_dir,
    )
    return exported


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _merge_reflectance_columns(
    target: pd.DataFrame,
    source: pd.DataFrame,
    join_keys: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Add missing reflectance columns from *source* into *target*.

    Only columns not already present in *target* are added.

    Parameters
    ----------
    target : pd.DataFrame
        Primary DataFrame (VI output — already has band columns).
    source : pd.DataFrame
        Reflectance DataFrame (may have additional columns).
    join_keys : list[str] or None
        Columns to join on. Default: ``["plot_id", "capture_uuid"]``
        if both exist, otherwise ``["plot_id"]``.

    Returns
    -------
    pd.DataFrame
        Target with supplementary columns added.
    """
    if source is None or len(source) == 0:
        return target
    if len(target) == 0:
        return target

    # Determine join keys
    if join_keys is None:
        if "capture_uuid" in target.columns and "capture_uuid" in source.columns:
            join_keys = ["plot_id", "capture_uuid"]
        else:
            join_keys = ["plot_id"]

    # Find columns present in source but not in target
    existing_cols = set(target.columns)
    new_cols = [
        c for c in source.columns
        if c not in existing_cols and c not in join_keys
    ]

    if not new_cols:
        return target

    merge_subset = source[join_keys + new_cols].copy()
    merged = target.merge(merge_subset, on=join_keys, how="left")

    logger.debug(
        "Supplemented %d columns from reflectance: %s",
        len(new_cols), new_cols,
    )
    return merged


def _attach_plot_centroid(
    df: pd.DataFrame,
    plots_gdf: "gpd.GeoDataFrame",
) -> pd.DataFrame:
    """Attach each plot's centroid (x, y, in the shapefile's CRS) as
    ``plot_center_x``/``plot_center_y`` columns, for traceability.

    Parameters
    ----------
    df : pd.DataFrame
        Must have a ``plot_id`` column.
    plots_gdf : gpd.GeoDataFrame
        Plot boundaries (must have ``plot_id`` and ``geometry`` columns).

    Returns
    -------
    pd.DataFrame
        `df` with two extra columns; unchanged if `df` has no rows/plot_id.
    """
    if len(df) == 0 or "plot_id" not in df.columns:
        return df

    centroids = pd.DataFrame({
        "plot_id": plots_gdf["plot_id"].astype(str),
        "plot_center_x": plots_gdf.geometry.centroid.x,
        "plot_center_y": plots_gdf.geometry.centroid.y,
    })

    df = df.copy()
    df["plot_id"] = df["plot_id"].astype(str)
    return df.merge(centroids, on="plot_id", how="left")


def _attach_image_qc(
    df: pd.DataFrame,
    image_qc_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Attach image-level QC columns via capture_uuid.

    Parameters
    ----------
    df : pd.DataFrame
        Must have ``capture_uuid`` column.
    image_qc_summary : pd.DataFrame
        From ``build_image_qc_summary``.

    Returns
    -------
    pd.DataFrame
        With prefixed image_qc_* columns.
    """
    if "capture_uuid" not in df.columns:
        logger.debug("No capture_uuid in target — skipping image QC attach.")
        return df

    qc_cols = [
        c for c in image_qc_summary.columns
        if c not in ("capture_uuid", "capture_idx")
    ]
    qc_subset = image_qc_summary[["capture_uuid"] + qc_cols].copy()
    qc_subset = qc_subset.rename(
        columns={c: f"image_qc_{c}" for c in qc_cols},
    )

    merged = df.merge(qc_subset, on="capture_uuid", how="left")
    return merged
