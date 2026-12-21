"""
09_report/report_builder.py
============================
Step 11.4: Collect pipeline artefacts and render a self-contained
HTML quality report (with optional PDF export).

The report has 6 sections:
    1. Executive Summary
    2. Data Acquisition Overview
    3. Radiometric Calibration
    4. Geolocation & Plot Assignment
    5. Reflectance & Vegetation Indices
    6. Quality Control

Typical usage
-------------
    from pipeline.report.report_builder import (
        collect_report_data, generate_quality_report,
    )

    data = collect_report_data(results_dir=Path("results/20250506"), cfg=cfg)
    html_path = generate_quality_report(data, results_dir)
"""

from __future__ import annotations

import base64
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "ReportData",
    "collect_report_data",
    "generate_quality_report",
]

# Module-level state for tracking first-occurrence acronyms in a report
_SEEN_ACRONYMS: set[str] = set()

# Full form mapping for acronyms to be expanded on first use
_ACRONYM_FULL: dict[str, str] = {
    "VZA": "View Zenith Angle",
    "GSD": "Ground Sampling Distance",
    "DLS": "Downwelling Light Sensor",
    "NMI": "Normalized Mutual Information",
    "NDVI": "Normalized Difference Vegetation Index",
}


# =====================================================================
# Data container
# =====================================================================


@dataclass(frozen=True)
class ReportData:
    """Immutable container for all data needed to render the report.

    Attributes
    ----------
    flight_date : str
        Flight date string (e.g. '20250506').
    generation_time : str
        ISO timestamp when the report was generated.
    n_captures : int
        Total number of captures found.
    n_retained : int
        Captures retained after VZA filter.
    n_plots : int
        Number of plots matched.
    n_vis : int
        Number of vegetation indices computed.
    pipeline_duration_s : float
        Total pipeline wall-clock time in seconds.
    step_timings : list[dict]
        Per-step timing records from PipelineRunLog.
    qc_pass_rate_image : float
        Fraction of images that passed QC (0–1).
    qc_pass_rate_plot : float
        Fraction of plots that passed QC (0–1).
    vi_summary : dict[str, dict]
        Key VI statistics {vi_name: {mean, std, min, max}}.
    figure_paths : dict[str, Path]
        Section label → figure file path mapping.
    config_snapshot : dict[str, Any]
        Flattened config key-value pairs.
    environment : dict[str, str]
        Python/library version info.
    warnings : list[str]
        Pipeline warnings.
    errors : list[str]
        Pipeline errors.
    image_qc_summary : pd.DataFrame | None
        Image-level QC summary DataFrame.
    plot_qc_summary : pd.DataFrame | None
        Plot-level QC summary DataFrame.
    outlier_summary : pd.DataFrame | None
        Robust outlier summary generated for Output D columns.
    """

    flight_date: str = ""
    generation_time: str = ""
    n_captures: int = 0
    n_retained: int = 0
    n_plots: int = 0
    n_vis: int = 35
    pipeline_duration_s: float = 0.0
    step_timings: tuple[dict[str, Any], ...] = ()
    qc_pass_rate_image: float = 0.0
    qc_pass_rate_plot: float = 0.0
    vi_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    figure_paths: dict[str, Path] = field(default_factory=dict)
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    image_qc_summary: Optional[pd.DataFrame] = None
    plot_qc_summary: Optional[pd.DataFrame] = None
    outlier_summary: Optional[pd.DataFrame] = None
    calibration_note: str = ""
    """Panel calibration timing label (e.g. 'Before-flight panel only')."""
    panel_saturation_warnings: tuple[str, ...] = ()
    """Per-band panel saturation warnings (e.g. 'Green: 85.3% saturated')."""
    sensor_metadata: dict[str, str] = field(default_factory=dict)
    """Key sensor/flight parameters extracted from image metadata."""


# =====================================================================
# Data collection
# =====================================================================


def collect_report_data(
    results_dir: Path,
    cfg: Optional[dict[str, Any]] = None,
    run_log: Optional[Any] = None,
    state: Optional[dict[str, Any]] = None,
) -> ReportData:
    """Scan *results_dir* and assemble a :class:`ReportData` instance.

    Parameters
    ----------
    results_dir : Path
        Per-date output directory (e.g. ``results/20250506``).
    cfg : dict or None
        Pipeline configuration dict.
    run_log : PipelineRunLog or None
        Pipeline run-log with step timings and metadata.
    state : dict or None
        Pipeline ``state`` dict with intermediate results.

    Returns
    -------
    ReportData
    """
    results_dir = Path(results_dir)
    flight_date = results_dir.name
    generation_time = datetime.now().isoformat(timespec="seconds")

    # -- Defaults from state / run_log ---------------------------------
    n_captures = 0
    n_retained = 0
    n_plots = 0
    n_vis = 35
    pipeline_duration_s = 0.0
    step_timings: list[dict[str, Any]] = []
    config_snapshot: dict[str, Any] = {}
    environment: dict[str, str] = {}
    warnings_list: list[str] = []
    errors_list: list[str] = []

    if run_log is not None:
        pipeline_duration_s = getattr(run_log, "total_duration_s", 0.0)
        config_snapshot = getattr(run_log, "config_snapshot", {})
        environment = getattr(run_log, "environment", {})
        warnings_list = list(getattr(run_log, "warnings", []))
        errors_list = list(getattr(run_log, "errors", []))
        for step in getattr(run_log, "steps", []):
            step_timings.append({
                "name": step.step_name,
                "status": step.status,
                "duration_s": step.duration_s,
                "details": step.details,
            })
    else:
        # Try to recover step timings and total duration from saved pipeline_log_*.txt
        _dur, _timings = _parse_run_log_file(results_dir)
        if _dur > 0.0:
            pipeline_duration_s = _dur
        if _timings:
            step_timings = _timings

    if state is not None:
        meta_df = state.get("metadata_df")
        if meta_df is not None:
            n_captures = len(meta_df)
        retained_df = state.get("retained_metadata_df")
        if retained_df is not None:
            n_retained = len(retained_df)
        matches_df = state.get("matches_df")
        if matches_df is not None and "plot_id" in matches_df.columns:
            n_plots = int(matches_df["plot_id"].astype(str).nunique())
        else:
            assign_df = state.get("assignment_df")
            if assign_df is not None:
                n_plots = len(assign_df)

    # -- Figure paths --------------------------------------------------
    figure_paths = _collect_figure_paths(results_dir)

    # -- QC pass rates -------------------------------------------------
    image_qc_df = _try_read_csv(results_dir / "image_qc_summary.csv")
    plot_qc_df = _try_read_csv(results_dir / "plot_qc_summary.csv")
    outlier_df = _try_read_csv(results_dir / "output_d_outlier_summary.csv")

    qc_pass_image = _compute_pass_rate(image_qc_df)
    qc_pass_plot = _compute_pass_rate(plot_qc_df)

    # -- VI summary from Output D --------------------------------------
    vi_summary = _build_vi_summary(results_dir)

    # -- Calibration note from panel_info ------------------------------
    calibration_note = ""
    if state is not None:
        panel_info = state.get("panel_info")
        if panel_info is not None and hasattr(panel_info, "summary"):
            calibration_note = f"Panel capture used - {panel_info.summary}"

    # -- Sensor metadata from state["metadata_df"] ---------------------
    sensor_metadata: dict[str, str] = {}
    if state is not None:
        meta_df = state.get("metadata_df")
        if meta_df is None:
            meta_df = state.get("inline_metadata_df")
        if meta_df is not None and len(meta_df) > 0:
            sensor_metadata["Image Resolution"] = "2592 × 1944 px (5 MP)"
            # Focal length from XMP CalibratedFocalLength (per-band column)
            for col in ["nir_CalibratedFocalLength", "green_CalibratedFocalLength",
                        "CalibratedFocalLength"]:
                if col in meta_df.columns:
                    fl_px = float(meta_df[col].dropna().mean())
                    sensor_metadata["Focal Length (from XMP)"] = f"{fl_px:.0f} px"
                    break
            # Flight altitude from XMP RelativeAltitude
            if "RelativeAltitude" in meta_df.columns:
                alt_vals = meta_df["RelativeAltitude"].dropna()
                if len(alt_vals) > 0:
                    sensor_metadata["Flight Altitude (mean)"] = f"{alt_vals.mean():.1f} m AGL"
            # Capture date from filename or metadata
            bands = ["Green", "Red", "RedEdge", "NIR"]
            sensor_metadata["Spectral Bands"] = ", ".join(bands)

    # -- Panel saturation warnings from calib_coeffs -------------------
    panel_sat_warnings: list[str] = []
    if state is not None:
        calib_coeffs = state.get("calib_coeffs")
        if calib_coeffs is not None:
            for band_name, coeff in calib_coeffs.items():
                sat_pct = getattr(coeff, "panel_saturation_pct", 0.0)
                if sat_pct > 50.0:
                    panel_sat_warnings.append(
                        f"{band_name}: {sat_pct:.1f}% of panel pixels saturated "
                        f"(>{50.0:.0f}% threshold) — slope estimated from reliable bands"
                    )

    return ReportData(
        flight_date=flight_date,
        generation_time=generation_time,
        n_captures=n_captures,
        n_retained=n_retained,
        n_plots=n_plots,
        n_vis=n_vis,
        pipeline_duration_s=pipeline_duration_s,
        step_timings=tuple(step_timings),
        qc_pass_rate_image=qc_pass_image,
        qc_pass_rate_plot=qc_pass_plot,
        vi_summary=vi_summary,
        figure_paths=figure_paths,
        config_snapshot=config_snapshot,
        environment=environment,
        warnings=tuple(warnings_list),
        errors=tuple(errors_list),
        image_qc_summary=image_qc_df,
        plot_qc_summary=plot_qc_df,
        outlier_summary=outlier_df,
        calibration_note=calibration_note,
        panel_saturation_warnings=tuple(panel_sat_warnings),
        sensor_metadata=sensor_metadata,
    )


# =====================================================================
# HTML generation
# =====================================================================


def _parse_run_log_file(results_dir: Path) -> tuple[float, list[dict[str, Any]]]:
    """Parse total duration and step timings from a saved pipeline_log_*.txt file."""
    logs = sorted(results_dir.glob("pipeline_log_*.txt"))
    if not logs:
        return 0.0, []
    try:
        text = logs[-1].read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0, []

    duration_s = 0.0
    m = re.search(r"Total duration\s*:\s*([\d.]+)s", text)
    if m:
        duration_s = float(m.group(1))

    step_timings: list[dict[str, Any]] = []
    for m in re.finditer(
        r"^\s+\d+\.\s+\[.\]\s+(\S+)\s+([\d.]+)s\s+\((\w+)\)",
        text, re.MULTILINE,
    ):
        step_timings.append({
            "name": m.group(1),
            "duration_s": float(m.group(2)),
            "status": m.group(3),
            "details": {},
        })

    return duration_s, step_timings


def generate_quality_report(
    data: ReportData,
    output_dir: Path,
    export_pdf: bool = False,
) -> Path:
    """Render the quality report as a self-contained HTML file.

    Parameters
    ----------
    data : ReportData
        Collected report data.
    output_dir : Path
        Directory to write the report into.
    export_pdf : bool
        If True, also export PDF (requires weasyprint).

    Returns
    -------
    Path
        Path to the generated HTML file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    html = _render_html(data)

    html_path = output_dir / f"quality_report_{data.flight_date}.html"
    html_path.write_text(html, encoding="utf-8")
    logger.info("Quality report saved: %s", html_path)

    if export_pdf:
        pdf_path = _export_pdf(html, output_dir, data.flight_date)
        if pdf_path:
            logger.info("PDF report saved: %s", pdf_path)

    return html_path


# =====================================================================
# Private — figure collection
# =====================================================================


def _collect_figure_paths(results_dir: Path) -> dict[str, Path]:
    """Scan results directory for known figure files.

    Searches ``figures/`` and ``qc_figures/``
    sub-directories for PNG files.
    """
    paths: dict[str, Path] = {}

    search_dirs = [
        results_dir / "figures",
        results_dir / "qc_figures",
    ]

    for d in search_dirs:
        if d.is_dir():
            for png in sorted(d.glob("*.png")):
                paths[png.stem] = png

    return paths


# =====================================================================
# Private — CSV reading helpers
# =====================================================================


def _try_read_csv(path: Path) -> Optional[pd.DataFrame]:
    """Read CSV if it exists, else return None."""
    if path.is_file():
        try:
            return pd.read_csv(path)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", path, exc)
    return None


def _compute_pass_rate(df: Optional[pd.DataFrame]) -> float:
    """Compute QC pass rate from a summary DataFrame.

    Looks for a ``passed`` column with boolean values.
    """
    if df is None or df.empty:
        return 0.0
    if "passed" in df.columns:
        return float(df["passed"].mean())
    # Fallback: count rows with n_flags == 0
    if "n_flags" in df.columns:
        return float((df["n_flags"] == 0).mean())
    return 0.0


def _build_vi_summary(results_dir: Path) -> dict[str, dict[str, float]]:
    """Build key VI statistics from Output D CSV."""
    candidates = sorted(results_dir.glob("output_d_*.csv"))
    if not candidates:
        candidates = sorted(results_dir.glob("results_D_*.csv"))
    if not candidates:
        candidates = sorted(results_dir.glob("*_D_*.csv"))
    if not candidates:
        return {}

    try:
        df = pd.read_csv(candidates[0])
    except Exception:
        return {}

    key_vis = ["NDVI", "GNDVI", "NDRE", "EVI2", "SAVI", "MSAVI"]
    summary: dict[str, dict[str, float]] = {}
    for vi in key_vis:
        col = f"{vi}_weighted_mean"
        if col not in df.columns:
            col = f"{vi}_mean"
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        if vals.empty:
            continue
        summary[vi] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
            "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
        }

    return summary


# =====================================================================
# Private — Base64 embedding
# =====================================================================


def _embed_figure(path: Path) -> str:
    """Read a PNG file and return a base64 data-URI string."""
    if not path.is_file():
        return ""
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


# =====================================================================
# Private — HTML rendering
# =====================================================================


def _render_html(data: ReportData) -> str:
    """Render the complete HTML report from ReportData.

    Uses inline Python string building (no Jinja2 dependency).
    """
    # reset acronym first-use state for this report render
    _SEEN_ACRONYMS.clear()

    parts: list[str] = []
    parts.append(_html_head(data))
    parts.append('<body>\n<div class="container">\n')
    parts.append(_section_header(data))
    parts.append(_section_1_executive_summary(data))
    parts.append(_section_2_data_acquisition(data))
    parts.append(_section_3_calibration(data))
    parts.append(_section_4_geolocation(data))
    parts.append(_section_5_reflectance_vi(data))
    parts.append(_section_6_qc(data))
    parts.append(_section_footer(data))
    parts.append('</div>\n</body>\n</html>')
    return "\n".join(parts)


def _html_head(data: ReportData) -> str:
    """HTML <head> with embedded CSS."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Quality Report — {data.flight_date}</title>
<style>
:root {{
    --primary: #2c5282;
    --primary-light: #ebf4ff;
    --success: #276749;
    --warning: #c05621;
    --danger: #c53030;
    --text: #2d3748;
    --text-light: #718096;
    --border: #e2e8f0;
    --bg: #ffffff;
    --bg-alt: #f7fafc;
}}
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
        "Helvetica Neue", Arial, sans-serif;
    line-height: 1.6;
    color: var(--text);
    background: var(--bg-alt);
}}
.container {{
    max-width: 1000px;
    margin: 0 auto;
    padding: 2rem;
    background: var(--bg);
    box-shadow: 0 1px 3px rgba(0,0,0,.1);
}}
h1 {{ color: var(--primary); font-size: 1.8rem; margin-bottom: .5rem; }}
h2 {{
    color: var(--primary);
    font-size: 1.35rem;
    border-bottom: 2px solid var(--primary);
    padding-bottom: .3rem;
    margin: 2rem 0 1rem;
}}
h3 {{ font-size: 1.1rem; margin: 1.2rem 0 .5rem; }}
p, li {{ margin-bottom: .4rem; }}
table {{
    width: 100%;
    border-collapse: collapse;
    margin: 1rem 0;
    font-size: .9rem;
}}
th, td {{
    padding: .5rem .75rem;
    border: 1px solid var(--border);
    text-align: left;
}}
th {{ background: var(--primary-light); font-weight: 600; }}
tr:nth-child(even) {{ background: var(--bg-alt); }}
.badge {{
    display: inline-block;
    padding: .15rem .5rem;
    border-radius: .25rem;
    font-size: .8rem;
    font-weight: 600;
}}
.badge-success {{ background: #c6f6d5; color: var(--success); }}
.badge-warning {{ background: #fefcbf; color: var(--warning); }}
.badge-danger  {{ background: #fed7d7; color: var(--danger); }}
.stat-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 1rem;
    margin: 1rem 0;
}}
.stat-card {{
    background: var(--bg-alt);
    border: 1px solid var(--border);
    border-radius: .5rem;
    padding: 1rem;
    text-align: center;
}}
.stat-card .value {{
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--primary);
}}
.stat-card .label {{ color: var(--text-light); font-size: .85rem; }}
.figure-box {{
    margin: 1rem 0;
    text-align: center;
}}
.figure-box img {{
    max-width: 100%;
    height: auto;
    object-fit: contain;
    border: 1px solid var(--border);
    border-radius: .25rem;
}}
.figure-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0 1rem;
    align-items: start;
}}
.figure-row .figure-box {{
    margin: 0;
}}
.figure-box.wide {{
    grid-column: span 2;
}}
.plot-matrix-image {{
    width: 100%;
    max-width: 100%;
    max-height: none;
}}
.figure-box.tall img {{
    max-height: 540px;
    width: auto;
    margin: 0 auto;
}}
@media (max-width: 900px) {{
    .figure-box.wide {{
        grid-column: span 1;
    }}
}}
.map-image {{
    width: calc(100% + 1rem);
    max-width: calc(100% + 1rem);
    margin-left: -0.5rem;
}}
@media (max-width: 768px) {{
    .map-image {{
        width: 100%;
        max-width: 100%;
        margin-left: 0;
    }}
}}
.figure-box .caption {{
    color: var(--text-light);
    font-size: .85rem;
    margin-top: .3rem;
}}
details {{
    border: 1px solid var(--border);
    border-radius: .25rem;
    padding: .5rem 1rem;
    margin: .5rem 0;
}}
details summary {{
    cursor: pointer;
    font-weight: 600;
    color: var(--primary);
}}
.header-meta {{ color: var(--text-light); font-size: .9rem; }}
.footer {{ margin-top: 3rem; text-align: center; color: var(--text-light); font-size: .8rem; }}

@media print {{
    body {{ background: white; }}
    .container {{ box-shadow: none; max-width: 100%; padding: 1rem; }}
    details {{ border: none; }}
    details[open] > summary {{ display: none; }}
    h2 {{ page-break-before: always; }}
    h2:first-of-type {{ page-break-before: auto; }}
}}
</style>
</head>"""


def _section_header(data: ReportData) -> str:
    d = data.flight_date
    disp = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d
    dur_str = f"{data.pipeline_duration_s:.1f}s" if data.pipeline_duration_s > 0 else "N/A"
    return f"""
<h1>MVER — Quality Report</h1>
<p class="header-meta">
    Flight date: <strong>{disp}</strong> &nbsp;|&nbsp;
    Generated: {data.generation_time} &nbsp;|&nbsp;
    Duration: {dur_str}
</p>
"""


# ------------------------------------------------------------------
# Section 1: Executive Summary
# ------------------------------------------------------------------

def _section_1_executive_summary(data: ReportData) -> str:
    qc_img_pct = data.qc_pass_rate_image * 100
    qc_plt_pct = data.qc_pass_rate_plot * 100
    qc_img_cls = "badge-success" if qc_img_pct >= 90 else (
        "badge-warning" if qc_img_pct >= 70 else "badge-danger"
    )
    qc_plt_cls = "badge-success" if qc_plt_pct >= 90 else (
        "badge-warning" if qc_plt_pct >= 70 else "badge-danger"
    )

    html = f"""
<h2>1. Executive Summary</h2>
<div class="stat-grid">
    <div class="stat-card">
        <div class="value">{data.n_captures}</div>
        <div class="label">Total Captures</div>
    </div>
    <div class="stat-card">
        <div class="value">{data.n_retained}</div>
        <div class="label">Retained (VZA filter)</div>
    </div>
    <div class="stat-card">
        <div class="value">{data.n_plots}</div>
        <div class="label">Plots Matched</div>
    </div>
    <div class="stat-card">
        <div class="value">{data.n_vis}</div>
        <div class="label">Vegetation Indices</div>
    </div>
    <div class="stat-card">
        <div class="value"><span class="badge {qc_img_cls}">{qc_img_pct:.0f}%</span></div>
        <div class="label">Image QC Pass Rate</div>
    </div>
    <div class="stat-card">
        <div class="value"><span class="badge {qc_plt_cls}">{qc_plt_pct:.0f}%</span></div>
        <div class="label">Plot QC Pass Rate</div>
    </div>
</div>
"""

    # Step timings table
    if data.step_timings:
        html += '<h3>Pipeline Step Timings</h3>\n<table>\n'
        html += '<tr><th>#</th><th>Step</th><th>Status</th><th>Duration (s)</th></tr>\n'
        for i, s in enumerate(data.step_timings, 1):
            icon = "&#10003;" if s["status"] == "completed" else "&#10007;"
            html += (
                f'<tr><td>{i}</td><td>{s["name"]}</td>'
                f'<td>{icon} {s["status"]}</td>'
                f'<td>{s["duration_s"]:.1f}</td></tr>\n'
            )
        html += '</table>\n'

    # Warnings/Errors
    if data.warnings:
        html += f'<h3>Warnings ({len(data.warnings)})</h3>\n<ul>\n'
        for w in data.warnings:
            html += f'<li>{_esc(w)}</li>\n'
        html += '</ul>\n'
    if data.errors:
        html += f'<h3>Errors ({len(data.errors)})</h3>\n<ul>\n'
        for e in data.errors:
            html += f'<li>{_esc(e)}</li>\n'
        html += '</ul>\n'

    return html


# ------------------------------------------------------------------
# Section 2: Data Acquisition Overview
# ------------------------------------------------------------------

def _section_2_data_acquisition(data: ReportData) -> str:
    html = '<h2>2. Data Acquisition Overview</h2>\n'

    # Sensor specs (metadata-extractable values only)
    html += '<h3>Sensor Specifications</h3>\n<table>\n'
    html += '<tr><th>Parameter</th><th>Value</th></tr>\n'
    html += '<tr><td>Sensor</td><td>DJI Mavic 3 Multispectral (M3M)</td></tr>\n'
    if data.sensor_metadata:
        for k, v in data.sensor_metadata.items():
            html += f'<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>\n'
    else:
        # Fallback to known M3M constants when no state metadata available
        html += '<tr><td>Spectral Bands</td><td>Green, Red, RedEdge, NIR</td></tr>\n'
        html += '<tr><td>Image Resolution</td><td>2592 &times; 1944 px (5 MP)</td></tr>\n'
        html += '<tr><td>Focal Length (nominal)</td><td>4.34 mm (2170 px)</td></tr>\n'
    html += '</table>\n'

    # Key config values
    if data.config_snapshot:
        html += '<details><summary>Configuration Snapshot</summary>\n<table>\n'
        html += '<tr><th>Key</th><th>Value</th></tr>\n'
        for k, v in sorted(data.config_snapshot.items()):
            html += f'<tr><td><code>{_esc(str(k))}</code></td><td>{_esc(str(v))}</td></tr>\n'
        html += '</table>\n</details>\n'

    # Environment
    if data.environment:
        html += '<details><summary>Environment</summary>\n<table>\n'
        html += '<tr><th>Library</th><th>Version</th></tr>\n'
        for k, v in sorted(data.environment.items()):
            html += f'<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>\n'
        html += '</table>\n</details>\n'

    return html


# ------------------------------------------------------------------
# Section 3: Radiometric Calibration
# ------------------------------------------------------------------

def _section_3_calibration(data: ReportData) -> str:
    html = '<h2>3. Radiometric Calibration</h2>\n'
    html += '<p>Calibration pipeline: Dewarp &rarr; Vignette &rarr; DLS &rarr; Empirical Line.</p>\n'

    if data.calibration_note:
        css_class = "warn" if "skipped" in data.calibration_note.lower() else "info"
        html += (
            f'<p class="{css_class}" style="padding:6px 12px;border-left:4px solid '
            f'{"#e67e22" if css_class == "warn" else "#3498db"};background:'
            f'{"#fdf2e9" if css_class == "warn" else "#eaf2f8"};margin:8px 0;">'
            f'<strong>Panel calibration:</strong> {_esc(data.calibration_note)}</p>\n'
        )

    # Panel saturation warnings
    if data.panel_saturation_warnings:
        html += (
            '<div style="padding:8px 14px;border-left:4px solid #e74c3c;'
            'background:#fdedec;margin:8px 0;">\n'
            '<strong>\u26a0\ufe0f Panel Saturation Warning:</strong>\n<ul style="margin:4px 0;">\n'
        )
        for w in data.panel_saturation_warnings:
            html += f'<li>{_esc(w)}</li>\n'
        html += '</ul>\n</div>\n'

    # Dewarp displacement + vignette maps side by side
    if "dewarp_displacement" in data.figure_paths or "vignette_gain_maps" in data.figure_paths:
        html += '<div class="figure-row">\n'
        html += _figure_block(data, "dewarp_displacement")
        html += _figure_block(data, "vignette_gain_maps")
        html += '</div>\n'

    for name in ["panel_detection", "panel_crops",
                 "band_alignment",
                 "dls_irradiance", "calibration_pipeline"]:
        html += _figure_block(data, name)

    has_any = any(
        name in data.figure_paths
        for name in ["dewarp_displacement", "vignette_gain_maps",
                     "panel_detection", "panel_crops",
                     "band_alignment",
                     "dls_irradiance", "calibration_pipeline"]
    )
    if not has_any:
        html += '<p><em>No calibration figures available. '
        html += 'Run with <code>--visualize</code> to generate.</em></p>\n'

    return html


# ------------------------------------------------------------------
# Section 4: Geolocation & Plot Assignment
# ------------------------------------------------------------------

def _section_4_geolocation(data: ReportData) -> str:
    html = '<h2>4. Geolocation &amp; Plot Assignment</h2>\n'

    # Row 1: VZA histogram, Observation angle histogram, GSD histogram
    html += '<div class="figure-row">\n'
    html += _figure_block(data, "vza_histogram")
    html += _figure_block(data, "observation_angle_histogram")
    html += _figure_block(data, "gsd_histogram")
    html += '</div>\n'

    # Row 2: Footprint map only (spatial_matches_map and nadir_distance_map removed)
    if "footprint_map" in data.figure_paths:
        html += '<div class="figure-row">\n'
        html += _figure_block(data, "footprint_map")
        html += '</div>\n'

    if "plot_matrix" in data.figure_paths:
        html += '<div class="figure-row">\n'
        html += _figure_block(data, "plot_matrix")
        html += '</div>\n'

    has_any = any(
        name in data.figure_paths
        for name in [
            "footprint_map",
            "vza_histogram",
            "plot_matrix",
        ]
    )
    if not has_any:
        html += '<p><em>No geolocation figures available.</em></p>\n'

    return html


# ------------------------------------------------------------------
# Section 5: Reflectance & Vegetation Indices
# ------------------------------------------------------------------

def _section_5_reflectance_vi(data: ReportData) -> str:
    html = '<h2>5. Reflectance &amp; Vegetation Indices</h2>\n'

    # VI summary table
    if data.vi_summary:
        html += '<h3>Key Vegetation Index Statistics (Output D)</h3>\n'
        html += '<table>\n<tr><th>VI</th><th>Mean</th><th>Std</th><th>Min</th><th>Max</th></tr>\n'
        for vi, stats in data.vi_summary.items():
            html += (
                f'<tr><td>{vi}</td>'
                f'<td>{stats["mean"]:.4f}</td>'
                f'<td>{stats["std"]:.4f}</td>'
                f'<td>{stats["min"]:.4f}</td>'
                f'<td>{stats["max"]:.4f}</td></tr>\n'
            )
        html += '</table>\n'

    # Prefer a violin plot for reflectance distribution if available,
    # otherwise fall back to the existing boxplot figure.
    # Prefer any violin-style reflectance figure (flexible name matching),
    # otherwise fall back to the existing boxplot figure.
    reflectance_name = None
    for k in data.figure_paths.keys():
        lk = k.lower()
        if "reflectance" in lk and "violin" in lk:
            reflectance_name = k
            break
    if reflectance_name is None:
        # fallback candidates ordered
        for cand in ("reflectance_boxplot", "reflectance_violin", "violin_reflectance_ndvi"):
            if cand in data.figure_paths:
                reflectance_name = cand
                break
    if reflectance_name is None:
        reflectance_name = "reflectance_boxplot"

    # Place reflectance distribution and NDVI spatial map side-by-side
    # Spatial map is titled by the chosen diagnostic VI, not always NDVI.
    # config_snapshot is a flattened dict, so the key is e.g. "processing.diagnostic_vi".
    snap = data.config_snapshot or {}
    diag_vi = next((v for k, v in snap.items() if k.endswith("diagnostic_vi") and v),
                   "NDVI")
    html += '<div class="figure-row">\n'
    html += _figure_block(data, reflectance_name)
    html += _figure_block(data, "ndvi_spatial_map",
                          caption=f"{diag_vi} Spatial Distribution (Output D)")
    html += '</div>\n'

    if data.outlier_summary is not None and not data.outlier_summary.empty:
        html += '<h3>Output D Outlier Filter Summary</h3>\n'
        html += '<p>Robust IQR filtering was applied before rendering the reflectance violin plot. Flagged values were replaced with NaN for plotting only.</p>\n'
        html += '<table>\n<tr><th>Column</th><th>Outliers</th><th>Lower Bound</th><th>Upper Bound</th><th>Plot IDs</th></tr>\n'
        for _, row in data.outlier_summary.iterrows():
            html += (
                f'<tr><td>{row["column"]}</td>'
                f'<td>{int(row["n_outliers"]):d}</td>'
                f'<td>{float(row["lower_bound"]):.4f}</td>'
                f'<td>{float(row["upper_bound"]):.4f}</td>'
                f'<td>{row.get("plot_ids", "")}</td></tr>\n'
            )
        html += '</table>\n'

    if not data.vi_summary and reflectance_name not in data.figure_paths:
        html += '<p><em>No reflectance/VI data available.</em></p>\n'

    return html


# ------------------------------------------------------------------
# Section 6: Quality Control
# ------------------------------------------------------------------

def _section_6_qc(data: ReportData) -> str:
    html = '<h2>6. Quality Control</h2>\n'

    # Image QC summary
    if data.image_qc_summary is not None and not data.image_qc_summary.empty:
        n_img = len(data.image_qc_summary)
        n_pass = int(data.qc_pass_rate_image * n_img)
        html += f'<p>Image-level QC: <strong>{n_pass}/{n_img}</strong> passed.</p>\n'

        # Flag distribution table
        flag_cols = [c for c in data.image_qc_summary.columns if c.startswith("FLAG_")]
        if flag_cols:
            html += '<h3>Image QC Flag Distribution</h3>\n'
            html += '<table>\n<tr><th>Flag</th><th>Flagged Count</th><th>Rate</th></tr>\n'
            for fc in flag_cols:
                cnt = int(data.image_qc_summary[fc].sum())
                rate = cnt / n_img if n_img > 0 else 0.0
                html += f'<tr><td>{fc}</td><td>{cnt}</td><td>{rate:.1%}</td></tr>\n'
            html += '</table>\n'

    # Plot QC summary
    if data.plot_qc_summary is not None and not data.plot_qc_summary.empty:
        n_plt = len(data.plot_qc_summary)
        n_pass = int(data.qc_pass_rate_plot * n_plt)
        html += f'<p>Plot-level QC: <strong>{n_pass}/{n_plt}</strong> passed.</p>\n'

        flag_cols = [c for c in data.plot_qc_summary.columns if c.startswith("FLAG_")]
        if flag_cols:
            html += '<h3>Plot QC Flag Distribution</h3>\n'
            html += '<table>\n<tr><th>Flag</th><th>Flagged Count</th><th>Rate</th></tr>\n'
            for fc in flag_cols:
                cnt = int(data.plot_qc_summary[fc].sum())
                rate = cnt / n_plt if n_plt > 0 else 0.0
                html += f'<tr><td>{fc}</td><td>{cnt}</td><td>{rate:.1%}</td></tr>\n'
            html += '</table>\n'

    # If all image- and plot-level QC passed, stop after the flag distribution
    # tables and do not print the downstream QC diagnostic figures.
    all_qc_passed = (
        (data.qc_pass_rate_image >= 1.0) and (data.qc_pass_rate_plot >= 1.0)
    )

    if not all_qc_passed:
        for name in ["qc_ndvi_heatmap", "qc_problem_map",
                     "qc_reflectance_quality", "qc_summary_dashboard"]:
            html += _figure_block(data, name)

    return html


# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------

def _section_footer(data: ReportData) -> str:
    return f"""
<div class="footer">
    <hr>
    <p>MVER &mdash; Quality Report<br>
    Generated {data.generation_time} &bull; Flight date {data.flight_date}</p>
</div>
"""


# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------


def _infer_orientation(path: Path) -> tuple[str, Optional[float]]:
    """Return orientation label and aspect ratio if Pillow is available."""
    try:
        from PIL import Image  # type: ignore[import-untyped]
    except Exception:
        return "", None

    try:
        with Image.open(path) as img:
            width, height = img.size
    except Exception:
        return "", None

    if height <= 0:
        return "", None

    ratio = width / height
    if ratio >= 1.35:
        return "wide", ratio
    if ratio <= 0.75:
        return "tall", ratio
    return "square", ratio


def _figure_block(data: ReportData, name: str, caption: Optional[str] = None) -> str:
    """Return HTML for an embedded figure, or empty string if missing."""
    path = data.figure_paths.get(name)
    if path is None:
        return ""
    b64 = _embed_figure(path)
    if not b64:
        return ""
    if caption is None:
        caption = _format_figure_caption(name)
    orientation, aspect_ratio = _infer_orientation(path)

    box_classes = ["figure-box"]
    if orientation in {"wide", "tall"}:
        box_classes.append(orientation)
    if name == "plot_matrix":
        box_classes.append("wide")

    img_classes: list[str] = []
    if "map" in name.lower() or name.lower().endswith("_map"):
        img_classes.append("map-image")
    if name == "plot_matrix":
        img_classes.append("plot-matrix-image")

    class_attr = " ".join(box_classes)
    aspect_attr = f' data-aspect="{aspect_ratio:.3f}"' if aspect_ratio is not None else ""
    img_class_attr = f' class="{" ".join(img_classes)}"' if img_classes else ""

    return (
        f'<div class="{class_attr}"{aspect_attr}>\n'
        f'  <img src="{b64}" alt="{caption}"{img_class_attr}>\n'
        f'  <div class="caption">{caption}</div>\n'
        f'</div>\n'
    )


# Acronyms / abbreviations that should be all-uppercase in captions.
_CAPTION_ACRONYMS = {
    "Ndvi": "NDVI", "Gndvi": "GNDVI", "Ndre": "NDRE",
    "Dls": "DLS", "Qc": "QC", "Nmi": "NMI",
    "Gsd": "GSD", "Vza": "VZA", "Evi2": "EVI2",
}


def _format_figure_caption(name: str) -> str:
    """Convert figure file stem to a human-readable caption.

    Uses .title() then fixes known acronyms that must be all-uppercase.
    """
    caption = name.replace("_", " ").title()
    # fix small-title acronyms to uppercase
    for wrong, correct in _CAPTION_ACRONYMS.items():
        caption = caption.replace(wrong, correct)

    # If caption contains a known acronym, and it's the first occurrence
    # in this report render, append the full form in parentheses.
    for acr, full in _ACRONYM_FULL.items():
        if acr in caption:
            if acr not in _SEEN_ACRONYMS:
                caption = caption.replace(acr, f"{acr} ({full})")
                _SEEN_ACRONYMS.add(acr)
            # If already seen, ensure acronym remains uppercase
            else:
                caption = caption.replace(acr, acr)

    return caption


def _esc(s: str) -> str:
    """Minimal HTML escaping."""
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
         .replace('"', "&quot;")
    )


# =====================================================================
# Private — PDF export (optional)
# =====================================================================


def _export_pdf(
    html: str,
    output_dir: Path,
    flight_date: str,
) -> Optional[Path]:
    """Export HTML string to PDF via weasyprint.

    Returns None if weasyprint is not installed.
    """
    try:
        from weasyprint import HTML as WeasyprintHTML  # type: ignore[import-untyped]
    except ImportError:
        logger.info(
            "weasyprint not installed — skipping PDF export. "
            "Install with: pip install weasyprint"
        )
        return None

    pdf_path = output_dir / f"quality_report_{flight_date}.pdf"
    try:
        WeasyprintHTML(string=html).write_pdf(str(pdf_path))
        return pdf_path
    except Exception as exc:
        logger.warning("PDF export failed: %s", exc)
        return None
