"""DLS irradiance chart for the review page.

Same shape as the report's `dls_irradiance.png`: the flight's four traces
across captures, with the selected panel capture's reading drawn as a dashed
horizontal line per band. Two things are readable at a glance — how steady
the light was during the flight, and how far the chosen panel sits from it.

Candidate switching is a row of buttons, not clicks on the chart: eight
candidates taken seconds apart overlap into an unclickable blob, and a
labelled button says which capture it is without hovering.
"""
from __future__ import annotations

import logging
from typing import Any

from nicegui import ui

logger = logging.getLogger(__name__)

_BAND_COLORS = {"Green": "#27ae60", "Red": "#c0392b",
                "RedEdge": "#e67e22", "NIR": "#34495e"}
_BAND_COL = {"Green": "green", "Red": "red", "RedEdge": "re", "NIR": "nir"}


def render_dls_chart(
    metadata_df,
    panel_info: Any,
    height: str = "h-[360px]",
) -> ui.echart | None:
    """Flight DLS traces with the selected panel capture's reading dashed on top.

    Args:
        metadata_df: Step 1 metadata (per-band ``*_Irradiance`` columns).
        panel_info: PanelInfo — its ``selected`` capture supplies the dashed lines.
        height: Tailwind height class, matched to the map beside it.

    Returns:
        The chart, or None when there is no irradiance to plot.
    """
    cols = {b: f"{c}_Irradiance" for b, c in _BAND_COL.items()
            if f"{c}_Irradiance" in getattr(metadata_df, "columns", [])}
    if not cols or metadata_df is None or len(metadata_df) == 0:
        ui.label("No DLS irradiance in this date's metadata.") \
            .classes("text-sm text-muted")
        return None

    n = len(metadata_df)
    x = list(range(n))
    sel = panel_info.selected if panel_info is not None else None

    series: list[dict] = []
    for band, col in cols.items():
        series.append({
            "name": band, "type": "line", "showSymbol": False,
            "lineStyle": {"width": 1.6}, "color": _BAND_COLORS[band],
            "data": [float(v) for v in metadata_df[col].to_numpy()],
        })
    for band in cols:
        irr = (sel.irradiance.get(band) if sel and sel.irradiance else None)
        if not irr:
            continue
        series.append({
            "name": f"{band} panel", "type": "line", "showSymbol": False,
            "color": _BAND_COLORS[band],
            "lineStyle": {"width": 1.2, "type": "dashed"},
            "data": [[i, float(irr)] for i in (0, n - 1)],
        })

    return ui.echart({
        "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "top": 0, "textStyle": {"fontSize": 10}},
        "grid": {"left": 64, "right": 16, "top": 52, "bottom": 40},
        "xAxis": {"type": "category", "data": x, "name": "Capture",
                  "nameLocation": "middle", "nameGap": 24,
                  "nameTextStyle": {"fontSize": 10}},
        # Linear, like the report figure: a panel reading far below the flight
        # (2026-05-26 sits 60x down) should *look* far below, not be flattened
        # into the same decade by a log axis.
        "yAxis": {"type": "value", "name": "DLS irradiance", "scale": True,
                  "nameTextStyle": {"fontSize": 10}},
        "series": series,
    }).classes(f"w-full {height}")


def candidate_caption(panel_info: Any) -> str:
    """One line under the chart naming the selection."""
    if panel_info is None or not panel_info.has_panel or panel_info.selected is None:
        return ("No calibration panel for this date — output will be "
                "DLS-normalised relative reflectance, not reflectance.")
    sel = panel_info.selected
    warn = "" if sel.usable else "   ⚠ DLS disagrees with the flight"
    return f"Panel capture: {sel.describe()}{warn}"
