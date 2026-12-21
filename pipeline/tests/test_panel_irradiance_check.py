"""Panel-vs-flight DLS irradiance comparison (BBG 2026-05-26 failure).

The panel capture that day read 317 W/m2/nm in Green against a flight median
of 19297, which silently scaled every Green reflectance down ~61x.
"""
import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "_run_pipeline", Path(__file__).resolve().parents[2] / "run_pipeline.py"
)
rp = importlib.util.module_from_spec(_spec)
sys.modules["_run_pipeline"] = rp  # dataclass decorator needs the module registered
_spec.loader.exec_module(rp)

class _Cap:
    """Stand-in for a scored PanelCapture."""

    def __init__(self, ratio):
        self.key = "DJI_20260526113620_0005"
        self.irradiance = {"Green": 19250.0 / ratio}
        self.ratio = {"Green": ratio}


class _Panel:
    def __init__(self, ratio=1.0, scored=True):
        self.selected = _Cap(ratio) if scored else None
        self.candidates = (self.selected,) if scored else ()


def _report(caplog, ratio=1.0, scored=True):
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        out = rp._panel_irradiance_report(_Panel(ratio, scored))
    return out, caplog.text


def test_flags_shadowed_dls(caplog):
    """BBG 2026-05-26: the panel read 317 against a flight median of 19250."""
    report, log = _report(caplog, ratio=19250.0 / 317.3)
    assert "DLS irradiance mismatch" in log
    assert report["Green"]["suspect"] == 1.0
    assert report["Green"]["panel"] == pytest.approx(317.3, rel=1e-6)
    assert report["Green"]["capture_key"] == "DJI_20260526113620_0005"


def test_silent_when_consistent(caplog):
    report, log = _report(caplog, ratio=1.13)
    assert log == ""
    assert report["Green"]["suspect"] == 0.0


def test_nothing_selected_reports_nothing(caplog):
    report, log = _report(caplog, scored=False)
    assert report == {} and log == ""


def test_warning_file_records_the_substitution(tmp_path):
    report = {
        "Green": {"panel": 317.3, "flight_median": 19297.2, "ratio": 60.8,
                  "timing": "after", "suspect": 1.0},
    }
    out = rp._write_dls_override_warning(tmp_path, "20260526", report)
    text = out.read_text(encoding="utf-8")
    assert out.name == "DLS_OVERRIDE_WARNING.txt"
    assert "20260526" in text and "317.3" in text and "19297.2" in text


def test_dls_figure_draws_panel_line_and_warning(tmp_path):
    from pipeline.visualization import _plot_dls_irradiance
    meta = pd.DataFrame({"green_Irradiance": [19000.0, 19500.0, 19250.0]})
    report = {"Green": {"panel": 317.3, "flight_median": 19250.0, "ratio": 60.7,
                        "suspect": 1.0, "capture_key": "DJI_X_0005",
                        "n_candidates": 5.0}}
    path = _plot_dls_irradiance(meta, tmp_path, report)
    assert path is not None and path.exists()
    # and it still works with no comparison available
    assert _plot_dls_irradiance(meta, tmp_path, None) is not None
