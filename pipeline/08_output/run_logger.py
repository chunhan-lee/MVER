"""
08_output/run_logger.py
========================
Step 8.2: Pipeline execution logger.

Records runtime parameters, step completion status, warnings, and
execution timing into a structured text log file for reproducibility.

Typical usage
-------------
    from pipeline.output.run_logger import PipelineRunLog

    run_log = PipelineRunLog(config_path="config.yaml", flight_date="2025-05-06")
    run_log.log_step("01_metadata", n_captures=89, duration_s=1.2)
    run_log.log_step("02_calibration", n_captures=89, duration_s=45.3)
    run_log.add_warning("3 captures excluded by VZA filter")
    run_log.save("results/pipeline_log_20250506_143000.txt")
"""

from __future__ import annotations

import logging
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

__all__ = [
    "PipelineRunLog",
    "StepRecord",
]


# ---------------------------------------------------------------------------
# Step record
# ---------------------------------------------------------------------------


@dataclass
class StepRecord:
    """Record for a single pipeline step execution.

    Attributes
    ----------
    step_name : str
        Step identifier (e.g. '01_metadata').
    status : str
        'completed', 'skipped', or 'failed'.
    duration_s : float
        Execution time in seconds.
    details : dict[str, Any]
        Arbitrary key-value details (e.g. n_captures, n_plots).
    """

    step_name: str
    status: str = "completed"
    duration_s: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pipeline run log
# ---------------------------------------------------------------------------


@dataclass
class PipelineRunLog:
    """Structured log for a full pipeline run.

    Attributes
    ----------
    config_path : str
        Path to the config file used.
    flight_date : str
        Flight date string (e.g. '2025-05-06').
    start_time : datetime
        Pipeline start time.
    end_time : datetime or None
        Pipeline end time (set on ``finalise``).
    steps : list[StepRecord]
        Ordered step execution records.
    warnings : list[str]
        Collected warning messages.
    errors : list[str]
        Collected error messages.
    environment : dict[str, str]
        System environment info.
    config_snapshot : dict[str, Any]
        Snapshot of key config parameters.
    """

    config_path: str = ""
    flight_date: str = ""
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    steps: list[StepRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=dict)
    config_snapshot: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Populate environment info on creation."""
        if not self.environment:
            self.environment = _collect_environment()

    # ----- Step logging -----

    def log_step(
        self,
        step_name: str,
        status: str = "completed",
        duration_s: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Record a pipeline step completion.

        Parameters
        ----------
        step_name : str
            Step identifier.
        status : str
            'completed', 'skipped', or 'failed'.
        duration_s : float
            Execution time in seconds.
        **kwargs
            Additional details (e.g. n_captures=89, n_plots=80).
        """
        record = StepRecord(
            step_name=step_name,
            status=status,
            duration_s=duration_s,
            details=dict(kwargs),
        )
        self.steps.append(record)
        logger.info(
            "Step '%s' %s (%.1fs).", step_name, status, duration_s,
        )

    # ----- Warnings / errors -----

    def add_warning(self, message: str) -> None:
        """Add a warning message to the log."""
        self.warnings.append(message)
        logger.warning("Pipeline warning: %s", message)

    def add_error(self, message: str) -> None:
        """Add an error message to the log."""
        self.errors.append(message)
        logger.error("Pipeline error: %s", message)

    # ----- Config snapshot -----

    def snapshot_config(self, cfg: dict[str, Any]) -> None:
        """Store a snapshot of the pipeline configuration.

        Parameters
        ----------
        cfg : dict
            Configuration dictionary (or OmegaConf-resolved dict).
        """
        self.config_snapshot = _flatten_dict(cfg, max_depth=3)

    # ----- Finalise -----

    def finalise(self) -> None:
        """Mark the run as complete and record end time."""
        self.end_time = datetime.now()
        logger.info(
            "Pipeline finalised. Total time: %.1fs.",
            self.total_duration_s,
        )

    @property
    def total_duration_s(self) -> float:
        """Total wall-clock duration in seconds."""
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    # ----- Save -----

    def save(
        self,
        output_path: Path | str | None = None,
        output_dir: Path | str = "results",
    ) -> Path:
        """Save the run log to a text file.

        Parameters
        ----------
        output_path : Path or str or None
            Explicit output file path. If ``None``, auto-generates
            ``pipeline_log_YYYYMMDD_HHMMSS.txt`` in *output_dir*.
        output_dir : Path or str
            Directory for auto-generated filename.

        Returns
        -------
        Path
            Absolute path of the saved log file.
        """
        if output_path is None:
            ts = self.start_time.strftime("%Y%m%d_%H%M%S")
            output_path = Path(output_dir) / f"pipeline_log_{ts}.txt"

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        text = self.format_text()
        out.write_text(text, encoding="utf-8")
        logger.info("Run log saved: %s", out)
        return out.resolve()

    # ----- Formatting -----

    def format_text(self) -> str:
        """Format the run log as human-readable text.

        Returns
        -------
        str
            Formatted log text.
        """
        lines: list[str] = []
        sep = "=" * 70

        lines.append(sep)
        lines.append("MVER PIPELINE — RUN LOG")
        lines.append(sep)
        lines.append("")

        # Header
        lines.append(f"Flight date     : {self.flight_date}")
        lines.append(f"Config file     : {self.config_path}")
        lines.append(f"Start time      : {self.start_time:%Y-%m-%d %H:%M:%S}")
        end_str = (
            f"{self.end_time:%Y-%m-%d %H:%M:%S}"
            if self.end_time else "(running)"
        )
        lines.append(f"End time        : {end_str}")
        lines.append(f"Total duration  : {self.total_duration_s:.1f}s")
        lines.append("")

        # Environment
        lines.append("-" * 70)
        lines.append("ENVIRONMENT")
        lines.append("-" * 70)
        for key, val in sorted(self.environment.items()):
            lines.append(f"  {key:<20s}: {val}")
        lines.append("")

        # Config snapshot
        if self.config_snapshot:
            lines.append("-" * 70)
            lines.append("CONFIGURATION SNAPSHOT")
            lines.append("-" * 70)
            for key, val in sorted(self.config_snapshot.items()):
                lines.append(f"  {key:<40s}: {val}")
            lines.append("")

        # Steps
        lines.append("-" * 70)
        lines.append("PIPELINE STEPS")
        lines.append("-" * 70)
        for i, step in enumerate(self.steps, 1):
            status_icon = (
                "✓" if step.status == "completed"
                else "✗" if step.status == "failed"
                else "⊘"
            )
            lines.append(
                f"  {i:2d}. [{status_icon}] {step.step_name:<25s} "
                f"{step.duration_s:8.1f}s  ({step.status})"
            )
            for dk, dv in step.details.items():
                lines.append(f"        {dk}: {dv}")
        lines.append("")

        # Warnings
        if self.warnings:
            lines.append("-" * 70)
            lines.append(f"WARNINGS ({len(self.warnings)})")
            lines.append("-" * 70)
            for w in self.warnings:
                lines.append(f"  ⚠ {w}")
            lines.append("")

        # Errors
        if self.errors:
            lines.append("-" * 70)
            lines.append(f"ERRORS ({len(self.errors)})")
            lines.append("-" * 70)
            for e in self.errors:
                lines.append(f"  ✗ {e}")
            lines.append("")

        lines.append(sep)
        lines.append("END OF LOG")
        lines.append(sep)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _os_name() -> str:
    """Human OS name. Windows 11 keeps internal version 10.0.*, so
    platform.platform() reports it as 'Windows-10'; disambiguate by build."""
    if sys.platform == "win32":
        try:
            build = sys.getwindowsversion().build
            return f"{'Windows 11' if build >= 22000 else 'Windows 10'} (build {build})"
        except Exception:
            pass
    return platform.platform()


def _cpu_name() -> str:
    """Real CPU model. platform.machine() returns the ISA ('AMD64' == x86-64,
    not the vendor); read the friendly name from the registry on Windows."""
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _collect_environment() -> dict[str, str]:
    """Collect system environment information.

    Returns
    -------
    dict[str, str]
        Key environment facts.
    """
    env: dict[str, str] = {
        "python_version": platform.python_version(),
        "os": _os_name(),      # platform.platform() mislabels Windows 11 as "Windows-10"
        "cpu": _cpu_name(),    # platform.machine() is the ISA ("AMD64"), not the vendor
        "arch": platform.machine(),
    }

    try:
        import numpy as np
        env["numpy_version"] = np.__version__
    except ImportError:
        pass

    try:
        import pandas as pd
        env["pandas_version"] = pd.__version__
    except ImportError:
        pass

    try:
        import cv2
        env["opencv_version"] = cv2.__version__
    except ImportError:
        pass

    try:
        import geopandas as gpd
        env["geopandas_version"] = gpd.__version__
    except ImportError:
        pass

    try:
        import torch
        env["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            env["cuda_version"] = str(torch.version.cuda)
            env["gpu_model"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return env


def _flatten_dict(
    d: dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
    max_depth: int = 3,
    _depth: int = 0,
) -> dict[str, Any]:
    """Flatten a nested dict into dot-separated keys.

    Parameters
    ----------
    d : dict
        Nested dictionary.
    parent_key : str
        Prefix for keys.
    sep : str
        Separator between parent and child keys.
    max_depth : int
        Maximum nesting depth to flatten.

    Returns
    -------
    dict[str, Any]
        Flattened dictionary.
    """
    items: dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict) and _depth < max_depth:
            items.update(
                _flatten_dict(v, new_key, sep, max_depth, _depth + 1),
            )
        else:
            items[new_key] = v
    return items
