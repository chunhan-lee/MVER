"""
Shared helpers for visual verification tests.

These functions are extracted from conftest.py so they can be imported
directly in test functions (conftest.py cannot be imported as a regular module).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent.parent
_DATA_DIR = _ROOT / "data" / "raw_images" / "2025-05-06"


def run_verify_script(
    script_name: str,
    extra_args: list[str] | None = None,
    timeout: int = 300,
) -> None:
    """Run a verification script from the scripts/ directory.

    Parameters
    ----------
    script_name : str
        Script filename, e.g. "verify_vignette.py".
    extra_args : list[str] | None
        Additional CLI arguments to pass to the script.
    timeout : int
        Maximum execution time in seconds.

    Raises
    ------
    AssertionError
        If the script exits with a non-zero return code.
    """
    cmd = [sys.executable, f"scripts/pipeline_verify/{script_name}"]
    if extra_args:
        cmd.extend(extra_args)

    result = subprocess.run(
        cmd, cwd=str(_ROOT), capture_output=True, text=True, timeout=timeout,
    )
    assert result.returncode == 0, (
        f"{script_name} failed (rc={result.returncode}):\n{result.stderr}"
    )


def has_real_data() -> bool:
    """Check if real TIF data is available for integration tests."""
    return _DATA_DIR.exists() and any(_DATA_DIR.glob("DJI_*.TIF"))
