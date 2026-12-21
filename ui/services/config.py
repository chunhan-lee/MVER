"""Config loading + path resolution for the UI (wraps run_pipeline.load_config),
plus the tool-level settings file shared by every settings-page section."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = ROOT / "config.yaml"
UI_SETTINGS_PATH = ROOT / "ui" / ".ui_settings.json"


def read_ui_settings(path: Path | None = None) -> dict[str, Any]:
    """Read the tool-level settings JSON; ``{}`` if absent or unreadable."""
    target = path or UI_SETTINGS_PATH
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def update_ui_settings(values: dict[str, Any], path: Path | None = None) -> Path:
    """Merge ``values`` into the settings JSON so other sections' keys survive."""
    target = path or UI_SETTINGS_PATH
    data = read_ui_settings(target)
    data.update(values)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


def load_cfg(config_path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load config.yaml via the pipeline's own loader."""
    import run_pipeline as base

    return base.load_config(Path(config_path))


def _resolve(root_rel: str) -> Path:
    p = Path(root_rel)
    return p if p.is_absolute() else ROOT / p


def raw_images_root(cfg: dict[str, Any]) -> Path:
    """Absolute path to the raw-images root (parent of dated folders)."""
    return _resolve(cfg["paths"].get("raw_images_dir", "data/raw_images"))


def results_root(cfg: dict[str, Any]) -> Path:
    """Absolute path to the per-date pipeline outputs root."""
    return _resolve(cfg["paths"].get("output_dir", "results/pipeline_runs"))
