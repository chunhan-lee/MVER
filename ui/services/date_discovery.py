"""Recognize date folders and build DateReviewItems from a raw-image source."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from ui.state import DateReviewItem

logger = logging.getLogger(__name__)

# Ordered: canonical, compact CLI form. strptime is lenient on zero-padding,
# so "2025-6-8" also matches the first pattern.
_DATE_FORMATS = ("%Y-%m-%d", "%Y%m%d")


def normalize_date(folder_name: str) -> str | None:
    """Canonical 'YYYY-MM-DD' for a recognized name, else None."""
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(folder_name, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def is_single_date_folder(path: Path) -> bool:
    """True if the folder's own name is a recognized date."""
    return normalize_date(path.name) is not None


def _make_item(raw_dir: Path) -> DateReviewItem:
    return DateReviewItem(
        date=normalize_date(raw_dir.name),  # caller guarantees recognized
        raw_dir=raw_dir,
        # ponytail: cheap refl_panel presence check; load_preview refines via
        # _resolve_panel_for_date (the authoritative panel resolver).
        panel_available=(raw_dir / "refl_panel").is_dir(),
    )


def discover_dates(raw_source: Path) -> list[DateReviewItem]:
    """One item for a single date folder, else every recognized subfolder (batch)."""
    if is_single_date_folder(raw_source):
        return [_make_item(raw_source)]
    items = [
        _make_item(child)
        for child in raw_source.iterdir()
        if child.is_dir() and normalize_date(child.name) is not None
    ]
    return sorted(items, key=lambda it: it.date)
