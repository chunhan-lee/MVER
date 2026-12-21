"""Combine per-date Result B/C/D CSVs into three date-tagged batch CSVs."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["combine_results"]

_LETTERS = ("B", "C", "D")


def combine_results(date_dirs: dict[str, Path], out_root: Path) -> list[Path]:
    """Stack each date's Result B/C/D rows with a leading `date` column.

    Args:
        date_dirs: canonical date (YYYY-MM-DD) -> that date's output folder.
        out_root: where the 3 combined CSVs are written.

    Returns:
        Paths of the combined CSVs actually written (a letter with no readable
        per-date CSV is skipped, not written).

    ponytail: pandas concat is the whole job; no schema model for a 3-file merge.
    """
    out_root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for letter in _LETTERS:
        frames: list[pd.DataFrame] = []
        for date, out_dir in sorted(date_dirs.items()):
            csv = out_dir / f"results_{letter}_{date}.csv"
            if not csv.exists():
                logger.warning("combine_results: missing %s", csv)
                continue
            df = pd.read_csv(csv)
            df.insert(0, "date", date)  # prepend, per contract
            frames.append(df)
        if not frames:
            continue
        out_path = out_root / f"combined_results_{letter}.csv"
        pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)
        written.append(out_path)
        logger.info("Combined Result %s -> %s (%d dates)", letter, out_path, len(frames))
    return written
