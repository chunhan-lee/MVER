"""VI catalog: read/write indice_list.csv; validate + register custom VIs."""
from __future__ import annotations

import csv
import logging
from pathlib import Path

from pipeline.vi_calculation.indices import BUILTIN_VI_NAMES, VI_REGISTRY, register_vi

from ui.services.formula_eval import FormulaError, compile_formula, validate_formula
from ui.state.models import VICatalogEntry

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = ROOT / "pipeline" / "06_vi_calculation" / "indice_list.csv"

_FIELDNAMES = ["Index", "Description", "Formula", "Reference"]
_BANDS = ("Green", "Red", "RedEdge", "NIR")


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def load_catalog(csv_path: Path = DEFAULT_CSV_PATH) -> list[VICatalogEntry]:
    """Read indice_list.csv; mark builtin vs custom; validate custom formulas."""
    entries = []
    for row in _read_rows(csv_path):
        name = row.get("Index", "")
        formula = row.get("Formula", "")
        is_builtin = name.upper() in BUILTIN_VI_NAMES
        valid = True
        if not is_builtin:
            try:
                validate_formula(formula, _BANDS)
            except FormulaError:
                valid = False
        entries.append(
            VICatalogEntry(
                name=name,
                description=row.get("Description", ""),
                formula=formula,
                reference=row.get("Reference", ""),
                source="builtin" if is_builtin else "custom",
                valid=valid,
            )
        )
    return entries


def add_custom_vi(entry: VICatalogEntry, csv_path: Path = DEFAULT_CSV_PATH) -> None:
    """Validate + name-collision check + append to CSV + register in VI_REGISTRY."""
    existing = {n.upper() for n in BUILTIN_VI_NAMES} | {
        e.name.upper() for e in load_catalog(csv_path)
    }
    if entry.name.upper() in existing:
        raise FormulaError(f"VI name already exists: '{entry.name}'")
    validate_formula(entry.formula, _BANDS)  # raises FormulaError if invalid

    rows = _read_rows(csv_path)
    rows.append(
        {
            "Index": entry.name,
            "Description": entry.description,
            "Formula": entry.formula,
            "Reference": entry.reference,
        }
    )
    _write_rows(csv_path, rows)
    register_vi(entry.name)(compile_formula(entry.formula))
    logger.info("Added custom VI '%s' -> %s", entry.name, csv_path)


def update_vi(name: str, entry: VICatalogEntry, csv_path: Path = DEFAULT_CSV_PATH) -> None:
    """Validate + rewrite an existing custom VI's row in place; re-register it.

    Rewrites the row rather than remove-then-add so a failed validation never
    leaves the CSV without the original row. `entry.name` may differ from
    `name` (a rename); collision-checked against every *other* row.
    """
    if name.upper() in BUILTIN_VI_NAMES:
        raise FormulaError(f"Cannot edit a built-in VI: '{name}'")
    validate_formula(entry.formula, _BANDS)  # raises FormulaError if invalid
    new_name = entry.name.strip()
    if new_name.upper() != name.upper():
        others = {e.name.upper() for e in load_catalog(csv_path) if e.name.upper() != name.upper()}
        if new_name.upper() in others | {n.upper() for n in BUILTIN_VI_NAMES}:
            raise FormulaError(f"VI name already exists: '{new_name}'")

    rows = _read_rows(csv_path)
    for row in rows:
        if row.get("Index", "").upper() == name.upper():
            row["Index"] = new_name
            row["Description"] = entry.description
            row["Formula"] = entry.formula
            row["Reference"] = entry.reference
            break
    else:
        raise FormulaError(f"VI not found: '{name}'")
    _write_rows(csv_path, rows)

    VI_REGISTRY.pop(name.upper(), None)
    register_vi(new_name)(compile_formula(entry.formula))
    logger.info("Updated custom VI '%s' -> '%s' (%s)", name, new_name, csv_path)


def remove_vi(name: str, csv_path: Path = DEFAULT_CSV_PATH) -> None:
    """Remove from CSV (and offer-list); no restart needed."""
    rows = [r for r in _read_rows(csv_path) if r.get("Index", "").upper() != name.upper()]
    _write_rows(csv_path, rows)
    if name.upper() not in BUILTIN_VI_NAMES:
        VI_REGISTRY.pop(name.upper(), None)
    logger.info("Removed VI '%s' from %s", name, csv_path)


def register_custom_vis(csv_path: Path = DEFAULT_CSV_PATH) -> None:
    """At startup: register every custom (non-builtin) CSV formula into VI_REGISTRY."""
    from pipeline.vi_calculation.indices import load_custom_vis_from_csv

    load_custom_vis_from_csv(csv_path)
