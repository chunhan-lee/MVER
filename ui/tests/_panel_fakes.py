"""Minimal stand-ins for PanelCapture/PanelInfo, so the UI tests don't need TIFs."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class FakeCapture:
    key: str
    label: str = "after_1"
    timestamp: datetime = datetime(2026, 6, 8, 12, 0, 0)
    band_paths: dict = field(default_factory=dict)
    irradiance: dict = field(default_factory=dict)
    ratio: dict = field(default_factory=dict)
    score: float = 0.1

    @property
    def scored(self) -> bool:
        return True

    @property
    def usable(self) -> bool:
        return True

    def describe(self) -> str:
        return f"{self.key} ({self.label})"


@dataclass(frozen=True)
class FakePanelInfo:
    candidates: tuple = ()
    selected: FakeCapture | None = None
    albedo_csv: Path = Path("albedo.csv")
    has_panel: bool = True
    rejected: tuple = ()

    @property
    def summary(self) -> str:
        return self.selected.describe() if self.selected else "No panel images"


def panel_info(*keys: str) -> FakePanelInfo:
    caps = tuple(FakeCapture(k, label=f"after_{i + 1}") for i, k in enumerate(keys))
    return FakePanelInfo(candidates=caps, selected=caps[0] if caps else None,
                         has_panel=bool(caps))
