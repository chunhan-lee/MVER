"""Pipeline runner contracts between reviewed sources and the worker process."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ui.services import pipeline_runner
from ui.state import DateReviewItem, RunConfiguration


def test_run_date_forwards_discovered_raw_directory(
    monkeypatch, minimal_cfg: dict[str, Any], tmp_path: Path,
) -> None:
    """A compact on-disk date folder must not be rebuilt from its canonical tag."""
    raw_dir = tmp_path / "20250618"
    output_dir = tmp_path / "output"
    item = DateReviewItem("2025-06-18", raw_dir, output_dir=output_dir)
    run_config = RunConfiguration(
        raw_source=raw_dir,
        source_mode="single",
        shapefile=tmp_path / "plots.shp",
    )
    captured: dict[str, Any] = {}

    def fake_run_isolated(
        cfg: dict[str, Any], date: str, kwargs: dict[str, Any], progress,
    ) -> dict[str, Any]:
        captured.update(date=date, kwargs=kwargs)
        return {}

    monkeypatch.setattr(pipeline_runner, "_run_isolated", fake_run_isolated)

    pipeline_runner.run_date(minimal_cfg, item, run_config, lambda _: None)

    assert captured["date"] == "2025-06-18"
    assert captured["kwargs"]["raw_dir_override"] == raw_dir
    assert captured["kwargs"]["date_output_dir"] == output_dir
    assert item.status == "succeeded"