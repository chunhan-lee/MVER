"""T023 [US2] — combined Result B/C/D assembly across dates."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ui.services.combined_output import combine_results


def _write_date(out_dir: Path, date: str, val: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for letter in ("B", "C", "D"):
        pd.DataFrame({"plot_id": [1, 2], "NDVI": [val, val + 1]}).to_csv(
            out_dir / f"results_{letter}_{date}.csv", index=False)


def test_combine_results_stacks_with_date_column(tmp_path: Path) -> None:
    d1, d2 = tmp_path / "2025-06-18", tmp_path / "2025-07-01"
    _write_date(d1, "2025-06-18", 10)
    _write_date(d2, "2025-07-01", 20)
    out_root = tmp_path / "combined"

    paths = combine_results({"2025-06-18": d1, "2025-07-01": d2}, out_root)

    assert {p.name for p in paths} == {
        "combined_results_B.csv", "combined_results_C.csv", "combined_results_D.csv"}
    df = pd.read_csv(out_root / "combined_results_B.csv")
    assert list(df.columns)[0] == "date"                 # date prepended
    assert set(df["date"]) == {"2025-06-18", "2025-07-01"}
    assert list(df.columns)[1:] == ["plot_id", "NDVI"]   # original columns preserved
    assert len(df) == 4                                  # 2 dates × 2 rows, stacked


def test_combine_results_only_provided_dates(tmp_path: Path) -> None:
    # A failed date isn't in date_dirs → excluded; a missing CSV is skipped.
    d1 = tmp_path / "2025-06-18"
    _write_date(d1, "2025-06-18", 10)
    paths = combine_results({"2025-06-18": d1}, tmp_path / "combined")
    df = pd.read_csv(paths[0])
    assert set(df["date"]) == {"2025-06-18"}
