from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OutlierFilterResult:
    filtered_df: pd.DataFrame
    summary_df: pd.DataFrame


def _iqr_bounds(values: np.ndarray, multiplier: float) -> tuple[float, float] | None:
    if values.size < 4:
        return None
    q1 = float(np.nanpercentile(values, 25))
    q3 = float(np.nanpercentile(values, 75))
    iqr = q3 - q1
    if not np.isfinite(iqr) or np.isclose(iqr, 0.0):
        return None
    return q1 - multiplier * iqr, q3 + multiplier * iqr


def replace_outliers_with_nan(
    df: pd.DataFrame,
    columns: Sequence[str],
    *,
    id_col: str = "plot_id",
    iqr_multiplier: float = 3.0,
    min_samples: int = 8,
) -> OutlierFilterResult:
    """Replace robust IQR outliers with NaN and record a summary.

    The filter is intentionally conservative: it only applies to columns with
    enough finite samples and non-zero IQR, then replaces flagged outliers with
    NaN instead of dropping rows.
    """
    filtered = df.copy()
    rows: list[dict[str, object]] = []

    for col in columns:
        if col not in filtered.columns:
            continue

        numeric = pd.to_numeric(filtered[col], errors="coerce")
        finite = numeric[np.isfinite(numeric)]
        if len(finite) < min_samples:
            continue

        bounds = _iqr_bounds(finite.to_numpy(dtype=float), iqr_multiplier)
        if bounds is None:
            continue
        lower, upper = bounds

        mask = numeric.notna() & ((numeric < lower) | (numeric > upper))
        n_outliers = int(mask.sum())
        if n_outliers == 0:
            continue

        filtered.loc[mask, col] = np.nan
        plot_ids = ""
        if id_col in filtered.columns:
            plot_ids = ";".join(filtered.loc[mask, id_col].astype(str).tolist())

        rows.append(
            {
                "column": col,
                "method": "iqr",
                "iqr_multiplier": float(iqr_multiplier),
                "lower_bound": lower,
                "upper_bound": upper,
                "n_outliers": n_outliers,
                "plot_ids": plot_ids,
            }
        )

    return OutlierFilterResult(
        filtered_df=filtered,
        summary_df=pd.DataFrame(rows),
    )