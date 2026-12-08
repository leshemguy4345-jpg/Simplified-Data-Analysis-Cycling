from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def range_mask(x_values: pd.Series, x_range: Sequence[float]) -> pd.Series:
    """Inclusive mask for a two-value horizontal selection range."""
    if len(x_range) != 2:
        raise ValueError("x_range must contain exactly two values.")
    lo, hi = sorted((float(x_range[0]), float(x_range[1])))
    x = pd.to_numeric(x_values, errors="coerce")
    return x.ge(lo) & x.le(hi)


def selected_section(
    df: pd.DataFrame,
    x_values: pd.Series,
    x_range: Sequence[float],
) -> pd.DataFrame:
    """Return rows whose plotting x coordinate falls inside the selected range."""
    mask = range_mask(x_values, x_range)
    return df.loc[mask].copy()


def section_summary(
    df: pd.DataFrame,
    variables: Mapping[str, tuple[str, str]],
) -> pd.DataFrame:
    """Mean, SD, min, max and valid sample count for each selected variable."""
    rows: list[dict[str, object]] = []
    for label, (column, units) in variables.items():
        vals = _numeric(df, column).dropna()
        rows.append(
            {
                "Variable": label,
                "Units": units,
                "Mean": float(vals.mean()) if len(vals) else np.nan,
                "SD": float(vals.std(ddof=1)) if len(vals) >= 2 else np.nan,
                "Min": float(vals.min()) if len(vals) else np.nan,
                "Max": float(vals.max()) if len(vals) else np.nan,
                "Valid samples": int(len(vals)),
            }
        )
    return pd.DataFrame(rows)


def section_metadata(df: pd.DataFrame) -> dict[str, object]:
    """Compact metadata for a selected graph section."""
    t = _numeric(df, "elapsed_time_s").dropna()
    grades = _numeric(df, "stage_grade_percent").dropna()

    grade_path: list[float] = []
    for value in grades.tolist():
        value = float(value)
        if not grade_path or not np.isclose(value, grade_path[-1], equal_nan=False):
            grade_path.append(value)

    start = float(t.min()) if len(t) else np.nan
    end = float(t.max()) if len(t) else np.nan
    duration = end - start if np.isfinite(start) and np.isfinite(end) else np.nan
    grade_label = " -> ".join(f"{g:g}%" for g in grade_path) if grade_path else "n/a"

    return {
        "samples": int(len(df)),
        "start_time_s": start,
        "end_time_s": end,
        "duration_s": duration,
        "grade_path": grade_label,
    }
