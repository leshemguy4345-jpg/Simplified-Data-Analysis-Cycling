from __future__ import annotations

import numpy as np
import pandas as pd

from src.stages import STAGE_DURATION_S, STAGE_GRADES_PERCENT


def protocol_stage_intervals(max_elapsed: float, stage_duration_s: float = STAGE_DURATION_S) -> pd.DataFrame:
    """Return the exact fixed-protocol intervals (default 13 x 60 s)."""
    if pd.isna(max_elapsed) or float(max_elapsed) < 0:
        return pd.DataFrame()

    rows: list[dict[str, float | int | str]] = []
    max_elapsed = float(max_elapsed)
    for idx, grade in enumerate(STAGE_GRADES_PERCENT, start=1):
        start_s = (idx - 1) * stage_duration_s
        if start_s > max_elapsed:
            break
        end_s = min(idx * stage_duration_s, max_elapsed)
        rows.append(
            {
                "stage": idx,
                "grade": float(grade),
                "stage_label": f"{idx} / {float(grade):.1f}%",
                "start_s": float(start_s),
                "end_s": float(end_s),
                "mid_s": float((start_s + end_s) / 2.0),
            }
        )
    return pd.DataFrame(rows)


def stage_intervals_from_data(df: pd.DataFrame) -> pd.DataFrame:
    """Build stage intervals from the stage assignments already in the analysis data."""
    required = {"elapsed_time_s", "stage_number", "stage_grade_percent"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    work = df[list(required)].copy()
    work["elapsed_time_s"] = pd.to_numeric(work["elapsed_time_s"], errors="coerce")
    work["stage_number"] = pd.to_numeric(work["stage_number"], errors="coerce")
    work["stage_grade_percent"] = pd.to_numeric(work["stage_grade_percent"], errors="coerce")
    work = work.dropna().sort_values("elapsed_time_s")
    if work.empty:
        return pd.DataFrame()

    rows = []
    grouped = work.groupby("stage_number", sort=True)
    stages = sorted(int(s) for s in grouped.groups.keys())
    for i, stage in enumerate(stages):
        g = grouped.get_group(stage)
        start_s = float(g["elapsed_time_s"].min())
        if i + 1 < len(stages):
            next_group = grouped.get_group(stages[i + 1])
            end_s = float(next_group["elapsed_time_s"].min())
        else:
            end_s = float(g["elapsed_time_s"].max())
            if len(g) >= 2:
                diffs = g["elapsed_time_s"].diff().dropna()
                if not diffs.empty:
                    end_s += float(diffs.median())
        grade = float(g["stage_grade_percent"].iloc[0])
        rows.append(
            {
                "stage": stage,
                "grade": grade,
                "stage_label": f"{stage} / {grade:.1f}%",
                "start_s": start_s,
                "end_s": end_s,
                "mid_s": (start_s + end_s) / 2.0,
            }
        )
    return pd.DataFrame(rows)


def visible_stage_intervals(stage_df: pd.DataFrame, start_s: float, end_s: float) -> pd.DataFrame:
    """Clip protocol intervals to the currently visible x-axis window."""
    if stage_df.empty:
        return stage_df.copy()
    visible = stage_df.loc[(stage_df["end_s"] >= start_s) & (stage_df["start_s"] <= end_s)].copy()
    if visible.empty:
        return visible
    visible["visible_start_s"] = visible["start_s"].clip(lower=start_s, upper=end_s)
    visible["visible_end_s"] = visible["end_s"].clip(lower=start_s, upper=end_s)
    visible["visible_mid_s"] = (visible["visible_start_s"] + visible["visible_end_s"]) / 2.0
    return visible


def sanitize_zoom_window(
    times: pd.Series | np.ndarray | list[float],
    requested: tuple[float, float] | None,
    min_width_s: float = 2.0,
) -> tuple[float, float] | None:
    """Clamp a requested zoom window and ensure it contains plottable samples."""
    if requested is None:
        return None

    numeric = pd.to_numeric(pd.Series(times), errors="coerce").dropna().sort_values().to_numpy(dtype=float)
    if numeric.size == 0:
        return None

    full_start = float(numeric[0])
    full_end = float(numeric[-1])
    if full_end <= full_start:
        return (full_start, full_end)

    start_s, end_s = map(float, requested)
    if end_s < start_s:
        start_s, end_s = end_s, start_s
    start_s = max(full_start, start_s)
    end_s = min(full_end, end_s)

    if end_s <= start_s:
        center = min(max((start_s + end_s) / 2.0, full_start), full_end)
        half = max(float(min_width_s) / 2.0, 0.5)
        start_s = max(full_start, center - half)
        end_s = min(full_end, center + half)

    if end_s - start_s < min_width_s:
        center = (start_s + end_s) / 2.0
        half = float(min_width_s) / 2.0
        start_s = max(full_start, center - half)
        end_s = min(full_end, center + half)
        if end_s - start_s < min_width_s:
            if start_s <= full_start:
                end_s = min(full_end, full_start + min_width_s)
            elif end_s >= full_end:
                start_s = max(full_start, full_end - min_width_s)

    inside = numeric[(numeric >= start_s) & (numeric <= end_s)]
    if inside.size >= 2:
        return (float(start_s), float(end_s))

    center = (start_s + end_s) / 2.0
    pos = int(np.searchsorted(numeric, center, side="left"))
    left_idx = max(0, min(numeric.size - 1, pos - 1))
    right_idx = max(0, min(numeric.size - 1, pos))
    if left_idx == right_idx:
        if right_idx < numeric.size - 1:
            right_idx += 1
        elif left_idx > 0:
            left_idx -= 1

    sample_start = float(numeric[left_idx])
    sample_end = float(numeric[right_idx])
    if sample_end <= sample_start:
        return (full_start, full_end)

    pad = max(0.25, min_width_s * 0.1)
    return (max(full_start, sample_start - pad), min(full_end, sample_end + pad))


def padded_axis_domain(
    values: pd.Series | np.ndarray | list[float],
    padding_fraction: float = 0.12,
) -> tuple[float, float] | None:
    """Return a non-zero-based y-axis domain padded around the visible data."""
    numeric = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if numeric.size == 0:
        return None

    low = float(np.min(numeric))
    high = float(np.max(numeric))
    span = high - low

    if span <= 0:
        reference = max(abs(low), 1.0)
        pad = reference * max(float(padding_fraction), 0.05)
    else:
        pad = span * max(float(padding_fraction), 0.0)

    if pad <= 0:
        pad = 1.0

    return (low - pad, high + pad)


def grade_change_markers(df: pd.DataFrame, *, x_mode: str = "protocol") -> pd.DataFrame:
    """Return one row per actual/refined grade transition in processed data.

    ``x_mode='protocol'`` places transitions at normalized stage boundaries
    (1, 2, ...). ``x_mode='elapsed'`` places them at their actual elapsed
    times. The boundary time comes from the first sample assigned to the new
    stage, so refined hand-entered grade changes are reflected when enabled.
    """
    required = {"elapsed_time_s", "stage_number", "stage_grade_percent"}
    if not required.issubset(df.columns):
        return pd.DataFrame(columns=["x", "boundary_time_s", "from_grade", "to_grade", "transition", "time_label"])

    work = df[list(required)].copy()
    for col in required:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna().sort_values("elapsed_time_s")
    if work.empty:
        return pd.DataFrame(columns=["x", "boundary_time_s", "from_grade", "to_grade", "transition", "time_label"])

    stages = (
        work.groupby("stage_number", as_index=False, sort=True)
        .agg(boundary_time_s=("elapsed_time_s", "min"), to_grade=("stage_grade_percent", "first"))
        .sort_values("stage_number")
        .reset_index(drop=True)
    )
    stages["from_grade"] = stages["to_grade"].shift(1)
    stages = stages.iloc[1:].copy()
    if stages.empty:
        return pd.DataFrame(columns=["x", "boundary_time_s", "from_grade", "to_grade", "transition", "time_label"])

    if str(x_mode).lower().startswith("elapsed"):
        stages["x"] = stages["boundary_time_s"]
    else:
        stages["x"] = stages["stage_number"] - 1.0
    stages["transition"] = stages.apply(
        lambda r: f"{float(r['from_grade']):g}% -> {float(r['to_grade']):g}%", axis=1
    )
    stages["time_label"] = stages["boundary_time_s"].map(lambda t: f"{float(t):.1f}s")
    return stages[["x", "boundary_time_s", "from_grade", "to_grade", "transition", "time_label"]].reset_index(drop=True)
