from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .shifts import gear_shift_events


CANDIDATE_VARIABLES: dict[str, tuple[str, str]] = {
    "Cadence": ("cadence", "rpm"),
    "Relative cadence error - phase": ("relative_cadence_error_phase_percent", "%"),
    "Phase cadence ratio": ("phase_cadence_ratio", "ratio"),
    "Local relative cadence error": ("local_relative_cadence_error_percent", "%"),
    "Local cadence ratio": ("local_cadence_ratio", "ratio"),
    "Cadence rate of change - 5 s": ("cadence_rate_5s_rpm_per_s", "rpm/s"),
    "Cadence log rate - 5 s": ("cadence_log_rate_5s_percent_per_s", "%/s"),
    "Accumulated |cadence error|": ("accumulated_abs_cadence_error_s", "s"),
    "Accumulated cadence error outside +/-5%": ("accumulated_cadence_error_outside_5pct_s", "s"),
    "Crank torque": ("crank_torque_Nm", "N*m"),
    "Work per revolution": ("work_per_revolution_J", "J"),
    "Tangential pedal force": ("effective_tangential_force_N", "N"),
    "Pedal-force impulse per revolution": ("pedal_force_impulse_per_rev_N_s", "N*s"),
    "Torque impulse per revolution": ("torque_impulse_Nm_s", "N*m*s"),
    "Normalized torque": ("normalized_torque_ratio", "ratio"),
    "Normalized torque impulse": ("normalized_torque_impulse_ratio", "ratio"),
    "Pedal path velocity": ("pedal_path_velocity_m_s", "m/s"),
    "Cyclic velocity": ("cyclic_velocity_m_s2", "m/s^2"),
    "Power": ("power", "W"),
    "Matched gear ratio": ("matched_gear_ratio", "ratio"),
}


def add_stage_progress(df: pd.DataFrame) -> pd.DataFrame:
    """Add 0-100% progress within each detected protocol stage.

    The stage duration comes from the actual stage assignments in the processed
    activity, so each stage is normalized to the same 0-100% scale
    even if stage timing differs slightly between files.
    """
    out = df.copy()
    if "stage_number" not in out.columns or "elapsed_time_s" not in out.columns:
        out["stage_progress"] = np.nan
        out["stage_progress_percent"] = np.nan
        out["stage_position"] = np.nan
        return out

    stage = pd.to_numeric(out["stage_number"], errors="coerce")
    elapsed = pd.to_numeric(out["elapsed_time_s"], errors="coerce")
    progress = pd.Series(np.nan, index=out.index, dtype=float)

    for stage_num in sorted(stage.dropna().unique()):
        mask = stage.eq(stage_num) & elapsed.notna()
        if not mask.any():
            continue
        times = elapsed.loc[mask]
        start = float(times.min())
        end = float(times.max())
        duration = end - start
        if duration <= 0:
            progress.loc[mask] = 0.0
        else:
            progress.loc[mask] = ((times - start) / duration).clip(0.0, 1.0)

    out["stage_progress"] = progress
    out["stage_progress_percent"] = progress * 100.0
    out["stage_position"] = stage - 1.0 + progress
    return out


def stage_statistics(analyses: Mapping[str, pd.DataFrame], variable: str) -> pd.DataFrame:
    """Long table of stage mean/SD/N for each condition."""
    rows: list[dict[str, object]] = []
    for condition, df in analyses.items():
        if variable not in df.columns or "stage_number" not in df.columns:
            continue
        tmp = pd.DataFrame(
            {
                "stage": pd.to_numeric(df["stage_number"], errors="coerce"),
                "grade": pd.to_numeric(df.get("stage_grade_percent"), errors="coerce"),
                "value": pd.to_numeric(df[variable], errors="coerce"),
            }
        ).dropna(subset=["stage", "value"])
        if tmp.empty:
            continue
        for stage_num, group in tmp.groupby("stage", sort=True):
            vals = group["value"].dropna()
            grade_vals = group["grade"].dropna()
            rows.append(
                {
                    "Condition": condition,
                    "Stage": int(stage_num),
                    "Grade (%)": float(grade_vals.median()) if len(grade_vals) else np.nan,
                    "N": int(len(vals)),
                    "Mean": float(vals.mean()) if len(vals) else np.nan,
                    "SD": float(vals.std(ddof=1)) if len(vals) >= 2 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def pre_shift_values(analyses: Mapping[str, pd.DataFrame], direction: str = "Both") -> pd.DataFrame:
    """One row per inferred shift, tagged with its activity/condition."""
    frames: list[pd.DataFrame] = []
    for condition, df in analyses.items():
        events = gear_shift_events(df).copy()
        if events.empty:
            continue
        if direction in {"Easier", "Harder"} and "gear_shift_direction" in events.columns:
            events = events.loc[events["gear_shift_direction"].eq(direction)].copy()
        if events.empty:
            continue
        events.insert(0, "Condition", condition)
        frames.append(events)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def pre_shift_summary(
    analyses: Mapping[str, pd.DataFrame],
    variables: list[str] | tuple[str, ...],
    direction: str = "Both",
) -> pd.DataFrame:
    """Condition-level mean/SD for candidate values immediately before shifts."""
    events = pre_shift_values(analyses, direction=direction)
    rows: list[dict[str, object]] = []
    if events.empty:
        return pd.DataFrame(columns=["Condition", "Variable", "Units", "N shifts", "Average", "SD"])

    by_column = {column: (label, units) for label, (column, units) in CANDIDATE_VARIABLES.items()}
    for condition, group in events.groupby("Condition", sort=False):
        for variable in variables:
            if variable not in by_column:
                continue
            label, units = by_column[variable]
            pre_col = pre_shift_column(variable)
            if pre_col not in group.columns:
                continue
            vals = pd.to_numeric(group[pre_col], errors="coerce").dropna()
            rows.append(
                {
                    "Condition": condition,
                    "Variable": label,
                    "Units": units,
                    "N shifts": int(len(vals)),
                    "Average": float(vals.mean()) if len(vals) else np.nan,
                    "SD": float(vals.std(ddof=1)) if len(vals) >= 2 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def pre_shift_column(variable: str) -> str:
    special = {
        "power": "power_before_shift_W",
        "cadence": "cadence_before_shift_rpm",
        "crank_torque_Nm": "crank_torque_before_shift_Nm",
        "effective_tangential_force_N": "tangential_force_before_shift_N",
        "torque_impulse_Nm_s": "torque_impulse_before_shift_Nm_s",
        "work_per_revolution_J": "work_per_revolution_before_shift_J",
        "pedal_force_impulse_per_rev_N_s": "pedal_force_impulse_before_shift_N_s",
        "pedal_path_velocity_m_s": "pedal_path_velocity_before_shift_m_s",
        "phase_reference_cadence_rpm": "phase_reference_cadence_before_shift_rpm",
        "phase_cadence_ratio": "phase_cadence_ratio_before_shift",
        "relative_cadence_error_phase_percent": "relative_cadence_error_phase_before_shift_percent",
        "local_reference_cadence_rpm": "local_reference_cadence_before_shift_rpm",
        "local_cadence_ratio": "local_cadence_ratio_before_shift",
        "local_relative_cadence_error_percent": "local_relative_cadence_error_before_shift_percent",
        "cadence_rate_5s_rpm_per_s": "cadence_rate_5s_before_shift_rpm_per_s",
        "cadence_log_rate_5s_percent_per_s": "cadence_log_rate_5s_before_shift_percent_per_s",
        "accumulated_abs_cadence_error_s": "accumulated_abs_cadence_error_before_shift_s",
        "accumulated_cadence_error_outside_5pct_s": "accumulated_cadence_error_outside_5pct_before_shift_s",
        "normalized_torque_ratio": "normalized_torque_before_shift_ratio",
        "normalized_torque_impulse_ratio": "normalized_torque_impulse_before_shift_ratio",
    }
    return special.get(variable, f"{variable}_before_shift")


def shift_aligned_mean_trace(
    df: pd.DataFrame,
    variable: str,
    direction: str = "Both",
    before_s: float = 10.0,
    after_s: float = 5.0,
    step_s: float = 0.5,
) -> pd.DataFrame:
    """Mean +/- SD trace aligned to inferred shifts at t=0.

    Each shift event is interpolated onto a common relative-time grid using the
    native FIT timestamps. This makes trials with slightly irregular recording
    intervals directly comparable.
    """
    if variable not in df.columns or "elapsed_time_s" not in df.columns:
        return pd.DataFrame()
    events = gear_shift_events(df)
    if events.empty or "shift_time_s" not in events.columns:
        return pd.DataFrame()
    if direction in {"Easier", "Harder"} and "gear_shift_direction" in events.columns:
        events = events.loc[events["gear_shift_direction"].eq(direction)]
    if events.empty:
        return pd.DataFrame()

    t = pd.to_numeric(df["elapsed_time_s"], errors="coerce")
    y = pd.to_numeric(df[variable], errors="coerce")
    base = pd.DataFrame({"t": t, "y": y}).dropna().sort_values("t")
    if len(base) < 2:
        return pd.DataFrame()
    base = base.groupby("t", as_index=False)["y"].mean()
    source_t = base["t"].to_numpy(float)
    source_y = base["y"].to_numpy(float)
    grid = np.arange(-float(before_s), float(after_s) + step_s * 0.5, float(step_s))
    traces: list[np.ndarray] = []

    for shift_t in pd.to_numeric(events["shift_time_s"], errors="coerce").dropna():
        query = float(shift_t) + grid
        valid = (query >= source_t.min()) & (query <= source_t.max())
        if valid.sum() < max(3, int(len(grid) * 0.5)):
            continue
        arr = np.full(len(grid), np.nan, dtype=float)
        arr[valid] = np.interp(query[valid], source_t, source_y)
        traces.append(arr)

    if not traces:
        return pd.DataFrame()
    matrix = np.vstack(traces)
    count = np.sum(np.isfinite(matrix), axis=0)
    mean = np.nanmean(matrix, axis=0)
    sd = np.full(len(grid), np.nan, dtype=float)
    for i in range(len(grid)):
        vals = matrix[:, i]
        vals = vals[np.isfinite(vals)]
        if len(vals) >= 2:
            sd[i] = vals.std(ddof=1)
    return pd.DataFrame(
        {
            "relative_time_s": grid,
            "mean": mean,
            "sd": sd,
            "lower": mean - sd,
            "upper": mean + sd,
            "n_events": count,
        }
    )


def between_condition_spread(summary: pd.DataFrame) -> pd.DataFrame:
    """Descriptive spread of pre-shift means across uploaded conditions.

    For percentage-error variables the raw range is reported in percentage
    points. For other variables both raw range and range relative to the grand
    mean are reported. This is descriptive only, not a predictive validation.
    """
    if summary.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for variable, group in summary.groupby("Variable", sort=False):
        means = pd.to_numeric(group["Average"], errors="coerce").dropna()
        if len(means) < 2:
            continue
        units = str(group["Units"].iloc[0])
        raw_range = float(means.max() - means.min())
        grand = float(means.mean())
        relative = np.nan if abs(grand) < 1e-12 else abs(raw_range / grand) * 100.0
        rows.append(
            {
                "Variable": variable,
                "Units": units,
                "Conditions": int(len(means)),
                "Min condition mean": float(means.min()),
                "Max condition mean": float(means.max()),
                "Between-condition range": raw_range,
                "Range / grand mean (%)": relative,
            }
        )
    return pd.DataFrame(rows)
