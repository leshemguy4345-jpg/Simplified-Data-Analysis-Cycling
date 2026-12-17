from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


CORE_VARIABLES: dict[str, tuple[str, str]] = {
    "Cadence": ("cadence", "rpm"),
    "Power": ("power", "W"),
    "Crank torque": ("crank_torque_Nm", "N*m"),
    "Tangential pedal force": ("effective_tangential_force_N", "N"),
    "Pedal path velocity": ("pedal_path_velocity_m_s", "m/s"),
    "Cyclic velocity": ("cyclic_velocity_m_s2", "m/s^2"),
    "Matched gear ratio": ("matched_gear_ratio", "ratio"),
    "Calculated gear ratio": ("calculated_gear_ratio", "ratio"),
    "Speed": ("speed_kmh", "km/h"),
}

PHASE_SCOPES = ("Increasing", "Decreasing", "Whole trial")


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _window_means(
    df: pd.DataFrame,
    event_time_s: float,
    window_s: float,
    variables: Mapping[str, tuple[str, str]],
) -> tuple[dict[str, float], int]:
    """Mean values in [event_time-window_s, event_time), excluding the event sample."""
    t = _numeric(df, "elapsed_time_s")
    mask = t.ge(float(event_time_s) - float(window_s)) & t.lt(float(event_time_s))
    subset = df.loc[mask]
    means: dict[str, float] = {}
    for label, (column, _units) in variables.items():
        vals = _numeric(subset, column).dropna()
        means[label] = float(vals.mean()) if len(vals) else np.nan
    return means, int(mask.sum())


def _normalize_scope(scope: str | None) -> str | None:
    if scope is None:
        return None
    text = str(scope).strip().lower()
    if text in {"whole", "whole trial", "all", "overall"}:
        return None
    if text.startswith("inc"):
        return "Increasing"
    if text.startswith("dec"):
        return "Decreasing"
    raise ValueError("scope must be Increasing, Decreasing, or Whole trial.")


def _filter_scope(events: pd.DataFrame, scope: str | None) -> pd.DataFrame:
    phase = _normalize_scope(scope)
    if phase is None or events.empty:
        return events.copy()
    if "Phase" not in events.columns:
        return events.iloc[0:0].copy()
    return events.loc[events["Phase"].astype("string").eq(phase)].copy()


def bad_gear_windows(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
) -> pd.DataFrame:
    """One row per confirmed shift, using the preceding window as the 'sad gear' period."""
    variables = CORE_VARIABLES if variables is None else variables
    if "gear_shift" not in df.columns or "elapsed_time_s" not in df.columns:
        return pd.DataFrame()
    shift_rows = df.loc[df["gear_shift"].fillna(False).astype(bool)].copy()
    if shift_rows.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _idx, event in shift_rows.iterrows():
        event_time = pd.to_numeric(
            pd.Series([event.get("shift_time_s", event.get("elapsed_time_s"))]),
            errors="coerce",
        ).iloc[0]
        if not np.isfinite(event_time):
            continue
        means, n_samples = _window_means(df, float(event_time), window_s, variables)
        phase = event.get("grade_phase", pd.NA)
        row: dict[str, object] = {
            "Event": "Sad gear",
            "Phase": phase,
            "Event time (s)": float(event_time),
            "Window start (s)": float(event_time) - float(window_s),
            "Window end (s)": float(event_time),
            "Samples": n_samples,
            "Shift direction": event.get("gear_shift_direction", pd.NA),
            "Gear from": event.get("gear_from", pd.NA),
            "Gear to": event.get("gear_to", pd.NA),
            "Stage": event.get("stage_number", pd.NA),
            "Grade (%)": event.get("stage_grade_percent", np.nan),
        }
        row.update(means)
        rows.append(row)
    return _filter_scope(pd.DataFrame(rows), scope)


def grade_change_times(df: pd.DataFrame) -> pd.DataFrame:
    """Return the start time of each stage after stage 1, using assigned/refined stages."""
    required = {"elapsed_time_s", "stage_number", "stage_grade_percent"}
    if not required.issubset(df.columns):
        return pd.DataFrame()
    work = pd.DataFrame(
        {
            "time": _numeric(df, "elapsed_time_s"),
            "stage": _numeric(df, "stage_number"),
            "grade": _numeric(df, "stage_grade_percent"),
        }
    ).dropna()
    if work.empty:
        return pd.DataFrame()
    stages = (
        work.groupby("stage", as_index=False)
        .agg(**{"Event time (s)": ("time", "min"), "Grade (%)": ("grade", "median")})
        .sort_values("stage")
        .reset_index(drop=True)
    )
    if len(stages) <= 1:
        return pd.DataFrame()
    stages["Previous grade (%)"] = stages["Grade (%)"].shift(1)
    stages = stages.iloc[1:].copy()
    stages["Stage"] = stages["stage"].astype(int)
    delta = stages["Grade (%)"] - stages["Previous grade (%)"]
    stages["Phase"] = np.where(delta.gt(0), "Increasing", np.where(delta.lt(0), "Decreasing", pd.NA))
    return stages[["Event time (s)", "Stage", "Previous grade (%)", "Grade (%)", "Phase"]].reset_index(drop=True)


def happy_gear_windows(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
) -> pd.DataFrame:
    """One row per grade change, using the preceding window as the 'happy gear' period."""
    variables = CORE_VARIABLES if variables is None else variables
    changes = grade_change_times(df)
    if changes.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, event in changes.iterrows():
        event_time = float(event["Event time (s)"])
        means, n_samples = _window_means(df, event_time, window_s, variables)
        row: dict[str, object] = {
            "Event": "Happy gear",
            "Phase": event.get("Phase", pd.NA),
            "Event time (s)": event_time,
            "Window start (s)": event_time - float(window_s),
            "Window end (s)": event_time,
            "Samples": n_samples,
            "Stage": int(event["Stage"]),
            "Grade from (%)": float(event["Previous grade (%)"]),
            "Grade to (%)": float(event["Grade (%)"]),
        }
        row.update(means)
        rows.append(row)
    return _filter_scope(pd.DataFrame(rows), scope)


def bad_happy_summary(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
) -> pd.DataFrame:
    """Summary across event-level window means for sad vs happy gear periods."""
    variables = CORE_VARIABLES if variables is None else variables
    bad = bad_gear_windows(df, window_s=window_s, variables=variables, scope=scope)
    happy = happy_gear_windows(df, window_s=window_s, variables=variables, scope=scope)
    rows: list[dict[str, object]] = []
    for label, (_column, units) in variables.items():
        bad_vals = pd.to_numeric(bad.get(label, pd.Series(dtype=float)), errors="coerce").dropna()
        happy_vals = pd.to_numeric(happy.get(label, pd.Series(dtype=float)), errors="coerce").dropna()
        bad_mean = float(bad_vals.mean()) if len(bad_vals) else np.nan
        happy_mean = float(happy_vals.mean()) if len(happy_vals) else np.nan
        rows.append(
            {
                "Variable": label,
                "Units": units,
                "Sad gear windows": int(len(bad_vals)),
                "Sad gear mean": bad_mean,
                "Sad gear SD": float(bad_vals.std(ddof=1)) if len(bad_vals) >= 2 else np.nan,
                "Happy gear windows": int(len(happy_vals)),
                "Happy gear mean": happy_mean,
                "Happy gear SD": float(happy_vals.std(ddof=1)) if len(happy_vals) >= 2 else np.nan,
                "Sad - happy": bad_mean - happy_mean if np.isfinite(bad_mean) and np.isfinite(happy_mean) else np.nan,
            }
        )
    return pd.DataFrame(rows)



def gear_window_membership(df: pd.DataFrame, window_s: float = 5.0) -> pd.DataFrame:
    """Return sample-level Sad/Happy membership for raw-data auditing.

    A sample belongs to a window when its elapsed time is in
    [event_time - window_s, event_time), matching the event-window means.
    """
    out = pd.DataFrame(index=df.index)
    out["Sad gear window"] = False
    out["Happy gear window"] = False

    if "elapsed_time_s" not in df.columns:
        out["Gear window classification"] = ""
        return out

    elapsed = _numeric(df, "elapsed_time_s")
    sad_events = bad_gear_windows(df, window_s=window_s, variables={})
    happy_events = happy_gear_windows(df, window_s=window_s, variables={})

    for events, column in ((sad_events, "Sad gear window"), (happy_events, "Happy gear window")):
        if events.empty:
            continue
        mask = pd.Series(False, index=df.index)
        for _, event in events.iterrows():
            start = pd.to_numeric(pd.Series([event.get("Window start (s)")]), errors="coerce").iloc[0]
            end = pd.to_numeric(pd.Series([event.get("Window end (s)")]), errors="coerce").iloc[0]
            if np.isfinite(start) and np.isfinite(end):
                mask |= elapsed.ge(float(start)) & elapsed.lt(float(end))
        out[column] = mask.fillna(False).astype(bool)

    sad = out["Sad gear window"]
    happy = out["Happy gear window"]
    out["Gear window classification"] = np.select(
        [sad & happy, sad, happy],
        ["Sad + Happy", "Sad gear", "Happy gear"],
        default="",
    )
    return out

def compare_bad_happy(
    analyses: Mapping[str, pd.DataFrame],
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
) -> pd.DataFrame:
    """Long summary table for multiple uploaded conditions."""
    frames: list[pd.DataFrame] = []
    for condition, df in analyses.items():
        s = bad_happy_summary(df, window_s=window_s, variables=variables, scope=scope)
        if s.empty:
            continue
        s.insert(0, "Condition", condition)
        frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
