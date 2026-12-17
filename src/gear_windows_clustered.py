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


def shift_decision_clusters(df: pd.DataFrame, cluster_s: float = 10.0) -> pd.DataFrame:
    """Return the first shift from each rider decision cluster.

    The first confirmed shift starts a decision cluster. Any additional confirmed
    shifts occurring within ``cluster_s`` seconds of that first shift are treated
    as corrective shifts from the same decision and are not separate Sad events.
    A new Sad event starts only after that first-shift window has elapsed.
    """
    if "gear_shift" not in df.columns or "elapsed_time_s" not in df.columns:
        return pd.DataFrame()

    shifts = df.loc[df["gear_shift"].fillna(False).astype(bool)].copy()
    if shifts.empty:
        return pd.DataFrame()

    event_time = pd.to_numeric(shifts.get("shift_time_s"), errors="coerce") if "shift_time_s" in shifts.columns else pd.Series(np.nan, index=shifts.index)
    fallback = _numeric(shifts, "elapsed_time_s")
    shifts["__event_time"] = event_time.where(event_time.notna(), fallback)
    shifts = shifts.loc[np.isfinite(shifts["__event_time"])].sort_values("__event_time").copy()
    if shifts.empty:
        return pd.DataFrame()

    cluster_ids: list[int] = []
    cluster_id = -1
    cluster_start = -np.inf
    for t in shifts["__event_time"].to_numpy(dtype=float):
        if cluster_id < 0 or t > cluster_start + float(cluster_s):
            cluster_id += 1
            cluster_start = float(t)
        cluster_ids.append(cluster_id)
    shifts["__cluster_id"] = cluster_ids

    rows: list[pd.Series] = []
    for _, group in shifts.groupby("__cluster_id", sort=True):
        first = group.iloc[0].copy()
        first["__cluster_shift_count"] = int(len(group))
        first["__cluster_end_time"] = float(group["__event_time"].max())
        first["__suppressed_shifts"] = int(max(0, len(group) - 1))
        rows.append(first)
    return pd.DataFrame(rows).reset_index(drop=True)


def bad_gear_windows(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = 10.0,
) -> pd.DataFrame:
    """One Sad event per shift decision cluster.

    Sad gear is the mean of the ``window_s`` seconds immediately before the
    *first* confirmed shift in a decision cluster. Later corrective shifts within
    ``cluster_s`` seconds of that first shift are grouped into the same decision.
    """
    variables = CORE_VARIABLES if variables is None else variables
    shift_rows = shift_decision_clusters(df, cluster_s=cluster_s)
    if shift_rows.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, event in shift_rows.iterrows():
        event_time = float(event["__event_time"])
        means, n_samples = _window_means(df, event_time, window_s, variables)
        phase = event.get("grade_phase", pd.NA)
        row: dict[str, object] = {
            "Event": "Sad gear",
            "Phase": phase,
            "Event time (s)": event_time,
            "Window start (s)": event_time - float(window_s),
            "Window end (s)": event_time,
            "Samples": n_samples,
            "Decision cluster (s)": float(cluster_s),
            "Shifts in decision cluster": int(event.get("__cluster_shift_count", 1)),
            "Additional shifts grouped": int(event.get("__suppressed_shifts", 0)),
            "Last shift in cluster (s)": float(event.get("__cluster_end_time", event_time)),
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
    """One Happy event per grade change, using the final steady-state 5 seconds.

    Happy gear is the immediate ``window_s`` seconds before each grade change.
    In this protocol that is the end of the current grade stage, when the rider
    has had the longest time to settle into the chosen gear.
    """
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
    cluster_s: float = 10.0,
) -> pd.DataFrame:
    """Summary across event-level Sad and Happy window means."""
    variables = CORE_VARIABLES if variables is None else variables
    bad = bad_gear_windows(df, window_s=window_s, variables=variables, scope=scope, cluster_s=cluster_s)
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


def gear_window_membership(df: pd.DataFrame, window_s: float = 5.0, cluster_s: float = 10.0) -> pd.DataFrame:
    """Return sample-level Sad/Happy membership for raw-data auditing."""
    out = pd.DataFrame(index=df.index)
    out["Sad gear window"] = False
    out["Happy gear window"] = False

    if "elapsed_time_s" not in df.columns:
        out["Gear window classification"] = ""
        return out

    elapsed = _numeric(df, "elapsed_time_s")
    sad_events = bad_gear_windows(df, window_s=window_s, variables={}, cluster_s=cluster_s)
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
    cluster_s: float = 10.0,
) -> pd.DataFrame:
    """Long summary table for multiple uploaded conditions."""
    frames: list[pd.DataFrame] = []
    for condition, df in analyses.items():
        s = bad_happy_summary(df, window_s=window_s, variables=variables, scope=scope, cluster_s=cluster_s)
        if s.empty:
            continue
        s.insert(0, "Condition", condition)
        frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
