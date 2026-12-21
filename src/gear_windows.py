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


def _stage_transitions(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per protocol grade transition keyed by the target stage.

    The target stage is the stage entered after the grade change. This lets the
    Happy window before the transition pair directly with the Sad response that
    occurs after that same transition.
    """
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
    stages["Expected shift direction"] = np.where(
        delta.gt(0), "Easier", np.where(delta.lt(0), "Harder", pd.NA)
    )
    stages["Transition"] = (
        stages["Previous grade (%)"].map(lambda x: f"{float(x):g}%")
        + " -> "
        + stages["Grade (%)"].map(lambda x: f"{float(x):g}%")
    )
    return stages[
        [
            "Event time (s)",
            "Stage",
            "Previous grade (%)",
            "Grade (%)",
            "Phase",
            "Expected shift direction",
            "Transition",
        ]
    ].reset_index(drop=True)


def _confirmed_shifts(df: pd.DataFrame) -> pd.DataFrame:
    if "gear_shift" not in df.columns or "elapsed_time_s" not in df.columns:
        return pd.DataFrame()
    shifts = df.loc[df["gear_shift"].fillna(False).astype(bool)].copy()
    if shifts.empty:
        return shifts
    if "shift_time_s" in shifts.columns:
        event_time = pd.to_numeric(shifts["shift_time_s"], errors="coerce")
    else:
        event_time = pd.Series(np.nan, index=shifts.index, dtype=float)
    fallback = _numeric(shifts, "elapsed_time_s")
    shifts["__event_time"] = event_time.where(event_time.notna(), fallback)
    shifts["__stage"] = _numeric(shifts, "stage_number")
    shifts = shifts.loc[np.isfinite(shifts["__event_time"])].sort_values("__event_time").copy()
    return shifts


def shift_decision_clusters(df: pd.DataFrame, cluster_s: float = 10.0) -> pd.DataFrame:
    """Return generic first-shift decision clusters without crossing stage boundaries."""
    shifts = _confirmed_shifts(df)
    if shifts.empty:
        return pd.DataFrame()

    cluster_ids: list[int] = []
    cluster_id = -1
    cluster_start = -np.inf
    cluster_stage = np.nan
    for _, row in shifts.iterrows():
        t = float(row["__event_time"])
        stage = row.get("__stage", np.nan)
        same_stage = (
            (pd.isna(stage) and pd.isna(cluster_stage))
            or (pd.notna(stage) and pd.notna(cluster_stage) and float(stage) == float(cluster_stage))
        )
        if cluster_id < 0 or not same_stage or t > cluster_start + float(cluster_s):
            cluster_id += 1
            cluster_start = t
            cluster_stage = stage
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
    """Return one physiologically matched Sad event per grade transition.

    Sad gear is the mean of the ``window_s`` seconds immediately before the
    first shift in the expected direction after a grade change:

    * Increasing grade -> first Easier shift in the new stage.
    * Decreasing grade -> first Harder shift in the new stage.

    Later shifts in that same stage are not additional Sad events. Shifts within
    ``cluster_s`` seconds after the selected first shift are retained only as an
    audit count of corrective shifts from that same decision.
    """
    variables = CORE_VARIABLES if variables is None else variables
    transitions = _filter_scope(_stage_transitions(df), scope)
    shifts = _confirmed_shifts(df)
    if transitions.empty or shifts.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, transition in transitions.iterrows():
        stage = int(transition["Stage"])
        expected = str(transition["Expected shift direction"])
        stage_shifts = shifts.loc[shifts["__stage"].eq(float(stage))].copy()
        if stage_shifts.empty or "gear_shift_direction" not in stage_shifts.columns:
            continue
        expected_shifts = stage_shifts.loc[
            stage_shifts["gear_shift_direction"].astype("string").eq(expected)
        ].sort_values("__event_time")
        if expected_shifts.empty:
            continue

        event = expected_shifts.iloc[0]
        event_time = float(event["__event_time"])
        corrective = stage_shifts.loc[
            stage_shifts["__event_time"].ge(event_time)
            & stage_shifts["__event_time"].le(event_time + float(cluster_s))
        ].copy()
        means, n_samples = _window_means(df, event_time, window_s, variables)

        row: dict[str, object] = {
            "Event": "Sad gear",
            "Phase": transition["Phase"],
            "Event time (s)": event_time,
            "Window start (s)": event_time - float(window_s),
            "Window end (s)": event_time,
            "Samples": n_samples,
            "Decision cluster (s)": float(cluster_s),
            "Shifts in decision cluster": int(len(corrective)),
            "Additional shifts grouped": int(max(0, len(corrective) - 1)),
            "Last shift in cluster (s)": float(corrective["__event_time"].max()) if len(corrective) else event_time,
            "Expected shift direction": expected,
            "Shift direction": event.get("gear_shift_direction", pd.NA),
            "Gear from": event.get("gear_from", pd.NA),
            "Gear to": event.get("gear_to", pd.NA),
            "Stage": stage,
            "Grade from (%)": float(transition["Previous grade (%)"]),
            "Grade to (%)": float(transition["Grade (%)"]),
            "Grade (%)": float(transition["Grade (%)"]),
            "Transition": transition["Transition"],
        }
        row.update(means)
        rows.append(row)
    return pd.DataFrame(rows)


def grade_change_times(df: pd.DataFrame) -> pd.DataFrame:
    """Return protocol grade changes using the target-stage convention."""
    transitions = _stage_transitions(df)
    if transitions.empty:
        return pd.DataFrame()
    return transitions[
        ["Event time (s)", "Stage", "Previous grade (%)", "Grade (%)", "Phase", "Transition"]
    ].copy()


def happy_gear_windows(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
) -> pd.DataFrame:
    """Return the steady-state 5 s immediately before each grade transition."""
    variables = CORE_VARIABLES if variables is None else variables
    changes = _filter_scope(_stage_transitions(df), scope)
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
            "Transition": event["Transition"],
        }
        row.update(means)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_gear_windows(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return Sad and Happy event tables restricted to the same transitions."""
    variables = CORE_VARIABLES if variables is None else variables
    sad = bad_gear_windows(df, window_s=window_s, variables=variables, scope=scope, cluster_s=cluster_s)
    happy = happy_gear_windows(df, window_s=window_s, variables=variables, scope=scope)
    if sad.empty or happy.empty or "Stage" not in sad.columns or "Stage" not in happy.columns:
        return sad.iloc[0:0].copy(), happy.iloc[0:0].copy()
    stages = sorted(set(pd.to_numeric(sad["Stage"], errors="coerce").dropna().astype(int)))
    sad_paired = sad.loc[pd.to_numeric(sad["Stage"], errors="coerce").isin(stages)].copy()
    happy_paired = happy.loc[pd.to_numeric(happy["Stage"], errors="coerce").isin(stages)].copy()
    return sad_paired.reset_index(drop=True), happy_paired.reset_index(drop=True)


def bad_happy_summary(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = 10.0,
) -> pd.DataFrame:
    """Summary across stage-paired Sad and Happy window means."""
    variables = CORE_VARIABLES if variables is None else variables
    sad, happy = paired_gear_windows(
        df, window_s=window_s, variables=variables, scope=scope, cluster_s=cluster_s
    )
    rows: list[dict[str, object]] = []
    for label, (_column, units) in variables.items():
        sad_vals = pd.to_numeric(sad.get(label, pd.Series(dtype=float)), errors="coerce").dropna()
        happy_vals = pd.to_numeric(happy.get(label, pd.Series(dtype=float)), errors="coerce").dropna()
        sad_mean = float(sad_vals.mean()) if len(sad_vals) else np.nan
        happy_mean = float(happy_vals.mean()) if len(happy_vals) else np.nan
        rows.append(
            {
                "Variable": label,
                "Units": units,
                "Paired transitions": int(min(len(sad_vals), len(happy_vals))),
                "Sad gear windows": int(len(sad_vals)),
                "Sad gear mean": sad_mean,
                "Sad gear SD": float(sad_vals.std(ddof=1)) if len(sad_vals) >= 2 else np.nan,
                "Happy gear windows": int(len(happy_vals)),
                "Happy gear mean": happy_mean,
                "Happy gear SD": float(happy_vals.std(ddof=1)) if len(happy_vals) >= 2 else np.nan,
                "Sad - happy": sad_mean - happy_mean if np.isfinite(sad_mean) and np.isfinite(happy_mean) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def gear_window_membership(
    df: pd.DataFrame,
    window_s: float = 5.0,
    cluster_s: float = 10.0,
    scope: str | None = None,
) -> pd.DataFrame:
    """Return sample-level membership for the exact paired windows used in summaries."""
    out = pd.DataFrame(index=df.index)
    out["Sad gear window"] = False
    out["Happy gear window"] = False

    if "elapsed_time_s" not in df.columns:
        out["Gear window classification"] = ""
        return out

    elapsed = _numeric(df, "elapsed_time_s")
    sad_events, happy_events = paired_gear_windows(
        df, window_s=window_s, variables={}, scope=scope, cluster_s=cluster_s
    )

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
    """Long paired Sad/Happy summary table for multiple uploaded conditions."""
    frames: list[pd.DataFrame] = []
    for condition, df in analyses.items():
        s = bad_happy_summary(df, window_s=window_s, variables=variables, scope=scope, cluster_s=cluster_s)
        if s.empty:
            continue
        s.insert(0, "Condition", condition)
        frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
