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


def _first_finite(df: pd.DataFrame, column: str, default: float) -> float:
    vals = _numeric(df, column).replace([np.inf, -np.inf], np.nan).dropna()
    return float(vals.iloc[0]) if len(vals) else float(default)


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


def _fallback_stage_duration(df: pd.DataFrame) -> float:
    """Infer stage duration only when protocol metadata is unavailable."""
    if {"stage_number", "elapsed_time_s"}.issubset(df.columns):
        work = pd.DataFrame({
            "stage": _numeric(df, "stage_number"),
            "time": _numeric(df, "elapsed_time_s"),
        }).dropna()
        if not work.empty:
            starts = work.groupby("stage")["time"].min().sort_index()
            diffs = starts.diff().dropna()
            diffs = diffs.loc[diffs.gt(0)]
            if len(diffs):
                return float(diffs.median())
    return 60.0


def _protocol_grades_from_df(df: pd.DataFrame) -> list[float]:
    peak = _first_finite(df, "protocol_peak_grade_percent", np.nan)
    step = _first_finite(df, "protocol_grade_step_percent", np.nan)
    if np.isfinite(peak) and np.isfinite(step) and peak >= 0 and step > 0:
        n_up = int(round(float(peak) / float(step)))
        up = [float(i * step) for i in range(n_up + 1)]
        if up and not np.isclose(up[-1], peak):
            up[-1] = float(peak)
        return up + up[-2::-1]

    if {"stage_number", "stage_grade_percent"}.issubset(df.columns):
        work = pd.DataFrame({
            "stage": _numeric(df, "stage_number"),
            "grade": _numeric(df, "stage_grade_percent"),
        }).dropna()
        if not work.empty:
            by_stage = work.groupby("stage")["grade"].median().sort_index()
            return [float(x) for x in by_stage.to_list()]
    return []


def _protocol_clock(df: pd.DataFrame) -> tuple[float, float, list[float]]:
    """Return protocol start, fixed stage duration, and ordered protocol grades.

    The Happy analysis intentionally uses this nominal protocol clock rather than
    FIT-refined operator boundary times. This keeps a 60 s protocol at exactly
    60, 120, 180 ... seconds even when a manual grade change occurs a few seconds
    early or late in the FIT grade trace.
    """
    duration = _first_finite(df, "protocol_stage_duration_s", np.nan)
    if not np.isfinite(duration) or duration <= 0:
        duration = _fallback_stage_duration(df)

    start = _first_finite(df, "protocol_start_offset_s", np.nan)
    if not np.isfinite(start):
        if {"stage_number", "elapsed_time_s"}.issubset(df.columns):
            stage = _numeric(df, "stage_number")
            time = _numeric(df, "elapsed_time_s")
            vals = time.loc[stage.eq(1)].dropna()
            start = float(vals.min()) if len(vals) else 0.0
        else:
            start = 0.0

    return float(start), float(duration), _protocol_grades_from_df(df)


def _nominal_transitions(df: pd.DataFrame) -> pd.DataFrame:
    """Return scheduled protocol transitions from the fixed stage clock."""
    if "elapsed_time_s" not in df.columns:
        return pd.DataFrame()
    start, duration, grades = _protocol_clock(df)
    if len(grades) <= 1:
        return pd.DataFrame()

    max_time = _numeric(df, "elapsed_time_s").dropna()
    max_time_s = float(max_time.max()) if len(max_time) else -np.inf

    rows: list[dict[str, object]] = []
    for k in range(1, len(grades)):
        event_time = start + duration * k
        # Do not manufacture transitions after a truncated recording ends.
        if event_time > max_time_s + 1e-9:
            break
        previous = float(grades[k - 1])
        current = float(grades[k])
        delta = current - previous
        if delta > 0:
            phase = "Increasing"
            direction = "Easier"
        elif delta < 0:
            phase = "Decreasing"
            direction = "Harder"
        else:
            continue
        rows.append({
            "Event time (s)": float(event_time),
            "Stage": int(k + 1),
            "Previous grade (%)": previous,
            "Grade (%)": current,
            "Phase": phase,
            "Expected shift direction": direction,
            "Transition": f"{previous:g}% -> {current:g}%",
            "Stage start (s)": float(event_time),
            "Stage end (s)": float(event_time + duration),
            "Boundary basis": "Nominal protocol clock",
        })
    return pd.DataFrame(rows)


def _stage_transitions(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible alias for the nominal protocol transitions."""
    return _nominal_transitions(df)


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
    shifts = shifts.loc[np.isfinite(shifts["__event_time"])].sort_values("__event_time").copy()
    return shifts


def _clusters_from_expected_shifts(
    stage_shifts: pd.DataFrame,
    expected_shifts: pd.DataFrame,
    cluster_s: float,
) -> list[tuple[pd.Series, pd.DataFrame]]:
    """Anchor each decision cluster to its first expected-direction shift."""
    if expected_shifts.empty:
        return []
    expected = expected_shifts.sort_values("__event_time").reset_index(drop=True)
    clusters: list[tuple[pd.Series, pd.DataFrame]] = []
    i = 0
    while i < len(expected):
        first = expected.iloc[i]
        start_t = float(first["__event_time"])
        end_t = start_t + float(cluster_s)
        grouped = stage_shifts.loc[
            stage_shifts["__event_time"].ge(start_t)
            & stage_shifts["__event_time"].le(end_t)
        ].sort_values("__event_time").copy()
        clusters.append((first, grouped))
        i += 1
        while i < len(expected) and float(expected.iloc[i]["__event_time"]) <= end_t:
            i += 1
    return clusters


def shift_decision_clusters(df: pd.DataFrame, cluster_s: float = 10.0) -> pd.DataFrame:
    """Return generic first-shift clusters anchored to a 10 s decision window."""
    shifts = _confirmed_shifts(df)
    if shifts.empty:
        return pd.DataFrame()
    rows: list[pd.Series] = []
    i = 0
    shifts = shifts.reset_index(drop=True)
    while i < len(shifts):
        first = shifts.iloc[i].copy()
        start_t = float(first["__event_time"])
        end_t = start_t + float(cluster_s)
        group = shifts.loc[
            shifts["__event_time"].ge(start_t) & shifts["__event_time"].le(end_t)
        ]
        first["__cluster_shift_count"] = int(len(group))
        first["__cluster_end_time"] = float(group["__event_time"].max())
        first["__suppressed_shifts"] = int(max(0, len(group) - 1))
        rows.append(first)
        i += 1
        while i < len(shifts) and float(shifts.iloc[i]["__event_time"]) <= end_t:
            i += 1
    return pd.DataFrame(rows).reset_index(drop=True)


def bad_gear_windows(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = 10.0,
) -> pd.DataFrame:
    """Return one Sad window for each distinct shift decision.

    Within each scheduled grade stage, only shifts in the physiologically expected
    direction are eligible: Easier while grade is increasing, Harder while grade
    is decreasing. The first eligible shift starts a decision cluster. Additional
    shifts within ``cluster_s`` seconds of that first shift are grouped into the
    same decision. A later eligible shift after that cluster becomes another Sad
    event, even when it occurs in the same 60 s stage.
    """
    variables = CORE_VARIABLES if variables is None else variables
    transitions = _filter_scope(_nominal_transitions(df), scope)
    shifts = _confirmed_shifts(df)
    if transitions.empty or shifts.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, transition in transitions.iterrows():
        stage = int(transition["Stage"])
        stage_start = float(transition["Stage start (s)"])
        stage_end = float(transition["Stage end (s)"])
        expected = str(transition["Expected shift direction"])

        stage_shifts = shifts.loc[
            shifts["__event_time"].ge(stage_start)
            & shifts["__event_time"].lt(stage_end)
        ].copy()
        if stage_shifts.empty or "gear_shift_direction" not in stage_shifts.columns:
            continue
        expected_shifts = stage_shifts.loc[
            stage_shifts["gear_shift_direction"].astype("string").eq(expected)
        ].copy()
        if expected_shifts.empty:
            continue

        clusters = _clusters_from_expected_shifts(stage_shifts, expected_shifts, cluster_s)
        for decision_number, (event, grouped) in enumerate(clusters, start=1):
            event_time = float(event["__event_time"])
            means, n_samples = _window_means(df, event_time, window_s, variables)
            row: dict[str, object] = {
                "Event": "Sad gear",
                "Phase": transition["Phase"],
                "Event time (s)": event_time,
                "Window start (s)": event_time - float(window_s),
                "Window end (s)": event_time,
                "Samples": n_samples,
                "Decision in stage": int(decision_number),
                "Decision cluster (s)": float(cluster_s),
                "Shifts in decision cluster": int(len(grouped)),
                "Additional shifts grouped": int(max(0, len(grouped) - 1)),
                "Last shift in cluster (s)": float(grouped["__event_time"].max()) if len(grouped) else event_time,
                "Expected shift direction": expected,
                "Shift direction": event.get("gear_shift_direction", pd.NA),
                "Gear from": event.get("gear_from", pd.NA),
                "Gear to": event.get("gear_to", pd.NA),
                "Stage": stage,
                "Grade from (%)": float(transition["Previous grade (%)"]),
                "Grade to (%)": float(transition["Grade (%)"]),
                "Grade (%)": float(transition["Grade (%)"]),
                "Transition": transition["Transition"],
                "Stage start (s)": stage_start,
                "Stage end (s)": stage_end,
            }
            row.update(means)
            rows.append(row)
    return pd.DataFrame(rows)


def grade_change_times(df: pd.DataFrame) -> pd.DataFrame:
    """Return scheduled protocol grade changes from the nominal fixed clock."""
    transitions = _nominal_transitions(df)
    if transitions.empty:
        return pd.DataFrame()
    return transitions[
        ["Event time (s)", "Stage", "Previous grade (%)", "Grade (%)", "Phase", "Transition", "Boundary basis"]
    ].copy()


def happy_gear_windows(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
) -> pd.DataFrame:
    """Return the final steady-state window before each scheduled stage boundary.

    For the current 60 s protocol these windows are 55-60, 115-120, 175-180,
    and so on. FIT-refined manual grade-change times are intentionally ignored.
    """
    variables = CORE_VARIABLES if variables is None else variables
    changes = _filter_scope(_nominal_transitions(df), scope)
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
            "Boundary basis": "Nominal protocol clock",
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
    """Backward-compatible API returning all Sad decisions and all Happy stages.

    Counts are intentionally allowed to differ because a stage may contain zero,
    one, or multiple genuine Sad decisions, while Happy contributes one steady
    state window per scheduled grade transition.
    """
    variables = CORE_VARIABLES if variables is None else variables
    sad = bad_gear_windows(df, window_s=window_s, variables=variables, scope=scope, cluster_s=cluster_s)
    happy = happy_gear_windows(df, window_s=window_s, variables=variables, scope=scope)
    return sad.reset_index(drop=True), happy.reset_index(drop=True)


def bad_happy_summary(
    df: pd.DataFrame,
    window_s: float = 5.0,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = 10.0,
) -> pd.DataFrame:
    """Summary across all Sad decisions and scheduled Happy steady-state windows."""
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
        rows.append({
            "Variable": label,
            "Units": units,
            "Sad gear windows": int(len(sad_vals)),
            "Sad gear mean": sad_mean,
            "Sad gear SD": float(sad_vals.std(ddof=1)) if len(sad_vals) >= 2 else np.nan,
            "Happy gear windows": int(len(happy_vals)),
            "Happy gear mean": happy_mean,
            "Happy gear SD": float(happy_vals.std(ddof=1)) if len(happy_vals) >= 2 else np.nan,
            "Sad - happy": sad_mean - happy_mean if np.isfinite(sad_mean) and np.isfinite(happy_mean) else np.nan,
        })
    return pd.DataFrame(rows)


def gear_window_membership(
    df: pd.DataFrame,
    window_s: float = 5.0,
    cluster_s: float = 10.0,
    scope: str | None = None,
) -> pd.DataFrame:
    """Return sample-level membership for the exact Sad and Happy analysis windows."""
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
    """Long Sad/Happy summary table for multiple uploaded conditions."""
    frames: list[pd.DataFrame] = []
    for condition, df in analyses.items():
        s = bad_happy_summary(df, window_s=window_s, variables=variables, scope=scope, cluster_s=cluster_s)
        if s.empty:
            continue
        s.insert(0, "Condition", condition)
        frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
