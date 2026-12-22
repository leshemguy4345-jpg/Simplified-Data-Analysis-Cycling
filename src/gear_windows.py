from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


CORE_VARIABLES: dict[str, tuple[str, str]] = {
    "Power": ("power", "W"),
    "Cadence": ("cadence", "rpm"),
    "Crank torque": ("crank_torque_Nm", "N*m"),
    "Crank angular velocity": ("crank_angular_velocity_rad_s", "rad/s"),
    "Tangential pedal force": ("effective_tangential_force_N", "N"),
    "Pedal path velocity": ("pedal_path_velocity_m_s", "m/s"),
    "Cyclic velocity": ("cyclic_velocity_m_s2", "m/s^2"),
    "Matched gear ratio": ("matched_gear_ratio", "ratio"),
    "Calculated gear ratio": ("calculated_gear_ratio", "ratio"),
    "Speed": ("speed_kmh", "km/h"),
}

PHASE_SCOPES = ("Increasing", "Decreasing", "Whole trial")
DEFAULT_SAD_WINDOW_S = 3.0
DEFAULT_SAD_SEARCH_S = 7.0
DEFAULT_SHIFT_CLUSTER_S = 7.0
DEFAULT_HAPPY_WINDOW_S = 5.0


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _first_finite(df: pd.DataFrame, column: str, default: float) -> float:
    vals = _numeric(df, column).replace([np.inf, -np.inf], np.nan).dropna()
    return float(vals.iloc[0]) if len(vals) else float(default)


def _interval_means(
    df: pd.DataFrame,
    start_s: float,
    end_s: float,
    variables: Mapping[str, tuple[str, str]],
) -> tuple[dict[str, float], int]:
    """Mean values in [start_s, end_s), excluding the end sample."""
    t = _numeric(df, "elapsed_time_s")
    mask = t.ge(float(start_s)) & t.lt(float(end_s))
    subset = df.loc[mask]
    means: dict[str, float] = {}
    for label, (column, _units) in variables.items():
        vals = _numeric(subset, column).dropna()
        means[label] = float(vals.mean()) if len(vals) else np.nan
    return means, int(mask.sum())


def _window_means(
    df: pd.DataFrame,
    event_time_s: float,
    window_s: float,
    variables: Mapping[str, tuple[str, str]],
) -> tuple[dict[str, float], int]:
    """Mean values in [event_time-window_s, event_time), excluding the event sample."""
    return _interval_means(
        df,
        float(event_time_s) - float(window_s),
        float(event_time_s),
        variables,
    )


def _shift_clusters_by_gap(stage_shifts: pd.DataFrame, cluster_s: float) -> list[pd.DataFrame]:
    """Group shifts into fixed windows anchored to the first shift.

    A cluster begins at its first shift and includes every subsequent shift up to
    ``cluster_s`` seconds after that first shift. The window does not extend when
    another shift occurs inside the cluster. This matches the interpretation that
    rapid follow-up shifts are part of the same attempt to find a better gear,
    while a later shift more than ``cluster_s`` seconds after the first shift is a
    new decision.
    """
    if stage_shifts.empty:
        return []
    work = stage_shifts.sort_values("__event_time").reset_index(drop=True)
    if float(cluster_s) <= 0:
        return [work.iloc[[i]].copy() for i in range(len(work))]

    clusters: list[pd.DataFrame] = []
    i = 0
    while i < len(work):
        first_t = float(work.iloc[i]["__event_time"])
        end_t = first_t + float(cluster_s)
        j = i + 1
        while j < len(work) and float(work.iloc[j]["__event_time"]) < end_t:
            j += 1
        clusters.append(work.iloc[i:j].copy())
        i = j
    return clusters


def _extreme_cadence_subwindow(
    df: pd.DataFrame,
    event_time_s: float,
    stage_start_s: float,
    phase: str,
    window_s: float,
    search_s: float,
    previous_shift_time_s: float | None = None,
) -> tuple[float, float, float, int] | None:
    """Choose the cadence-extreme contiguous Sad window before a shift.

    Search the ``search_s`` seconds before the shift, constrained to the current
    protocol stage. During Increasing grade choose the ``window_s`` interval with
    the lowest mean cadence; during Decreasing grade choose the highest. Ties are
    resolved toward the later interval, closer to the actual shift decision.
    """
    if "elapsed_time_s" not in df.columns or "cadence" not in df.columns:
        return None

    event_time = float(event_time_s)
    window = float(window_s)
    search = float(search_s)
    search_start = max(float(stage_start_s), event_time - search)
    if previous_shift_time_s is not None and np.isfinite(previous_shift_time_s):
        search_start = max(search_start, float(previous_shift_time_s))
    latest_start = event_time - window
    if latest_start < search_start - 1e-9:
        return None

    t = _numeric(df, "elapsed_time_s")
    cadence = _numeric(df, "cadence")
    observed = t.loc[t.ge(search_start) & t.le(latest_start) & t.lt(event_time)].dropna().tolist()
    starts = sorted({float(search_start), float(latest_start), *[float(x) for x in observed]})

    candidates: list[tuple[float, float, float, int]] = []
    for start in starts:
        end = start + window
        if end > event_time + 1e-9:
            continue
        mask = t.ge(start) & t.lt(end) & t.ge(float(stage_start_s)) & t.lt(event_time)
        if previous_shift_time_s is not None and np.isfinite(previous_shift_time_s):
            mask &= t.gt(float(previous_shift_time_s))
        vals = cadence.loc[mask].dropna()
        if vals.empty:
            continue
        candidates.append((start, end, float(vals.mean()), int(mask.sum())))

    if not candidates:
        return None

    phase_text = str(phase)
    if phase_text == "Decreasing":
        return max(candidates, key=lambda x: (x[2], x[0]))
    return min(candidates, key=lambda x: (x[2], -x[0]))



def _trigger_cadence_subwindow(
    df: pd.DataFrame,
    sad_start_s: float,
    sad_end_s: float,
    phase: str,
) -> tuple[float, float, float, int] | None:
    """Return the most extreme contiguous 1-second cadence interval inside a Sad window.

    At 1 Hz FIT sampling this is the single lowest cadence sample during Increasing
    grade or the single highest cadence sample during Decreasing grade. The
    1-second interval formulation keeps the definition valid if the input is
    sampled more frequently than once per second.
    """
    if "elapsed_time_s" not in df.columns or "cadence" not in df.columns:
        return None

    start_bound = float(sad_start_s)
    end_bound = float(sad_end_s)
    if end_bound <= start_bound:
        return None

    t = _numeric(df, "elapsed_time_s")
    cadence = _numeric(df, "cadence")
    latest_start = end_bound - 1.0
    if latest_start < start_bound - 1e-9:
        return None

    observed = t.loc[t.ge(start_bound) & t.le(latest_start) & t.lt(end_bound)].dropna().tolist()
    starts = sorted({float(start_bound), float(latest_start), *[float(x) for x in observed]})
    candidates: list[tuple[float, float, float, int]] = []
    for start in starts:
        end = start + 1.0
        if end > end_bound + 1e-9:
            continue
        mask = t.ge(start) & t.lt(end) & t.ge(start_bound) & t.lt(end_bound)
        vals = cadence.loc[mask].dropna()
        if vals.empty:
            continue
        candidates.append((start, end, float(vals.mean()), int(mask.sum())))

    if not candidates:
        return None
    if str(phase) == "Decreasing":
        return max(candidates, key=lambda x: (x[2], x[0]))
    return min(candidates, key=lambda x: (x[2], -x[0]))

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

    # Use the timestamp of the visible shift row itself. This keeps clustering,
    # Sad-window selection, and raw-data highlighting aligned with the exact
    # sample the user sees marked as ``gear_shift`` in the table.
    shifts["__event_time"] = _numeric(shifts, "elapsed_time_s")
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
            & stage_shifts["__event_time"].lt(end_t)
        ].sort_values("__event_time").copy()
        clusters.append((first, grouped))
        i += 1
        while i < len(expected) and float(expected.iloc[i]["__event_time"]) < end_t:
            i += 1
    return clusters


def shift_decision_clusters(df: pd.DataFrame, cluster_s: float = DEFAULT_SHIFT_CLUSTER_S) -> pd.DataFrame:
    """Return generic first-shift clusters using the configured decision window."""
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
            shifts["__event_time"].ge(start_t) & shifts["__event_time"].lt(end_t)
        ]
        first["__cluster_shift_count"] = int(len(group))
        first["__cluster_end_time"] = float(group["__event_time"].max())
        first["__suppressed_shifts"] = int(max(0, len(group) - 1))
        rows.append(first)
        i += 1
        while i < len(shifts) and float(shifts.iloc[i]["__event_time"]) < end_t:
            i += 1
    return pd.DataFrame(rows).reset_index(drop=True)


def bad_gear_windows(
    df: pd.DataFrame,
    window_s: float = DEFAULT_SAD_WINDOW_S,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = DEFAULT_SHIFT_CLUSTER_S,
    search_s: float = DEFAULT_SAD_SEARCH_S,
) -> pd.DataFrame:
    """Return cadence-extreme Sad windows for distinct shift decisions.

    A Sad decision is the first shift in a fixed ``cluster_s``-second gear-search cluster.
    A follow-up shift strictly less than ``cluster_s`` seconds after the first
    shift is treated as the same attempt to find a better gear and does not
    create an additional Sad event. The cluster is anchored to the first shift
    and is not extended by later shifts. The first shift
    must be in the physiologically expected direction: Easier while grade is
    increasing, Harder while grade is decreasing.

    For an isolated qualifying shift, search up to ``search_s`` seconds before
    the shift without crossing a previous shift and select the contiguous
    ``window_s`` interval with the most extreme mean cadence: lowest during
    Increasing grade, highest during Decreasing grade. For a shift cluster, search
    only the 3 seconds before the first shift and select the most extreme
    contiguous 1-second cadence interval. All reported variables are averaged
    over the selected Sad interval. Trigger cadence is the most extreme 1-second
    cadence inside that selected interval.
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
        phase = str(transition["Phase"])

        stage_shifts = shifts.loc[
            shifts["__event_time"].ge(stage_start)
            & shifts["__event_time"].lt(stage_end)
        ].sort_values("__event_time").copy()
        if stage_shifts.empty or "gear_shift_direction" not in stage_shifts.columns:
            continue

        decision_number = 0
        for cluster_number, cluster in enumerate(
            _shift_clusters_by_gap(stage_shifts, cluster_s),
            start=1,
        ):
            first = cluster.iloc[0]
            first_direction = str(first.get("gear_shift_direction", ""))
            if first_direction != expected:
                continue

            event_time = float(first["__event_time"])
            prior = shifts.loc[shifts["__event_time"].lt(event_time), "__event_time"]
            previous_shift_time = float(prior.max()) if len(prior) else None

            # Isolated decisions use the most extreme 3 s mean cadence found
            # anywhere in the prior 7 s. If a follow-up shift occurs less than
            # 7 s after the first shift, the decision is treated as a rapid
            # gear-search cluster: search only the prior 3 s and select the
            # most extreme contiguous 1 s cadence interval.
            is_cluster = len(cluster) > 1
            selected_window_s = 1.0 if is_cluster else float(window_s)
            selected_search_s = 3.0 if is_cluster else float(search_s)
            selected = _extreme_cadence_subwindow(
                df,
                event_time_s=event_time,
                stage_start_s=stage_start,
                phase=phase,
                window_s=selected_window_s,
                search_s=selected_search_s,
                previous_shift_time_s=previous_shift_time,
            )
            if selected is None:
                continue
            selected_start, selected_end, cadence_score, _cadence_samples = selected
            trigger = _trigger_cadence_subwindow(df, selected_start, selected_end, phase)
            trigger_start = trigger[0] if trigger is not None else np.nan
            trigger_end = trigger[1] if trigger is not None else np.nan
            trigger_cadence = trigger[2] if trigger is not None else np.nan
            trigger_samples = trigger[3] if trigger is not None else 0
            means, n_samples = _interval_means(
                df, selected_start, selected_end, variables
            )
            decision_number += 1
            row: dict[str, object] = {
                "Event": "Sad gear",
                "Phase": phase,
                "Event time (s)": event_time,
                "Search window start (s)": max(
                    stage_start,
                    event_time - float(selected_search_s),
                    float(previous_shift_time) if previous_shift_time is not None else -np.inf,
                ),
                "Search window end (s)": event_time,
                "Window start (s)": float(selected_start),
                "Window end (s)": float(selected_end),
                "Sad window duration (s)": float(selected_window_s),
                "Sad window type": "Shift cluster" if is_cluster else "Isolated shift",
                "Samples": n_samples,
                "Trigger window start (s)": float(trigger_start) if np.isfinite(trigger_start) else np.nan,
                "Trigger window end (s)": float(trigger_end) if np.isfinite(trigger_end) else np.nan,
                "Trigger samples": int(trigger_samples),
                "Trigger cadence (rpm)": float(trigger_cadence) if np.isfinite(trigger_cadence) else np.nan,
                "Previous shift time (s)": float(previous_shift_time) if previous_shift_time is not None else np.nan,
                "Decision in stage": int(decision_number),
                "Shift cluster in stage": int(cluster_number),
                "Shifts in cluster": int(len(cluster)),
                "Additional shifts grouped": int(max(0, len(cluster) - 1)),
                "Cluster end time (s)": float(cluster["__event_time"].max()),
                "Expected shift direction": expected,
                "Shift direction": first.get("gear_shift_direction", pd.NA),
                "Gear from": first.get("gear_from", pd.NA),
                "Gear to": first.get("gear_to", pd.NA),
                "Stage": stage,
                "Grade from (%)": float(transition["Previous grade (%)"]),
                "Grade to (%)": float(transition["Grade (%)"]),
                "Grade (%)": float(transition["Grade (%)"]),
                "Transition": transition["Transition"],
                "Stage start (s)": stage_start,
                "Stage end (s)": stage_end,
                "Sad cadence criterion": (
                    (
                        "Lowest 1 s cadence within prior 3 s because a follow-up shift occurred <7 s later"
                        if phase == "Increasing"
                        else "Highest 1 s cadence within prior 3 s because a follow-up shift occurred <7 s later"
                    )
                    if is_cluster
                    else (
                        "Lowest 3 s mean cadence within up to prior 7 s"
                        if phase == "Increasing"
                        else "Highest 3 s mean cadence within up to prior 7 s"
                    )
                ),
                "Selected cadence mean (rpm)": float(cadence_score),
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
    window_s: float = DEFAULT_HAPPY_WINDOW_S,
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


def _resolved_window_lengths(
    window_s: float | None,
    sad_window_s: float,
    happy_window_s: float,
) -> tuple[float, float]:
    """Resolve separate Sad/Happy lengths while preserving the old shared-window API."""
    if window_s is not None:
        return float(window_s), float(window_s)
    return float(sad_window_s), float(happy_window_s)


def paired_gear_windows(
    df: pd.DataFrame,
    window_s: float | None = None,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = DEFAULT_SHIFT_CLUSTER_S,
    sad_window_s: float = DEFAULT_SAD_WINDOW_S,
    happy_window_s: float = DEFAULT_HAPPY_WINDOW_S,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all Sad shift windows and scheduled Happy steady-state windows.

    Sad and Happy intentionally use different default lengths. An isolated Sad
    decision selects the cadence-extreme 3 s interval within up to the 7 s before
    the shift. A rapid shift cluster (<7 s to a follow-up shift) instead selects
    the most extreme 1 s cadence within the 3 s before the first shift. Happy uses
    5 s before each scheduled stage boundary.
    ``window_s`` is retained as a backward-compatible override that sets both
    analysis lengths to the same value.
    """
    variables = CORE_VARIABLES if variables is None else variables
    sad_len, happy_len = _resolved_window_lengths(window_s, sad_window_s, happy_window_s)
    sad = bad_gear_windows(df, window_s=sad_len, variables=variables, scope=scope, cluster_s=cluster_s)
    happy = happy_gear_windows(df, window_s=happy_len, variables=variables, scope=scope)
    return sad.reset_index(drop=True), happy.reset_index(drop=True)


def bad_happy_summary(
    df: pd.DataFrame,
    window_s: float | None = None,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = DEFAULT_SHIFT_CLUSTER_S,
    sad_window_s: float = DEFAULT_SAD_WINDOW_S,
    happy_window_s: float = DEFAULT_HAPPY_WINDOW_S,
) -> pd.DataFrame:
    """Summary across cadence-selected Sad windows and 5 s Happy windows."""
    variables = CORE_VARIABLES if variables is None else variables
    sad, happy = paired_gear_windows(
        df,
        window_s=window_s,
        variables=variables,
        scope=scope,
        cluster_s=cluster_s,
        sad_window_s=sad_window_s,
        happy_window_s=happy_window_s,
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
    window_s: float | None = None,
    cluster_s: float = DEFAULT_SHIFT_CLUSTER_S,
    scope: str | None = None,
    sad_window_s: float = DEFAULT_SAD_WINDOW_S,
    happy_window_s: float = DEFAULT_HAPPY_WINDOW_S,
) -> pd.DataFrame:
    """Return sample membership for the exact Sad and Happy analysis windows."""
    out = pd.DataFrame(index=df.index)
    out["Sad gear window"] = False
    out["Sad trigger cadence"] = False
    out["Happy gear window"] = False

    if "elapsed_time_s" not in df.columns:
        out["Gear window classification"] = ""
        return out

    elapsed = _numeric(df, "elapsed_time_s")
    sad_events, happy_events = paired_gear_windows(
        df,
        window_s=window_s,
        variables={},
        scope=scope,
        cluster_s=cluster_s,
        sad_window_s=sad_window_s,
        happy_window_s=happy_window_s,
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

    if not sad_events.empty:
        trigger_mask = pd.Series(False, index=df.index)
        for _, event in sad_events.iterrows():
            start = pd.to_numeric(pd.Series([event.get("Trigger window start (s)")]), errors="coerce").iloc[0]
            end = pd.to_numeric(pd.Series([event.get("Trigger window end (s)")]), errors="coerce").iloc[0]
            if np.isfinite(start) and np.isfinite(end):
                trigger_mask |= elapsed.ge(float(start)) & elapsed.lt(float(end))
        out["Sad trigger cadence"] = trigger_mask.fillna(False).astype(bool)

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
    window_s: float | None = None,
    variables: Mapping[str, tuple[str, str]] | None = None,
    scope: str | None = None,
    cluster_s: float = DEFAULT_SHIFT_CLUSTER_S,
    sad_window_s: float = DEFAULT_SAD_WINDOW_S,
    happy_window_s: float = DEFAULT_HAPPY_WINDOW_S,
) -> pd.DataFrame:
    """Long Sad/Happy summary table for multiple uploaded conditions."""
    frames: list[pd.DataFrame] = []
    for condition, df in analyses.items():
        summary = bad_happy_summary(
            df,
            window_s=window_s,
            variables=variables,
            scope=scope,
            cluster_s=cluster_s,
            sad_window_s=sad_window_s,
            happy_window_s=happy_window_s,
        )
        if summary.empty:
            continue
        summary.insert(0, "Condition", condition)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
