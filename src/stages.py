from __future__ import annotations

import numpy as np
import pandas as pd


# Laboratory protocol: grade changes by 1% every 60 s, 0 -> 6 -> 0% (13 stages, 13 min).
STAGE_DURATION_S = 60.0
DEFAULT_PEAK_GRADE_PERCENT = 6.0
DEFAULT_GRADE_STEP_PERCENT = 1.0
STAGE_GRADES_PERCENT = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
    5.0, 4.0, 3.0, 2.0, 1.0, 0.0,
]
EXPECTED_PROTOCOL_DURATION_S = STAGE_DURATION_S * len(STAGE_GRADES_PERCENT)


def protocol_grades(peak_grade_percent: float = DEFAULT_PEAK_GRADE_PERCENT, grade_step_percent: float = DEFAULT_GRADE_STEP_PERCENT) -> list[float]:
    """Return 0.0 -> peak -> 0.0 in exact protocol grade steps, with one peak stage."""
    peak = float(peak_grade_percent)
    step = float(grade_step_percent)
    if step <= 0:
        raise ValueError("Protocol grade step must be greater than zero.")
    n_steps = peak / step
    if peak <= 0 or abs(n_steps - round(n_steps)) > 1e-9:
        raise ValueError("Protocol peak grade must be an exact multiple of the grade step.")
    up = [i * step for i in range(int(round(n_steps)) + 1)]
    return up + up[-2::-1]


def format_elapsed_hms(seconds: float) -> str:
    """Format elapsed seconds as H:MM:SS, rounded to the nearest second."""
    if pd.isna(seconds):
        return ""
    total = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _smooth_fit_grade(raw_grade: pd.Series) -> pd.Series:
    """Lightly smooth FIT grade while preserving laboratory plateaus."""
    numeric = pd.to_numeric(raw_grade, errors="coerce").astype(float)
    # Median removes one-sample spikes; short mean reduces small head-unit jitter.
    median = numeric.rolling(window=7, center=True, min_periods=1).median()
    return median.rolling(window=5, center=True, min_periods=1).mean()


def _calibrate_fit_grade_to_protocol(smoothed: pd.Series, peak_grade_percent: float = DEFAULT_PEAK_GRADE_PERCENT) -> pd.Series:
    """Map the recorded grade range onto the known 0-peak laboratory range.

    Wahoo/Garmin grade can be attenuated or lagged. Because this laboratory
    protocol is known to run from 0.0% through its peak grade, a robust affine rescaling
    is more useful than treating a recorded 4.6% as the literal trainer setting.
    """
    valid = pd.to_numeric(smoothed, errors="coerce").dropna()
    if len(valid) < 10:
        return pd.Series(np.nan, index=smoothed.index, dtype=float)

    low = float(valid.quantile(0.01))
    high = float(valid.quantile(0.99))
    if not np.isfinite(low) or not np.isfinite(high) or high - low < 1.0:
        return pd.Series(np.nan, index=smoothed.index, dtype=float)

    peak = float(peak_grade_percent)
    calibrated = (pd.to_numeric(smoothed, errors="coerce") - low) * (peak / (high - low))
    return calibrated.clip(lower=0.0, upper=peak)


def _stage_starts_from_durations(durations: list[float]) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.asarray(durations, dtype=float))[:-1]])


def _assign_from_durations(elapsed: pd.Series, durations: list[float], grades: list[float] | None = None) -> tuple[pd.Series, pd.Series]:
    """Assign stage number/grade from an arbitrary stage-duration schedule."""
    elapsed_num = pd.to_numeric(elapsed, errors="coerce")
    grade_sequence = list(STAGE_GRADES_PERCENT if grades is None else grades)
    starts = _stage_starts_from_durations(durations)
    ends = np.cumsum(np.asarray(durations, dtype=float))

    numbers = pd.Series(pd.NA, index=elapsed.index, dtype="Int64")
    grade_values = pd.Series(np.nan, index=elapsed.index, dtype=float)

    values = elapsed_num.to_numpy(dtype=float)
    valid = np.isfinite(values) & (values >= 0) & (values < ends[-1])
    if valid.any():
        idx = np.searchsorted(ends, values[valid], side="right")
        idx = np.clip(idx, 0, len(grade_sequence) - 1)
        valid_rows = elapsed.index[valid]
        numbers.loc[valid_rows] = (idx + 1).astype(int)
        grade_values.loc[valid_rows] = np.asarray(grade_sequence, dtype=float)[idx]
    return numbers, grade_values


def _candidate_score(
    elapsed: pd.Series,
    calibrated_grade: pd.Series,
    durations: list[float],
    grades: list[float] | None = None,
    transition_exclusion_s: float = 5.0,
) -> float:
    """Score how well one duration schedule matches the calibrated FIT-grade trace."""
    stage_number, expected = _assign_from_durations(elapsed, durations, grades=grades)
    x = pd.to_numeric(elapsed, errors="coerce").to_numpy(dtype=float)
    observed = pd.to_numeric(calibrated_grade, errors="coerce").to_numpy(dtype=float)
    target = pd.to_numeric(expected, errors="coerce").to_numpy(dtype=float)

    starts = _stage_starts_from_durations(durations)[1:]
    transition_ok = np.ones(len(x), dtype=bool)
    for boundary in starts:
        transition_ok &= np.abs(x - boundary) > transition_exclusion_s

    mask = np.isfinite(x) & np.isfinite(observed) & np.isfinite(target) & transition_ok
    if mask.sum() < 100:
        mask = np.isfinite(x) & np.isfinite(observed) & np.isfinite(target)
    if mask.sum() < 20:
        return float("inf")

    error = np.abs(observed[mask] - target[mask])
    # Huber-like cap so a few transition/lag samples cannot dominate the score.
    return float(np.mean(np.minimum(error, 1.5) ** 2))


def _refine_stage_boundaries(
    t_rel: np.ndarray,
    calibrated: np.ndarray,
    grades: list[float],
    stage_duration_s: float,
    lag_s: float = 0.0,
    search_s: float = 12.0,
    window_s: float = 22.0,
    resolution_s: float = 0.5,
) -> tuple[list[float], list[bool]]:
    """Locate each real grade change near its nominal time using the FIT grade trace.

    The operator changes the grade by hand, so changes can come a few seconds early
    or late. For every nominal boundary a step between the known previous and next
    protocol grade is fitted (least squares) to the calibrated FIT grade within
    +/- ``search_s`` of the nominal time. If the trace shows no clear step, the
    nominal time is kept. ``lag_s`` is subtracted from every detected time to
    correct a known recording delay in the grade channel.
    Returns boundary times (relative to protocol start) and a refined flag per boundary.
    """
    t = np.asarray(t_rel, dtype=float)
    y = np.asarray(calibrated, dtype=float)
    boundaries: list[float] = []
    refined: list[bool] = []
    previous = 0.0
    for k in range(1, len(grades)):
        nominal = stage_duration_s * k
        g0, g1 = float(grades[k - 1]), float(grades[k])
        jump = g1 - g0
        found = nominal
        ok = False
        win = np.isfinite(t) & np.isfinite(y) & (np.abs(t - nominal) <= window_s)
        before = np.isfinite(t) & np.isfinite(y) & (t >= nominal - 15) & (t <= nominal - 4)
        after = np.isfinite(t) & np.isfinite(y) & (t >= nominal + 4) & (t <= nominal + 15)
        if win.sum() >= 20 and before.sum() >= 4 and after.sum() >= 4:
            observed_jump = float(np.median(y[after]) - np.median(y[before]))
            if observed_jump * np.sign(jump) >= 0.4 * abs(jump):
                tw, yw = t[win], y[win]
                candidates = np.arange(nominal - search_s, nominal + search_s + 1e-9, resolution_s)
                costs = np.array([
                    np.sum((yw - np.where(tw < b, g0, g1)) ** 2) + 1e-9 * abs(b - nominal)
                    for b in candidates
                ])
                found = float(candidates[int(np.argmin(costs))]) - float(lag_s)
                ok = True
        found = max(found, previous + 0.5 * stage_duration_s)  # keep boundaries ordered
        boundaries.append(found)
        refined.append(ok)
        previous = found
    return boundaries, refined


def detect_protocol_schedule(
    elapsed: pd.Series,
    fit_grade: pd.Series | None,
    peak_grade_percent: float = DEFAULT_PEAK_GRADE_PERCENT,
    grade_step_percent: float = DEFAULT_GRADE_STEP_PERCENT,
    stage_duration_s: float = STAGE_DURATION_S,
    allow_extended_stage: bool = False,
    start_offset_s: float = 0.0,
    refine_boundaries: bool = False,
    grade_lag_s: float = 0.0,
    auto_grade_lag: bool = False,
) -> dict:
    """Build the stage schedule (and optionally detect one extended stage).

    The protocol grade sequence is fixed in the selected grade increments and
    every stage lasts ``stage_duration_s`` (60 s for the current protocol).
    Seconds recorded after the last stage ends are NOT assigned to any stage.

    Extended-stage detection is OFF by default because the current protocol has
    no extra blocks (files may simply run a few seconds long). When enabled
    (``allow_extended_stage=True``) and the file duration is close to one extra
    stage-length block, the FIT-grade trace is used to decide which stage was
    extended. More than one extra block falls back to the standard schedule.
    """
    stage_duration_s = float(stage_duration_s)
    if stage_duration_s <= 0:
        raise ValueError("Stage duration must be greater than zero.")
    elapsed_num = pd.to_numeric(elapsed, errors="coerce")
    valid_elapsed = elapsed_num.dropna()
    grades = protocol_grades(peak_grade_percent, grade_step_percent)
    expected_duration = stage_duration_s * len(grades)
    base_durations = [stage_duration_s] * len(grades)

    result = {
        "durations": base_durations,
        "extra_blocks": 0,
        "extended_stage": None,
        "detection_mode": f"fixed {stage_duration_s:g}-second protocol",
        "confidence": "N/A",
        "boundary_shifts_s": [],
        "raw_boundary_shifts_s": [],
        "boundaries_refined": 0,
        "grade_lag_s_used": float(grade_lag_s),
        "grade_lag_auto": bool(auto_grade_lag),
        "grade_lag_mad_s": np.nan,
        "score": np.nan,
        "second_score": np.nan,
        "fit_grade_smoothed": pd.Series(np.nan, index=elapsed.index, dtype=float),
        "fit_grade_calibrated": pd.Series(np.nan, index=elapsed.index, dtype=float),
        "fit_grade_snapped": pd.Series(np.nan, index=elapsed.index, dtype=float),
    }
    if valid_elapsed.empty:
        return result

    observed_duration = float(valid_elapsed.max() - valid_elapsed.min())
    extra_estimate = int(round((observed_duration - expected_duration) / stage_duration_s))
    expected_with_extra = expected_duration + extra_estimate * stage_duration_s

    # Only call something an extra protocol block when total duration is close
    # to an integer number of stage-length blocks. A 12-s tolerance handles
    # recording start/stop offsets without misclassifying ordinary extra time.
    if extra_estimate < 0 or abs(observed_duration - expected_with_extra) > 12.0:
        extra_estimate = 0
    if not allow_extended_stage:
        extra_estimate = 0

    if fit_grade is None:
        return result

    raw = pd.to_numeric(fit_grade, errors="coerce")
    smoothed = _smooth_fit_grade(raw)
    calibrated = _calibrate_fit_grade_to_protocol(smoothed, peak_grade_percent=peak_grade_percent)
    step = float(grade_step_percent)
    snapped = (calibrated / step).round() * step
    snapped = snapped.clip(lower=0.0, upper=float(peak_grade_percent))
    result["fit_grade_smoothed"] = smoothed
    result["fit_grade_calibrated"] = calibrated
    result["fit_grade_snapped"] = snapped

    if calibrated.notna().sum() < 100:
        return result

    if extra_estimate == 0:
        result["detection_mode"] = "FIT-calibrated fixed protocol"
        result["confidence"] = "High"
        if refine_boundaries:
            t_rel = (elapsed_num - float(start_offset_s)).to_numpy(dtype=float)

            # First locate the response in the recorded FIT grade channel without
            # applying any delay correction. In automatic mode, the median offset
            # of the successfully refined transitions is treated as the systematic
            # recording delay for this file. Transition-to-transition deviations
            # from that median are preserved.
            raw_bounds, flags = _refine_stage_boundaries(
                t_rel, calibrated.to_numpy(dtype=float), grades, stage_duration_s, lag_s=0.0
            )
            raw_shifts = [
                float(b - stage_duration_s * (i + 1))
                for i, b in enumerate(raw_bounds)
            ]
            result["raw_boundary_shifts_s"] = raw_shifts

            lag_used = float(grade_lag_s)
            lag_mad = np.nan
            if auto_grade_lag:
                valid_shifts = np.asarray(
                    [shift for shift, ok in zip(raw_shifts, flags) if ok and np.isfinite(shift)],
                    dtype=float,
                )
                if valid_shifts.size >= 3:
                    median_shift = float(np.median(valid_shifts))
                    lag_mad = float(np.median(np.abs(valid_shifts - median_shift)))
                    lag_used = float(np.clip(median_shift, 0.0, 15.0))
                else:
                    lag_used = 0.0

            bounds = []
            previous = 0.0
            for i, (raw_b, ok) in enumerate(zip(raw_bounds, flags)):
                nominal = stage_duration_s * (i + 1)
                if ok:
                    corrected = float(raw_b) - lag_used
                else:
                    corrected = float(nominal)
                corrected = max(corrected, previous + 0.5 * stage_duration_s)
                bounds.append(corrected)
                previous = corrected

            edges = np.concatenate([[0.0], bounds])
            durations = list(np.diff(edges)) + [stage_duration_s]
            result["durations"] = [float(d) for d in durations]
            result["boundary_shifts_s"] = [
                float(b - stage_duration_s * (i + 1))
                for i, b in enumerate(bounds)
            ]
            result["grade_lag_s_used"] = float(lag_used)
            result["grade_lag_mad_s"] = float(lag_mad) if np.isfinite(lag_mad) else np.nan
            result["boundaries_refined"] = int(sum(flags))
            n_ok = int(sum(flags))
            if n_ok > 0:
                if auto_grade_lag:
                    result["detection_mode"] = "FIT-grade-aligned stage boundaries (auto lag corrected)"
                else:
                    result["detection_mode"] = "FIT-grade-aligned stage boundaries"
            result["confidence"] = "High" if n_ok == len(flags) else ("Medium" if n_ok >= len(flags) // 2 else "Low")
        return result

    if extra_estimate != 1:
        # We deliberately avoid guessing when multiple extra blocks exist.
        result["extra_blocks"] = extra_estimate
        result["detection_mode"] = "fixed protocol; multiple extra blocks need review"
        result["confidence"] = "Low"
        return result

    candidates: list[tuple[float, int, list[float]]] = []
    for stage_idx in range(len(grades)):
        durations = base_durations.copy()
        durations[stage_idx] += stage_duration_s
        score = _candidate_score(elapsed_num, calibrated, durations, grades=grades)
        candidates.append((score, stage_idx + 1, durations))

    candidates.sort(key=lambda item: item[0])
    best_score, best_stage, best_durations = candidates[0]
    second_score = candidates[1][0] if len(candidates) > 1 else np.nan

    if not np.isfinite(best_score):
        return result

    if np.isfinite(second_score) and second_score > 0:
        margin = (second_score - best_score) / second_score
    else:
        margin = 0.0

    if margin >= 0.15:
        confidence = "High"
    elif margin >= 0.05:
        confidence = "Medium"
    else:
        confidence = "Low"

    result.update(
        {
            "durations": best_durations,
            "extra_blocks": 1,
            "extended_stage": int(best_stage),
            "detection_mode": "FIT-assisted protocol detection",
            "confidence": confidence,
            "score": float(best_score),
            "second_score": float(second_score),
        }
    )
    return result


def add_stage_columns(
    df: pd.DataFrame,
    peak_grade_percent: float = DEFAULT_PEAK_GRADE_PERCENT,
    grade_step_percent: float = DEFAULT_GRADE_STEP_PERCENT,
    stage_duration_s: float = STAGE_DURATION_S,
    allow_extended_stage: bool = False,
    start_offset_s: float = 0.0,
    refine_boundaries: bool = False,
    grade_lag_s: float = 0.0,
    auto_grade_lag: bool = False,
) -> pd.DataFrame:
    """Add laboratory protocol stages (default: 13 x 60 s, 0 -> 6 -> 0%).

    The target grade sequence is always constrained to exact selected increments:
    0.0, step, ... peak, then back down. Raw FIT grade is never used as the final
    protocol grade; it is smoothed, calibrated to the known 0-peak range and
    snapped to the grade step for transparency.

    ``start_offset_s`` is the recording time before stage 1 begins (for example 1 s of
    pre-roll). With ``refine_boundaries`` each real grade change is located from the
    FIT grade trace (operators change grade by hand, so it can be a few seconds early or
    late); otherwise stages follow the fixed ``stage_duration_s`` clock. Samples before
    the start or after the final stage get no stage (``outside_protocol_window`` is True).
    """
    out = df.copy()
    if "elapsed_time_s" not in out.columns:
        return out

    elapsed = pd.to_numeric(out["elapsed_time_s"], errors="coerce")
    out["elapsed_time"] = elapsed.map(format_elapsed_hms)

    raw_fit_grade = pd.to_numeric(out["grade"], errors="coerce") if "grade" in out.columns else None
    detection = detect_protocol_schedule(
        elapsed, raw_fit_grade, peak_grade_percent=peak_grade_percent, grade_step_percent=grade_step_percent,
        stage_duration_s=stage_duration_s, allow_extended_stage=allow_extended_stage,
        start_offset_s=start_offset_s, refine_boundaries=refine_boundaries, grade_lag_s=grade_lag_s,
        auto_grade_lag=auto_grade_lag,
    )

    grades = protocol_grades(peak_grade_percent, grade_step_percent)
    stage_number, stage_grade = _assign_from_durations(
        elapsed - float(start_offset_s), detection["durations"], grades=grades
    )
    out["stage_number"] = stage_number
    out["stage_grade_percent"] = stage_grade
    out["grade_percent"] = stage_grade

    if raw_fit_grade is not None:
        out["grade_raw_percent"] = raw_fit_grade
    else:
        out["grade_raw_percent"] = np.nan
    out["fit_grade_smoothed_percent"] = detection["fit_grade_smoothed"]
    out["fit_grade_calibrated_percent"] = detection["fit_grade_calibrated"]
    out["fit_grade_snapped_percent"] = detection["fit_grade_snapped"]

    out["grade_source"] = detection["detection_mode"]
    out["stage_detection_confidence"] = detection["confidence"]
    out["extended_stage_number"] = detection["extended_stage"] if detection["extended_stage"] is not None else pd.NA
    out["extended_stage"] = (
        out["stage_number"].eq(int(detection["extended_stage"]))
        if detection["extended_stage"] is not None
        else False
    )
    out["protocol_extra_blocks"] = int(detection["extra_blocks"])
    out["protocol_stage_duration_s"] = float(stage_duration_s)
    protocol_end_s = float(start_offset_s) + float(np.sum(detection["durations"]))
    out["protocol_start_offset_s"] = float(start_offset_s)
    out["protocol_expected_duration_s"] = float(np.sum(detection["durations"]))
    out["outside_protocol_window"] = elapsed.notna() & ((elapsed < float(start_offset_s)) | (elapsed >= protocol_end_s))
    shifts = [0.0] + list(detection["boundary_shifts_s"]) if detection["boundary_shifts_s"] else [0.0] * len(grades)
    shift_by_stage = pd.Series(shifts, index=range(1, len(shifts) + 1), dtype=float)
    out["stage_boundary_shift_s"] = pd.to_numeric(out["stage_number"], errors="coerce").map(shift_by_stage)
    out["protocol_boundaries_refined"] = int(detection["boundaries_refined"])
    out["protocol_grade_lag_s_used"] = float(detection.get("grade_lag_s_used", grade_lag_s))
    out["protocol_grade_lag_auto"] = bool(detection.get("grade_lag_auto", auto_grade_lag))
    out["protocol_grade_lag_mad_s"] = float(detection["grade_lag_mad_s"]) if np.isfinite(detection.get("grade_lag_mad_s", np.nan)) else np.nan
    out["protocol_boundary_max_abs_shift_s"] = float(np.max(np.abs(detection["boundary_shifts_s"]))) if detection["boundary_shifts_s"] else 0.0
    out["protocol_peak_grade_percent"] = float(peak_grade_percent)
    out["protocol_grade_step_percent"] = float(grade_step_percent)

    peak_stage = int(np.argmax(np.asarray(grades, dtype=float))) + 1
    phase = pd.Series(pd.NA, index=out.index, dtype="string")
    phase.loc[out["stage_number"].notna() & out["stage_number"].le(peak_stage)] = "Increasing"
    phase.loc[out["stage_number"].notna() & out["stage_number"].gt(peak_stage)] = "Decreasing"
    out["grade_phase"] = phase

    out["stage_label"] = out.apply(
        lambda row: (
            f"{int(row['stage_number'])} / {row['stage_grade_percent']:.1f}%"
            if pd.notna(row["stage_number"]) and pd.notna(row["stage_grade_percent"])
            else ""
        ),
        axis=1,
    )

    previous_stage = out["stage_number"].shift(1)
    stage_change = out["stage_number"].notna() & (
        previous_stage.isna() | out["stage_number"].ne(previous_stage)
    )
    out["stage_change"] = stage_change
    out["stage_marker"] = np.where(stage_change, "STAGE CHANGE", "")

    return out


# Backward-compatible name used by the calculation layer.
def add_grade_and_stage_columns(
    df: pd.DataFrame,
    peak_grade_percent: float = DEFAULT_PEAK_GRADE_PERCENT,
    grade_step_percent: float = DEFAULT_GRADE_STEP_PERCENT,
    stage_duration_s: float = STAGE_DURATION_S,
    allow_extended_stage: bool = False,
    start_offset_s: float = 0.0,
    refine_boundaries: bool = False,
    grade_lag_s: float = 0.0,
    auto_grade_lag: bool = False,
) -> pd.DataFrame:
    return add_stage_columns(
        df,
        peak_grade_percent=peak_grade_percent,
        grade_step_percent=grade_step_percent,
        stage_duration_s=stage_duration_s,
        allow_extended_stage=allow_extended_stage,
        start_offset_s=start_offset_s,
        refine_boundaries=refine_boundaries,
        grade_lag_s=grade_lag_s,
        auto_grade_lag=auto_grade_lag,
    )
