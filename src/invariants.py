from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


LOCAL_BASELINE_WINDOW_S = 10.0
CADENCE_SLOPE_WINDOW_S = 5.0
HYSTERESIS_HALF_BAND = 0.05
MIN_BASELINE_SAMPLES = 3


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _valid_positive(series: pd.Series) -> pd.Series:
    return series.where(series > 0)


def _contiguous_gear_segment_ids(gears: pd.Series) -> pd.Series:
    """Return an integer id for each contiguous valid matched-gear period.

    Missing gears are assigned NA so local baselines do not bridge coasting or
    other periods where the inferred gear is unavailable.
    """
    g = gears.astype("string")
    ids = pd.Series(pd.NA, index=g.index, dtype="Int64")
    current_id = -1
    previous = pd.NA
    for idx, value in g.items():
        if pd.isna(value):
            previous = pd.NA
            continue
        if pd.isna(previous) or value != previous:
            current_id += 1
        ids.loc[idx] = current_id
        previous = value
    return ids


def _trailing_median_within_segments(
    times: pd.Series,
    values: pd.Series,
    segment_ids: pd.Series,
    window_s: float = LOCAL_BASELINE_WINDOW_S,
    min_samples: int = MIN_BASELINE_SAMPLES,
) -> pd.Series:
    """Causal trailing median using prior samples in the same gear segment.

    The current sample is excluded. This operationalizes a "local reference"
    as the recent stable-gear behavior immediately preceding the current point.
    It is robust to irregular FIT timestamps.
    """
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    t_all = pd.to_numeric(times, errors="coerce")
    v_all = pd.to_numeric(values, errors="coerce")

    for seg in segment_ids.dropna().unique():
        mask = segment_ids.eq(seg)
        idxs = list(segment_ids.index[mask])
        history: deque[tuple[float, float]] = deque()
        for idx in idxs:
            t = t_all.loc[idx]
            v = v_all.loc[idx]
            if not np.isfinite(t):
                continue
            cutoff = float(t) - float(window_s)
            while history and history[0][0] < cutoff:
                history.popleft()
            vals = [x[1] for x in history if np.isfinite(x[1]) and x[1] > 0]
            if len(vals) >= min_samples:
                result.loc[idx] = float(np.median(vals))
            if np.isfinite(v) and v > 0:
                history.append((float(t), float(v)))
    return result


def _time_lag_value(
    times: pd.Series,
    values: pd.Series,
    lag_s: float,
) -> pd.Series:
    """Interpolate the value at t-lag_s using actual elapsed FIT timestamps."""
    t = pd.to_numeric(times, errors="coerce").to_numpy(dtype=float)
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(t), np.nan, dtype=float)

    good = np.isfinite(t) & np.isfinite(v) & (v > 0)
    if good.sum() < 2:
        return pd.Series(out, index=values.index, dtype="float64")

    samples = pd.DataFrame({"t": t[good], "v": v[good]})
    samples = samples.groupby("t", as_index=False)["v"].mean().sort_values("t")
    unique_t = samples["t"].to_numpy(dtype=float)
    unique_v = samples["v"].to_numpy(dtype=float)

    target = t - float(lag_s)
    valid_target = np.isfinite(target) & (target >= unique_t.min()) & (target <= unique_t.max())
    out[valid_target] = np.interp(target[valid_target], unique_t, unique_v)
    return pd.Series(out, index=values.index, dtype="float64")


def _cumulative_abs_error_within_segments(
    times: pd.Series,
    error: pd.Series,
    segment_ids: pd.Series,
    outside_band: float | None = None,
) -> pd.Series:
    """Integrate cadence-error magnitude within each contiguous gear segment.

    Uses the trapezoidal rule and resets to zero at every inferred gear segment.
    The result has units of seconds because relative error is dimensionless.
    """
    result = pd.Series(np.nan, index=error.index, dtype="float64")
    t_all = pd.to_numeric(times, errors="coerce")
    e_all = pd.to_numeric(error, errors="coerce")

    for seg in segment_ids.dropna().unique():
        mask = segment_ids.eq(seg)
        idxs = list(segment_ids.index[mask])
        cumulative = 0.0
        prev_t: float | None = None
        prev_e: float | None = None
        for idx in idxs:
            t = t_all.loc[idx]
            e = e_all.loc[idx]
            if not np.isfinite(t):
                continue
            if np.isfinite(e):
                mag = abs(float(e))
                if outside_band is not None:
                    mag = max(mag - float(outside_band), 0.0)
                if prev_t is not None and prev_e is not None and float(t) >= prev_t:
                    cumulative += 0.5 * (prev_e + mag) * (float(t) - prev_t)
                result.loc[idx] = cumulative
                prev_t = float(t)
                prev_e = mag
            elif prev_t is not None:
                result.loc[idx] = cumulative
    return result


def add_candidate_invariant_columns(
    df: pd.DataFrame,
    local_baseline_window_s: float = LOCAL_BASELINE_WINDOW_S,
    cadence_slope_window_s: float = CADENCE_SLOPE_WINDOW_S,
    hysteresis_half_band: float = HYSTERESIS_HALF_BAND,
) -> pd.DataFrame:
    """Add candidate shift-control and normalization variables.

    Phase reference
    ---------------
    The increasing phase runs from the first stage through the protocol peak;
    stages after the peak are the decreasing phase. This adapts to either a 5.0%
    or 6.0% peak protocol. The phase reference cadence is
    the mean valid cadence within that phase.

    Local reference
    ---------------
    The local baseline is a causal median of the preceding `local_baseline_window_s`
    seconds in the same contiguous matched-gear period, excluding the current
    sample. This is intended to capture a moving preferred/set-point cadence
    while avoiding data from a different gear.
    """
    out = df.copy()
    cadence = _valid_positive(_numeric(out, "cadence"))
    power = _numeric(out, "power")
    torque = _numeric(out, "crank_torque_Nm")
    force = _numeric(out, "effective_tangential_force_N")
    torque_impulse = _numeric(out, "torque_impulse_Nm_s")
    pedaling_frequency = _valid_positive(_numeric(out, "pedaling_frequency_hz"))
    time_s = _numeric(out, "elapsed_time_s")

    # Absolute mechanical candidates.
    out["work_per_revolution_J"] = power / pedaling_frequency
    out["pedal_force_impulse_per_rev_N_s"] = force / pedaling_frequency
    # Alias clarifies that the existing torque impulse is per crank revolution.
    out["torque_impulse_per_rev_Nm_s"] = torque_impulse

    # Protocol phase and phase-average cadence reference. Prefer the phase
    # assigned by the stage layer so this also works when the protocol peak
    # changes (for example 5.0% vs 6.0%).
    if "grade_phase" in out.columns:
        phase = out["grade_phase"].astype("string")
    else:
        stage = _numeric(out, "stage_number")
        grade = _numeric(out, "stage_grade_percent")
        valid = pd.DataFrame({"stage": stage, "grade": grade}).dropna()
        phase = pd.Series(pd.NA, index=out.index, dtype="string")
        if not valid.empty:
            peak_stage = int(valid.loc[valid["grade"].idxmax(), "stage"])
            phase.loc[stage.le(peak_stage)] = "Increasing"
            phase.loc[stage.gt(peak_stage)] = "Decreasing"
        else:
            # Backwards-compatible fallback for older/direct dataframes that
            # contain stage numbers but not stage-grade metadata.
            phase.loc[stage.between(1, 11, inclusive="both")] = "Increasing"
            phase.loc[stage >= 12] = "Decreasing"
        out["grade_phase"] = phase

    phase_ref = pd.Series(np.nan, index=out.index, dtype="float64")
    for phase_name in ["Increasing", "Decreasing"]:
        mask = phase.eq(phase_name)
        ref = cadence.loc[mask].mean()
        if np.isfinite(ref) and ref > 0:
            phase_ref.loc[mask] = float(ref)
    out["phase_reference_cadence_rpm"] = phase_ref
    out["phase_cadence_ratio"] = cadence / phase_ref
    out["relative_cadence_error_phase"] = out["phase_cadence_ratio"] - 1.0
    out["relative_cadence_error_phase_percent"] = out["relative_cadence_error_phase"] * 100.0

    # Causal local reference within the current robust gear segment. Prefer
    # the debounced detector state when available; fall back to raw nearest-gear
    # matching for backwards compatibility in direct/unit-test calls.
    if "detected_gear_label" in out.columns and out["detected_gear_label"].notna().any():
        segments = _contiguous_gear_segment_ids(out["detected_gear_label"])
    elif "matched_gear_label" in out.columns:
        segments = _contiguous_gear_segment_ids(out["matched_gear_label"])
    else:
        segments = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["stable_gear_segment_id"] = segments

    local_cadence_ref = _trailing_median_within_segments(
        time_s, cadence, segments, window_s=local_baseline_window_s
    )
    local_torque_ref = _trailing_median_within_segments(
        time_s, torque.where(torque > 0), segments, window_s=local_baseline_window_s
    )
    local_impulse_ref = _trailing_median_within_segments(
        time_s, torque_impulse.where(torque_impulse > 0), segments, window_s=local_baseline_window_s
    )

    out["local_reference_cadence_rpm"] = local_cadence_ref
    out["local_cadence_ratio"] = cadence / local_cadence_ref
    out["local_relative_cadence_error"] = out["local_cadence_ratio"] - 1.0
    out["local_relative_cadence_error_percent"] = out["local_relative_cadence_error"] * 100.0

    out["local_reference_torque_Nm"] = local_torque_ref
    out["normalized_torque_ratio"] = torque / local_torque_ref
    out["local_reference_torque_impulse_Nm_s"] = local_impulse_ref
    out["normalized_torque_impulse_ratio"] = torque_impulse / local_impulse_ref

    # Five-second cadence change, time-aware for irregular FIT sampling.
    cadence_lag = _time_lag_value(time_s, cadence, cadence_slope_window_s)
    out["cadence_5s_ago_rpm"] = cadence_lag
    out["cadence_rate_5s_rpm_per_s"] = (cadence - cadence_lag) / float(cadence_slope_window_s)
    positive_pair = (cadence > 0) & (cadence_lag > 0)
    log_rate = pd.Series(np.nan, index=out.index, dtype="float64")
    log_rate.loc[positive_pair] = (
        np.log(cadence.loc[positive_pair]) - np.log(cadence_lag.loc[positive_pair])
    ) / float(cadence_slope_window_s)
    out["cadence_log_rate_5s_per_s"] = log_rate
    out["cadence_log_rate_5s_percent_per_s"] = log_rate * 100.0

    # Accumulated local cadence error resets whenever the inferred gear period changes.
    out["accumulated_abs_cadence_error_s"] = _cumulative_abs_error_within_segments(
        time_s, out["local_relative_cadence_error"], segments
    )
    out["accumulated_cadence_error_outside_5pct_s"] = _cumulative_abs_error_within_segments(
        time_s,
        out["local_relative_cadence_error"],
        segments,
        outside_band=hysteresis_half_band,
    )

    out["local_baseline_window_s"] = float(local_baseline_window_s)
    out["cadence_slope_window_s"] = float(cadence_slope_window_s)
    out["hysteresis_half_band_percent"] = float(hysteresis_half_band) * 100.0

    return out


def coefficient_of_variation_percent(values: pd.Series) -> float:
    """Sample CV (%) for positive-scale variables, or NaN when undefined."""
    x = pd.to_numeric(values, errors="coerce").dropna()
    if len(x) < 2:
        return np.nan
    mean = float(x.mean())
    if not np.isfinite(mean) or abs(mean) < 1e-12:
        return np.nan
    return float(x.std(ddof=1) / abs(mean) * 100.0)


def stage_mean_cv_summary(df: pd.DataFrame) -> pd.DataFrame:
    """CV across stage means for core cadence/mechanical candidates."""
    specs = [
        ("Cadence", "cadence", "rpm"),
        ("Crank torque", "crank_torque_Nm", "N*m"),
        ("Torque impulse / rev", "torque_impulse_Nm_s", "N*m*s"),
        ("Work / revolution", "work_per_revolution_J", "J"),
        ("Tangential force", "effective_tangential_force_N", "N"),
        ("Pedal path velocity", "pedal_path_velocity_m_s", "m/s"),
    ]
    rows: list[dict[str, object]] = []
    if "stage_number" not in df.columns:
        return pd.DataFrame(columns=["metric", "units", "n_stages", "stage_mean", "stage_mean_sd", "stage_mean_cv_percent"])

    for label, col, units in specs:
        if col not in df.columns:
            means = pd.Series(dtype=float)
        else:
            tmp = pd.DataFrame(
                {
                    "stage": pd.to_numeric(df["stage_number"], errors="coerce"),
                    "value": pd.to_numeric(df[col], errors="coerce"),
                }
            ).dropna()
            means = tmp.groupby("stage")["value"].mean() if not tmp.empty else pd.Series(dtype=float)
        rows.append(
            {
                "metric": label,
                "units": units,
                "n_stages": int(len(means)),
                "stage_mean": float(means.mean()) if len(means) else np.nan,
                "stage_mean_sd": float(means.std(ddof=1)) if len(means) >= 2 else np.nan,
                "stage_mean_cv_percent": coefficient_of_variation_percent(means),
            }
        )
    return pd.DataFrame(rows)
