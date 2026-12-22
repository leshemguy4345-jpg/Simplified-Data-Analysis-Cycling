from __future__ import annotations

import numpy as np
import pandas as pd

from src.stages import add_grade_and_stage_columns, DEFAULT_GRADE_STEP_PERCENT, DEFAULT_PEAK_GRADE_PERCENT, STAGE_DURATION_S
from src.shifts import add_gear_shift_columns, detect_stable_gear_states
from src.invariants import add_candidate_invariant_columns
from src.gearing import match_nearest_gears, match_stateful_gears, normalize_teeth


# Reference radius for a 2075.3 mm wheel. It is no longer a hidden constant: unless a
# radius is passed explicitly, the radius is derived from the entered wheel
# circumference (r = C / 2*pi), so the number typed in the app is the number used.
GEAR_RATIO_WHEEL_RADIUS_M = 0.3303


def wheel_radius_from_circumference_m(wheel_circumference_mm: float) -> float:
    return float(wheel_circumference_mm) / 1000.0 / (2.0 * np.pi)


DERIVED_COLUMNS = [
    "speed_kmh",
    "pedaling_frequency_hz",
    "crank_angular_velocity_rad_s",
    "crank_torque_Nm",
    "torque_impulse_Nm_s",
    "work_per_revolution_J",
    "pedal_force_impulse_per_rev_N_s",
    "phase_cadence_ratio",
    "relative_cadence_error_phase",
    "local_cadence_ratio",
    "local_relative_cadence_error",
    "cadence_rate_5s_rpm_per_s",
    "cadence_log_rate_5s_percent_per_s",
    "accumulated_abs_cadence_error_s",
    "normalized_torque_ratio",
    "normalized_torque_impulse_ratio",
    "effective_tangential_force_N",
    "pedal_path_velocity_m_s",
    "cyclic_velocity_m_s2",
    "calculated_gear_ratio",
    "matched_gear_ratio",
    "estimated_gear_ratio",
    "matched_chainring_teeth",
    "matched_cassette_teeth",
]


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric series or an all-NaN series if the column is absent."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def choose_speed_m_s(df: pd.DataFrame) -> pd.Series:
    """Prefer enhanced_speed, then fill gaps with speed."""
    enhanced = _numeric_series(df, "enhanced_speed")
    base = _numeric_series(df, "speed")
    return enhanced.combine_first(base)


def add_derived_variables(
    df: pd.DataFrame,
    crank_length_mm: float,
    wheel_circumference_mm: float,
    chainring_teeth: list[int] | tuple[int, ...] | None = None,
    cassette_teeth: list[int] | tuple[int, ...] | None = None,
    gear_ratio_wheel_radius_m: float | None = None,
    protocol_peak_grade_percent: float = DEFAULT_PEAK_GRADE_PERCENT,
    protocol_grade_step_percent: float = DEFAULT_GRADE_STEP_PERCENT,
    protocol_stage_duration_s: float = STAGE_DURATION_S,
    protocol_start_offset_s: float = 0.0,
    protocol_refine_boundaries: bool = False,
    protocol_grade_lag_s: float = 0.0,
    protocol_auto_grade_lag: bool = False,
) -> pd.DataFrame:
    """Add cycling mechanical variables to FIT record data.

    Definitions
    -----------
    pedaling frequency, f = cadence / 60
    crank angular velocity, omega = 2*pi*f
    crank torque, tau = power / omega
    torque impulse, J_tau = tau / pedaling frequency
    effective tangential force, Ft = tau / crank length
    pedal path velocity, vp = omega * crank length
    cyclic velocity (Martin definition), CV = vp * f
    calculated gear ratio = 60 * speed / (2*pi*wheel_radius*cadence)
                          where wheel_radius = wheel_circumference / (2*pi) unless
                          gear_ratio_wheel_radius_m is given explicitly
                          = speed / (2*pi*wheel_radius*f)
    matched gear ratio = nearest physically available chainring/cassette ratio,
                         when drivetrain tooth counts are supplied

    Zero/invalid cadence is treated as undefined for variables that divide by
    pedaling frequency or angular velocity. Coasting samples therefore remain
    NaN rather than producing infinities.
    """
    if crank_length_mm <= 0:
        raise ValueError("Crank length must be greater than zero.")
    if wheel_circumference_mm <= 0:
        raise ValueError("Wheel circumference must be greater than zero.")
    if gear_ratio_wheel_radius_m is None:
        gear_ratio_wheel_radius_m = wheel_radius_from_circumference_m(wheel_circumference_mm)
    if gear_ratio_wheel_radius_m <= 0:
        raise ValueError("Gear-ratio wheel radius must be greater than zero.")

    out = df.copy()
    crank_length_m = crank_length_mm / 1000.0

    cadence_rpm = _numeric_series(out, "cadence")
    power_w = _numeric_series(out, "power")
    speed_m_s = choose_speed_m_s(out)

    # Keep a canonical speed column regardless of whether FIT used speed or enhanced_speed.
    out["speed_m_s"] = speed_m_s
    out["speed_kmh"] = speed_m_s * 3.6

    f_hz = cadence_rpm / 60.0
    omega = 2.0 * np.pi * f_hz

    valid_pedaling = f_hz > 0
    safe_f = f_hz.where(valid_pedaling)
    safe_omega = omega.where(valid_pedaling)

    out["pedaling_frequency_hz"] = f_hz
    out["crank_angular_velocity_rad_s"] = omega
    out["crank_torque_Nm"] = power_w / safe_omega
    # User-specified torque impulse: mean crank torque divided by pedaling frequency.
    # Units are N*m*s because Hz = 1/s.
    out["torque_impulse_Nm_s"] = out["crank_torque_Nm"] / safe_f
    out["effective_tangential_force_N"] = out["crank_torque_Nm"] / crank_length_m
    out["pedal_path_velocity_m_s"] = omega * crank_length_m
    out["cyclic_velocity_m_s2"] = out["pedal_path_velocity_m_s"] * f_hz
    # User-specified laboratory definition: G = 60*v / (2*pi*r_wheel*cadence).
    # Written with pedaling frequency f = cadence/60, this is v / (2*pi*r_wheel*f).
    raw_gear_ratio = speed_m_s / (2.0 * np.pi * float(gear_ratio_wheel_radius_m) * safe_f)
    out["calculated_gear_ratio"] = raw_gear_ratio

    if chainring_teeth is not None and cassette_teeth is not None:
        # Canonical gear numbering used throughout the app:
        # front Gear 1 = smallest chainring; rear Gear 1 = largest sprocket.
        chainrings = sorted(normalize_teeth(chainring_teeth, "Chainring"))
        cassette = sorted(normalize_teeth(cassette_teeth, "Cassette"), reverse=True)
        matches = match_nearest_gears(raw_gear_ratio, chainrings, cassette)
        for column in matches.columns:
            out[column] = matches[column]
        # Keep the historic column name as the user-facing, corrected ratio.
        out["estimated_gear_ratio"] = out["matched_gear_ratio"]
        out["chainring_count"] = len(chainrings)
        out["cassette_gear_count"] = len(cassette)
        out["chainring_teeth_config"] = "/".join(str(x) for x in chainrings)
        out["cassette_teeth_config"] = "/".join(str(x) for x in cassette)
    else:
        # Backward-compatible behavior for calls that do not supply a drivetrain.
        out["matched_gear_ratio"] = np.nan
        out["estimated_gear_ratio"] = raw_gear_ratio

    # Activity metadata, repeated in CSV for reproducibility.
    out["crank_length_mm"] = float(crank_length_mm)
    out["wheel_circumference_mm"] = float(wheel_circumference_mm)
    out["gear_ratio_wheel_radius_m"] = float(gear_ratio_wheel_radius_m)

    if "timestamp" in out.columns:
        timestamps = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
        out["timestamp"] = timestamps
        first_valid = timestamps.dropna()
        if not first_valid.empty:
            t0 = first_valid.iloc[0]
            out["elapsed_time_s"] = (timestamps - t0).dt.total_seconds()
        else:
            out["elapsed_time_s"] = np.nan

    out = add_grade_and_stage_columns(
        out,
        peak_grade_percent=protocol_peak_grade_percent,
        grade_step_percent=protocol_grade_step_percent,
        stage_duration_s=protocol_stage_duration_s,
        start_offset_s=protocol_start_offset_s,
        refine_boundaries=protocol_refine_boundaries,
        grade_lag_s=protocol_grade_lag_s,
        auto_grade_lag=protocol_auto_grade_lag,
    )

    # Once protocol phase/grade are known, rematch the drivetrain as a sequence
    # rather than treating each sample independently.  This prevents ambiguous
    # near-equivalent ratios from making the inferred front chainring jump back
    # and forth unrealistically.  Calls without stage metadata keep the original
    # nearest-ratio behavior for backwards compatibility.
    if (
        chainring_teeth is not None
        and cassette_teeth is not None
        and "grade_phase" in out.columns
        and "stage_grade_percent" in out.columns
    ):
        stateful_matches = match_stateful_gears(
            raw_gear_ratio,
            chainrings,
            cassette,
            grade_phase=out["grade_phase"],
            stage_grade_percent=out["stage_grade_percent"],
        )
        for column in stateful_matches.columns:
            out[column] = stateful_matches[column]
        out["estimated_gear_ratio"] = out["matched_gear_ratio"]

    # Establish a robust gear state before calculating local baselines. This
    # prevents one-sample ratio chatter from repeatedly resetting the local
    # cadence/torque reference used by the invariant analysis.
    if "matched_gear_ratio" in out.columns and "matched_gear_label" in out.columns:
        stable_gears = detect_stable_gear_states(out)
        for column in stable_gears.columns:
            out[column] = stable_gears[column]

    out = add_candidate_invariant_columns(out)
    out = add_gear_shift_columns(out)

    return out
