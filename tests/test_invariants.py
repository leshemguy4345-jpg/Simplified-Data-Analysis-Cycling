import math

import numpy as np
import pandas as pd

from src.invariants import add_candidate_invariant_columns, stage_mean_cv_summary
from src.shifts import add_gear_shift_columns, gear_shift_events, pre_shift_metric_summary


def _base_df(n=20):
    t = np.arange(float(n))
    cadence = np.linspace(80.0, 90.0, n)
    torque = np.linspace(20.0, 30.0, n)
    f = cadence / 60.0
    return pd.DataFrame(
        {
            "elapsed_time_s": t,
            "cadence": cadence,
            "power": torque * 2 * math.pi * f,
            "pedaling_frequency_hz": f,
            "crank_torque_Nm": torque,
            "torque_impulse_Nm_s": torque / f,
            "effective_tangential_force_N": torque / 0.175,
            "pedal_path_velocity_m_s": 2 * math.pi * f * 0.175,
            "cyclic_velocity_m_s2": 2 * math.pi * 0.175 * f * f,
            "stage_number": [1] * 10 + [12] * 10,
            "matched_gear_label": ["50 × 20"] * n,
            "matched_gear_ratio": [2.5] * n,
        }
    )


def test_work_and_force_impulse_per_revolution():
    df = _base_df(20)
    out = add_candidate_invariant_columns(df)
    i = 8
    expected_work = df.loc[i, "power"] / df.loc[i, "pedaling_frequency_hz"]
    expected_force_impulse = df.loc[i, "effective_tangential_force_N"] / df.loc[i, "pedaling_frequency_hz"]
    assert math.isclose(out.loc[i, "work_per_revolution_J"], expected_work, rel_tol=1e-12)
    assert math.isclose(out.loc[i, "work_per_revolution_J"], 2 * math.pi * df.loc[i, "crank_torque_Nm"], rel_tol=1e-12)
    assert math.isclose(out.loc[i, "pedal_force_impulse_per_rev_N_s"], expected_force_impulse, rel_tol=1e-12)


def test_phase_relative_cadence_error_uses_phase_average():
    df = _base_df(20)
    out = add_candidate_invariant_columns(df)
    inc_mean = df.loc[:9, "cadence"].mean()
    dec_mean = df.loc[10:, "cadence"].mean()
    assert math.isclose(out.loc[0, "phase_reference_cadence_rpm"], inc_mean)
    assert math.isclose(out.loc[15, "phase_reference_cadence_rpm"], dec_mean)
    expected = (df.loc[0, "cadence"] - inc_mean) / inc_mean
    assert math.isclose(out.loc[0, "relative_cadence_error_phase"], expected)
    assert math.isclose(out.loc[0, "phase_cadence_ratio"], 1 + expected)


def test_local_reference_is_prior_10s_median_and_excludes_current():
    df = _base_df(20)
    out = add_candidate_invariant_columns(df, local_baseline_window_s=10.0)
    # At t=10, the preceding window contains t=0..9, all in the same gear.
    expected = float(np.median(df.loc[0:9, "cadence"]))
    assert math.isclose(out.loc[10, "local_reference_cadence_rpm"], expected)
    assert math.isclose(out.loc[10, "local_cadence_ratio"], df.loc[10, "cadence"] / expected)


def test_cadence_rate_uses_five_second_lag():
    df = _base_df(20)
    # Make cadence exactly +2 rpm each second for an easy slope.
    df["cadence"] = 70.0 + 2.0 * df["elapsed_time_s"]
    df["pedaling_frequency_hz"] = df["cadence"] / 60.0
    out = add_candidate_invariant_columns(df, cadence_slope_window_s=5.0)
    assert math.isclose(out.loc[10, "cadence_5s_ago_rpm"], 80.0)
    assert math.isclose(out.loc[10, "cadence_rate_5s_rpm_per_s"], 2.0)
    expected_log = (math.log(90.0) - math.log(80.0)) / 5.0 * 100.0
    assert math.isclose(out.loc[10, "cadence_log_rate_5s_percent_per_s"], expected_log)


def test_accumulated_error_resets_when_gear_segment_changes():
    df = _base_df(20)
    df.loc[10:, "matched_gear_label"] = "50 × 18"
    df.loc[10:, "matched_gear_ratio"] = 50 / 18
    out = add_candidate_invariant_columns(df)
    # New gear segment has no prior local baseline yet, so accumulated error starts fresh.
    assert pd.isna(out.loc[10, "accumulated_abs_cadence_error_s"])
    # Later in the new segment, after enough baseline samples, the accumulator is defined and nonnegative.
    assert out.loc[15, "accumulated_abs_cadence_error_s"] >= 0


def test_normalized_torque_uses_prior_local_median():
    df = _base_df(20)
    out = add_candidate_invariant_columns(df)
    expected_ref = float(np.median(df.loc[0:9, "crank_torque_Nm"]))
    assert math.isclose(out.loc[10, "local_reference_torque_Nm"], expected_ref)
    assert math.isclose(out.loc[10, "normalized_torque_ratio"], df.loc[10, "crank_torque_Nm"] / expected_ref)


def test_new_candidates_are_copied_to_pre_shift_sample():
    df = _base_df(20)
    df.loc[12:, "matched_gear_label"] = "50 × 18"
    df.loc[12:, "matched_gear_ratio"] = 50 / 18
    out = add_candidate_invariant_columns(df)
    shifted = add_gear_shift_columns(out)
    events = gear_shift_events(shifted)
    assert len(events) == 1
    event = events.iloc[0]
    assert math.isclose(event["cadence_before_shift_rpm"], out.loc[11, "cadence"])
    assert math.isclose(event["work_per_revolution_before_shift_J"], out.loc[11, "work_per_revolution_J"])
    assert math.isclose(event["local_cadence_ratio_before_shift"], out.loc[11, "local_cadence_ratio"])
    assert math.isclose(event["normalized_torque_before_shift_ratio"], out.loc[11, "normalized_torque_ratio"])


def test_pre_shift_summary_includes_relative_and_normalized_candidates():
    events = pd.DataFrame(
        {
            "local_cadence_ratio_before_shift": [0.95, 0.96, 0.94],
            "relative_cadence_error_phase_before_shift_percent": [-4.0, -5.0, -4.5],
            "normalized_torque_before_shift_ratio": [1.08, 1.10, 1.09],
        }
    )
    summary = pre_shift_metric_summary(events).set_index("metric")
    assert math.isclose(summary.loc["Local cadence ratio", "mean"], 0.95)
    assert math.isclose(summary.loc["Relative cadence error (phase)", "mean"], -4.5)
    assert math.isclose(summary.loc["Normalized torque", "mean"], 1.09)


def test_stage_mean_cv_summary_uses_stage_means():
    df = pd.DataFrame(
        {
            "stage_number": [1, 1, 2, 2, 3, 3],
            "cadence": [80, 80, 90, 90, 100, 100],
            "crank_torque_Nm": [20, 20, 22, 22, 24, 24],
            "torque_impulse_Nm_s": [15, 15, 16, 16, 17, 17],
            "work_per_revolution_J": [100, 100, 110, 110, 120, 120],
            "effective_tangential_force_N": [120, 120, 130, 130, 140, 140],
            "pedal_path_velocity_m_s": [1.0, 1.0, 1.1, 1.1, 1.2, 1.2],
        }
    )
    summary = stage_mean_cv_summary(df).set_index("metric")
    expected = pd.Series([80.0, 90.0, 100.0]).std(ddof=1) / 90.0 * 100.0
    assert math.isclose(summary.loc["Cadence", "stage_mean_cv_percent"], expected)
