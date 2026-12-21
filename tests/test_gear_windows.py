import numpy as np
import pandas as pd

from src.gear_windows import (
    bad_gear_windows,
    happy_gear_windows,
    bad_happy_summary,
    paired_gear_windows,
)


def _df():
    n = 25
    t = np.arange(n, dtype=float)
    df = pd.DataFrame({
        "elapsed_time_s": t,
        "stage_number": [1] * 10 + [2] * 10 + [3] * 5,
        "stage_grade_percent": [0.0] * 10 + [1.0] * 10 + [2.0] * 5,
        "gear_shift": [False] * n,
        "shift_time_s": [np.nan] * n,
        "gear_shift_direction": [pd.NA] * n,
        "gear_from": [pd.NA] * n,
        "gear_to": [pd.NA] * n,
        "cadence": 80 + t,
        "power": 150 + 2 * t,
        "crank_torque_Nm": 20 + 0.5 * t,
        "effective_tangential_force_N": 100 + t,
        "pedal_path_velocity_m_s": 1 + 0.01 * t,
        "cyclic_velocity_m_s2": 1.5 + 0.02 * t,
        "matched_gear_ratio": 2 + 0.01 * t,
        "calculated_gear_ratio": 2.1 + 0.01 * t,
        "speed_kmh": 30 + 0.2 * t,
    })
    df.loc[15, "gear_shift"] = True
    df.loc[15, "shift_time_s"] = 15.0
    df.loc[15, "gear_shift_direction"] = "Easier"
    df.loc[15, "gear_from"] = "41 x 20"
    df.loc[15, "gear_to"] = "41 x 21"
    return df


def test_bad_gear_window_uses_five_seconds_before_shift_and_excludes_shift_sample():
    out = bad_gear_windows(_df(), window_s=5.0)
    assert len(out) == 1
    # shift at 15 -> samples t=10,11,12,13,14 -> cadence 90..94 -> mean 92
    assert np.isclose(out.loc[0, "Cadence"], 92.0)
    assert out.loc[0, "Samples"] == 5


def test_happy_gear_windows_use_five_seconds_before_each_nominal_grade_change():
    out = happy_gear_windows(_df(), window_s=5.0)
    assert len(out) == 2
    # inferred 10 s stages -> nominal changes at 10 and 20
    assert out["Event time (s)"].tolist() == [10.0, 20.0]
    assert np.isclose(out.loc[0, "Cadence"], 87.0)
    assert out.loc[0, "Grade from (%)"] == 0.0
    assert out.loc[0, "Grade to (%)"] == 1.0


def test_summary_allows_different_sad_and_happy_event_counts():
    s = bad_happy_summary(_df(), window_s=5.0).set_index("Variable")
    assert np.isclose(s.loc["Cadence", "Sad gear mean"], 92.0)
    # Happy windows are t=5..9 (mean 87) and t=15..19 (mean 97), mean=92.
    assert np.isclose(s.loc["Cadence", "Happy gear mean"], 92.0)
    assert s.loc["Cadence", "Sad gear windows"] == 1
    assert s.loc["Cadence", "Happy gear windows"] == 2
    assert "Paired transitions" not in s.columns


def _phase_df():
    n = 50
    t = np.arange(n, dtype=float)
    stage = np.repeat([1, 2, 3, 4, 5], 10)
    grade = np.repeat([0.0, 1.0, 2.0, 1.0, 0.0], 10)
    phase = np.where(stage <= 3, "Increasing", "Decreasing")
    df = pd.DataFrame({
        "elapsed_time_s": t,
        "stage_number": stage,
        "stage_grade_percent": grade,
        "grade_phase": phase,
        "gear_shift": [False] * n,
        "shift_time_s": [np.nan] * n,
        "gear_shift_direction": [pd.NA] * n,
        "gear_from": [pd.NA] * n,
        "gear_to": [pd.NA] * n,
        "cadence": 80 + t,
        "power": 150 + 2 * t,
        "crank_torque_Nm": 20 + 0.5 * t,
        "effective_tangential_force_N": 100 + t,
        "pedal_path_velocity_m_s": 1 + 0.01 * t,
        "cyclic_velocity_m_s2": 1.5 + 0.02 * t,
        "matched_gear_ratio": 2 + 0.01 * t,
        "calculated_gear_ratio": 2.1 + 0.01 * t,
        "speed_kmh": 30 + 0.2 * t,
    })
    for idx, direction in [(15, "Easier"), (35, "Harder")]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = direction
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 21"
    return df


def test_sad_and_happy_windows_split_by_grade_phase_and_keep_whole_trial():
    df = _phase_df()
    sad_inc = bad_gear_windows(df, scope="Increasing")
    sad_dec = bad_gear_windows(df, scope="Decreasing")
    sad_all = bad_gear_windows(df, scope="Whole trial")
    assert len(sad_inc) == 1
    assert len(sad_dec) == 1
    assert len(sad_all) == 2
    assert sad_inc.iloc[0]["Phase"] == "Increasing"
    assert sad_dec.iloc[0]["Phase"] == "Decreasing"

    happy_inc = happy_gear_windows(df, scope="Increasing")
    happy_dec = happy_gear_windows(df, scope="Decreasing")
    happy_all = happy_gear_windows(df, scope="Whole trial")
    assert len(happy_inc) == 2
    assert len(happy_dec) == 2
    assert len(happy_all) == 4
    assert happy_inc["Phase"].eq("Increasing").all()
    assert happy_dec["Phase"].eq("Decreasing").all()


def test_phase_specific_summary_keeps_all_happy_and_all_sad_windows():
    df = _phase_df()
    inc = bad_happy_summary(df, scope="Increasing").set_index("Variable")
    dec = bad_happy_summary(df, scope="Decreasing").set_index("Variable")
    assert inc.loc["Cadence", "Sad gear windows"] == 1
    assert inc.loc["Cadence", "Happy gear windows"] == 2
    assert dec.loc["Cadence", "Sad gear windows"] == 1
    assert dec.loc["Cadence", "Happy gear windows"] == 2


def test_sample_level_membership_matches_same_five_second_windows():
    from src.gear_windows import gear_window_membership

    df = _df()
    out = gear_window_membership(df, window_s=5.0)
    assert out.loc[df["elapsed_time_s"].between(5, 9), "Happy gear window"].all()
    assert out.loc[df["elapsed_time_s"].between(10, 14), "Sad gear window"].all()
    assert not bool(out.loc[df["elapsed_time_s"].eq(10), "Happy gear window"].iloc[0])
    assert not bool(out.loc[df["elapsed_time_s"].eq(15), "Sad gear window"].iloc[0])
    assert out.loc[df["elapsed_time_s"].between(10, 14), "Gear window classification"].eq("Sad gear").all()


def test_happy_windows_use_fixed_protocol_clock_even_when_refined_stage_boundary_is_late():
    t = np.arange(0, 150, dtype=float)
    # Simulate refined stage assignment where the second transition was detected at 127 s.
    stage = np.where(t < 60, 1, np.where(t < 127, 2, 3))
    grade = np.where(stage == 1, 0.0, np.where(stage == 2, 1.0, 2.0))
    df = pd.DataFrame({
        "elapsed_time_s": t,
        "stage_number": stage,
        "stage_grade_percent": grade,
        "protocol_stage_duration_s": 60.0,
        "protocol_start_offset_s": 0.0,
        "protocol_peak_grade_percent": 2.0,
        "protocol_grade_step_percent": 1.0,
        "cadence": 80.0 + 0.1 * t,
    })
    out = happy_gear_windows(df, window_s=5.0, variables={"Cadence": ("cadence", "rpm")}, scope="Increasing")
    assert out["Event time (s)"].tolist() == [60.0, 120.0]
    assert out["Window start (s)"].tolist() == [55.0, 115.0]
    assert out["Window end (s)"].tolist() == [60.0, 120.0]
    # Crucially, the second Happy window is not 122-127.
    assert 127.0 not in out["Event time (s)"].tolist()


def _sixty_second_stage_df():
    t = np.arange(0, 180, dtype=float)
    stage = np.floor(t / 60).astype(int) + 1
    grade = stage.astype(float) - 1.0
    df = pd.DataFrame({
        "elapsed_time_s": t,
        "stage_number": stage,
        "stage_grade_percent": grade,
        "protocol_stage_duration_s": 60.0,
        "protocol_start_offset_s": 0.0,
        "protocol_peak_grade_percent": 2.0,
        "protocol_grade_step_percent": 1.0,
        "gear_shift": False,
        "shift_time_s": np.nan,
        "gear_shift_direction": pd.NA,
        "gear_from": pd.NA,
        "gear_to": pd.NA,
        "cadence": 90.0,
        "power": 190.0,
        "crank_torque_Nm": 20.0,
        "effective_tangential_force_N": 140.0,
        "pedal_path_velocity_m_s": 1.3,
        "cyclic_velocity_m_s2": 2.1,
        "matched_gear_ratio": 2.0,
        "calculated_gear_ratio": 2.0,
        "speed_kmh": 25.0,
    })
    return df


def test_multiple_sad_decisions_can_occur_in_same_stage_after_ten_second_cluster():
    df = _sixty_second_stage_df()
    # Stage 2 begins at 60 s. The first shift decision is at 74 s. An extra
    # corrective shift at 78 s is grouped with it. A new shift at 89 s is more
    # than 10 s after the first decision and must create a second Sad window.
    for idx in [74, 78, 89]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = "Easier"
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 21"
    out = bad_gear_windows(df, window_s=5.0, scope="Increasing", cluster_s=10.0)
    stage2 = out.loc[out["Stage"].eq(2)].reset_index(drop=True)
    assert stage2["Event time (s)"].tolist() == [74.0, 89.0]
    assert stage2["Decision in stage"].tolist() == [1, 2]
    assert stage2.loc[0, "Shifts in decision cluster"] == 2
    assert stage2.loc[0, "Additional shifts grouped"] == 1
    assert stage2.loc[1, "Shifts in decision cluster"] == 1


def test_decreasing_grade_uses_harder_shift_clusters_and_can_show_sad_cadence_above_happy():
    n = 100
    t = np.arange(n, dtype=float)
    stage = np.repeat([1, 2, 3, 4, 5], 20)
    grade = np.repeat([0.0, 1.0, 2.0, 1.0, 0.0], 20)
    cadence = np.full(n, 90.0)
    cadence[63:68] = 100.0
    cadence[83:88] = 102.0
    df = pd.DataFrame({
        "elapsed_time_s": t,
        "stage_number": stage,
        "stage_grade_percent": grade,
        "grade_phase": np.where(stage <= 3, "Increasing", "Decreasing"),
        "gear_shift": False,
        "shift_time_s": np.nan,
        "gear_shift_direction": pd.NA,
        "gear_from": pd.NA,
        "gear_to": pd.NA,
        "cadence": cadence,
        "power": 190.0,
        "crank_torque_Nm": 20.0,
        "effective_tangential_force_N": 140.0,
        "pedal_path_velocity_m_s": 1.3,
        "cyclic_velocity_m_s2": 2.1,
        "matched_gear_ratio": 2.0,
        "calculated_gear_ratio": 2.0,
        "speed_kmh": 25.0,
    })
    for idx, direction in [(64, "Easier"), (68, "Harder"), (72, "Harder"), (88, "Harder"), (92, "Harder")]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = direction
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 18"

    sad, happy = paired_gear_windows(df, scope="Decreasing")
    assert sad["Event time (s)"].tolist() == [68.0, 88.0]
    assert sad["Shift direction"].eq("Harder").all()
    assert happy["Event time (s)"].tolist() == [60.0, 80.0]

    summary = bad_happy_summary(df, scope="Decreasing").set_index("Variable")
    assert summary.loc["Cadence", "Sad gear windows"] == 2
    assert summary.loc["Cadence", "Happy gear windows"] == 2
    assert summary.loc["Cadence", "Sad gear mean"] > summary.loc["Cadence", "Happy gear mean"]
