import numpy as np
import pandas as pd

from src.gear_windows import (
    bad_gear_windows,
    happy_gear_windows,
    bad_happy_summary,
    paired_gear_windows,
    gear_window_membership,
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


def test_sad_gear_selects_lowest_three_second_cadence_window_within_prior_seven_seconds():
    df = _df()
    # Before the shift at 15 s, make the middle 3 s the lowest cadence interval.
    df.loc[df["elapsed_time_s"].between(10, 14), "cadence"] = [90.0, 85.0, 84.0, 86.0, 88.0]
    out = bad_gear_windows(df)
    assert len(out) == 1
    # Candidate 3 s means are 86.33 (10-13), 85.0 (11-14), 86.0 (12-15).
    assert np.isclose(out.loc[0, "Cadence"], 85.0)
    assert out.loc[0, "Samples"] == 3
    # The 7 s lookback is clipped at the start of the current grade stage (10 s).
    assert out.loc[0, "Search window start (s)"] == 10.0
    assert out.loc[0, "Window start (s)"] == 11.0
    assert out.loc[0, "Window end (s)"] == 14.0
    assert out.loc[0, "Trigger cadence (rpm)"] == 84.0
    assert out.loc[0, "Trigger window start (s)"] == 12.0
    assert out.loc[0, "Trigger window end (s)"] == 13.0


def test_happy_gear_windows_use_five_seconds_before_each_nominal_grade_change():
    out = happy_gear_windows(_df(), window_s=5.0)
    assert len(out) == 2
    # inferred 10 s stages -> nominal changes at 10 and 20
    assert out["Event time (s)"].tolist() == [10.0, 20.0]
    assert np.isclose(out.loc[0, "Cadence"], 87.0)
    assert out.loc[0, "Grade from (%)"] == 0.0
    assert out.loc[0, "Grade to (%)"] == 1.0


def test_summary_allows_different_sad_and_happy_event_counts():
    s = bad_happy_summary(_df()).set_index("Variable")
    assert np.isclose(s.loc["Cadence", "Sad gear mean"], 91.0)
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


def test_sample_level_membership_uses_three_second_sad_and_five_second_happy_windows():
    from src.gear_windows import gear_window_membership

    df = _df()
    out = gear_window_membership(df)
    assert out.loc[df["elapsed_time_s"].between(5, 9), "Happy gear window"].all()
    # The stage starts at 10 s, so the 7 s lookback is clipped to 10-15.
    assert out.loc[df["elapsed_time_s"].between(10, 12), "Sad gear window"].all()
    assert not bool(out.loc[df["elapsed_time_s"].eq(13), "Sad gear window"].iloc[0])
    assert not bool(out.loc[df["elapsed_time_s"].eq(15), "Sad gear window"].iloc[0])
    assert out.loc[df["elapsed_time_s"].between(10, 12), "Gear window classification"].eq("Sad gear").all()
    assert bool(out.loc[df["elapsed_time_s"].eq(10), "Sad trigger cadence"].iloc[0])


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


def test_shifts_less_than_seven_seconds_are_one_sad_cluster_but_later_shift_is_new_decision():
    df = _sixty_second_stage_df()
    for idx in [74, 78, 89]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = "Easier"
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 21"
    out = bad_gear_windows(df, scope="Increasing")
    stage2 = out.loc[out["Stage"].eq(2)].reset_index(drop=True)
    # 78 s is only 4 s after 74 s, so it is grouped with the first shift.
    assert stage2["Event time (s)"].tolist() == [74.0, 89.0]
    # Clustered decision: search prior 3 s and select one cadence second.
    assert stage2["Window start (s)"].tolist() == [73.0, 86.0]
    assert stage2["Window end (s)"].tolist() == [74.0, 89.0]
    assert stage2["Sad window duration (s)"].tolist() == [1.0, 3.0]
    assert stage2["Sad window type"].tolist() == ["Shift cluster", "Isolated shift"]
    assert stage2["Shifts in cluster"].tolist() == [2, 1]
    assert stage2["Additional shifts grouped"].tolist() == [1, 0]


def test_decreasing_grade_uses_every_harder_shift_and_can_show_sad_cadence_above_happy():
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
    for idx, direction in [(68, "Harder"), (72, "Harder"), (88, "Harder"), (92, "Harder")]:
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


def test_decreasing_sad_selects_highest_three_second_cadence_window_within_prior_seven_seconds():
    df = _sixty_second_stage_df()
    # Stage 3 is not decreasing in this synthetic protocol, so create a compact 0-1-0 protocol.
    df["protocol_peak_grade_percent"] = 1.0
    df["stage_grade_percent"] = np.where(df["elapsed_time_s"] < 60, 0.0, np.where(df["elapsed_time_s"] < 120, 1.0, 0.0))
    idx = 130
    df.loc[idx, "gear_shift"] = True
    df.loc[idx, "shift_time_s"] = float(idx)
    df.loc[idx, "gear_shift_direction"] = "Harder"
    df.loc[idx, "gear_from"] = "41 x 21"
    df.loc[idx, "gear_to"] = "41 x 20"
    # Search window 123-130. Highest 3 s mean is 126-129: (96+100+99)/3.
    df.loc[df["elapsed_time_s"].between(125, 129), "cadence"] = [90.0, 96.0, 100.0, 99.0, 91.0]
    out = bad_gear_windows(df, scope="Decreasing")
    assert out["Event time (s)"].tolist() == [130.0]
    assert out.loc[0, "Window start (s)"] == 126.0
    assert out.loc[0, "Window end (s)"] == 129.0
    assert np.isclose(out.loc[0, "Cadence"], (96.0 + 100.0 + 99.0) / 3.0)


def test_cluster_is_anchored_to_first_shift_not_extended_by_followups():
    df = _sixty_second_stage_df()
    # 78 s is inside the <7 s cluster started at 74 s. 82 s is 8 s after the
    # first shift, so it starts a new decision even though it is only 4 s after 78 s.
    for idx in [74, 78, 82]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = "Easier"
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 21"
    out = bad_gear_windows(df, scope="Increasing")
    stage2 = out.loc[out["Stage"].eq(2)].reset_index(drop=True)
    assert stage2["Event time (s)"].tolist() == [74.0, 82.0]
    assert stage2["Shifts in cluster"].tolist() == [2, 1]


def test_sad_window_uses_displayed_shift_sample_and_can_be_earlier_within_prior_seven_seconds():
    df = _sixty_second_stage_df()
    # Visible shift row is 74 s, while shift_time_s deliberately disagrees.
    df.loc[74, "gear_shift"] = True
    df.loc[74, "shift_time_s"] = 75.5
    df.loc[74, "gear_shift_direction"] = "Easier"
    df.loc[74, "gear_from"] = "41 x 20"
    df.loc[74, "gear_to"] = "41 x 21"

    # Search window is 67-74 s. The lowest 3 s mean is 70-73, not the final 71-74.
    df.loc[df["elapsed_time_s"].between(69, 73), "cadence"] = [90.0, 80.0, 81.0, 82.0, 95.0]
    out = bad_gear_windows(df, scope="Increasing")
    event = out.loc[out["Stage"].eq(2)].iloc[0]
    assert event["Event time (s)"] == 74.0
    assert event["Search window start (s)"] == 67.0
    assert event["Search window end (s)"] == 74.0
    assert event["Window start (s)"] == 70.0
    assert event["Window end (s)"] == 73.0

    membership = gear_window_membership(df, scope="Increasing")
    sad_times = df.loc[membership["Sad gear window"], "elapsed_time_s"].tolist()
    assert 74.0 not in sad_times
    assert {70.0, 71.0, 72.0}.issubset(set(sad_times))


def test_sad_search_does_not_cross_previous_shift_and_trigger_is_inside_selected_window():
    df = _sixty_second_stage_df()
    # Previous shift at 70 s is a separate decision because the next qualifying
    # shift occurs exactly 7 s later; only gaps strictly less than 7 s cluster.
    for idx in [70, 77]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = "Easier"
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 21"

    # Make cadence before the previous shift very low. The 77 s Sad search must
    # not reach back across the 70 s shift and select those samples.
    df.loc[df["elapsed_time_s"].between(66, 69), "cadence"] = [70.0, 69.0, 68.0, 67.0]
    df.loc[df["elapsed_time_s"].between(71, 76), "cadence"] = [90.0, 86.0, 84.0, 85.0, 88.0, 89.0]

    out = bad_gear_windows(df, scope="Increasing")
    stage2 = out.loc[out["Stage"].eq(2)].reset_index(drop=True)
    assert stage2["Event time (s)"].tolist() == [70.0, 77.0]
    second = stage2.iloc[1]
    assert second["Previous shift time (s)"] == 70.0
    assert second["Search window start (s)"] == 70.0
    assert second["Window start (s)"] >= 71.0
    assert second["Trigger window start (s)"] >= second["Window start (s)"]
    assert second["Trigger window end (s)"] <= second["Window end (s)"]
    assert second["Trigger cadence (rpm)"] == 84.0


def test_cluster_uses_lowest_one_second_within_three_seconds_before_first_shift():
    df = _sixty_second_stage_df()
    for idx in [74, 79]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = "Easier"
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 21"

    # Only 71, 72, 73 s are searched for the clustered decision.
    df.loc[df["elapsed_time_s"].between(71, 73), "cadence"] = [88.0, 79.0, 84.0]
    out = bad_gear_windows(df, scope="Increasing")
    event = out.loc[out["Stage"].eq(2)].iloc[0]
    assert event["Shifts in cluster"] == 2
    assert event["Search window start (s)"] == 71.0
    assert event["Window start (s)"] == 72.0
    assert event["Window end (s)"] == 73.0
    assert event["Sad window duration (s)"] == 1.0
    assert event["Cadence"] == 79.0
    assert event["Trigger cadence (rpm)"] == 79.0


def test_decreasing_trigger_cadence_is_highest_one_second_inside_selected_three_second_window():
    df = _sixty_second_stage_df()
    df["protocol_peak_grade_percent"] = 1.0
    df["stage_grade_percent"] = np.where(df["elapsed_time_s"] < 60, 0.0, np.where(df["elapsed_time_s"] < 120, 1.0, 0.0))
    idx = 130
    df.loc[idx, "gear_shift"] = True
    df.loc[idx, "shift_time_s"] = float(idx)
    df.loc[idx, "gear_shift_direction"] = "Harder"
    df.loc[idx, "gear_from"] = "41 x 21"
    df.loc[idx, "gear_to"] = "41 x 20"
    df.loc[df["elapsed_time_s"].between(124, 129), "cadence"] = [91.0, 93.0, 96.0, 100.0, 99.0, 92.0]

    out = bad_gear_windows(df, scope="Decreasing")
    event = out.iloc[0]
    assert event["Window start (s)"] == 126.0
    assert event["Window end (s)"] == 129.0
    assert event["Trigger cadence (rpm)"] == 100.0
    assert event["Trigger window start (s)"] == 127.0
    assert event["Trigger window end (s)"] == 128.0
