import numpy as np
import pandas as pd

from src.gear_windows import bad_gear_windows, happy_gear_windows, bad_happy_summary, paired_gear_windows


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


def test_happy_gear_windows_use_five_seconds_before_each_grade_change():
    out = happy_gear_windows(_df(), window_s=5.0)
    assert len(out) == 2
    # grade changes at t=10 and t=20; first window is t=5..9 -> cadence 85..89 -> mean 87
    assert np.isclose(out.loc[0, "Cadence"], 87.0)
    assert out.loc[0, "Grade from (%)"] == 0.0
    assert out.loc[0, "Grade to (%)"] == 1.0


def test_summary_uses_only_stage_paired_sad_and_happy_windows():
    s = bad_happy_summary(_df(), window_s=5.0).set_index("Variable")
    assert np.isclose(s.loc["Cadence", "Sad gear mean"], 92.0)
    # The only Sad response is after the 0 -> 1% transition, so the paired
    # Happy reference is the 5 s before that same transition: cadence 85..89.
    assert np.isclose(s.loc["Cadence", "Happy gear mean"], 87.0)
    assert s.loc["Cadence", "Sad gear windows"] == 1
    assert s.loc["Cadence", "Happy gear windows"] == 1
    assert s.loc["Cadence", "Paired transitions"] == 1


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


def test_phase_specific_summary_uses_only_matched_events_from_that_phase():
    df = _phase_df()
    inc = bad_happy_summary(df, scope="Increasing").set_index("Variable")
    dec = bad_happy_summary(df, scope="Decreasing").set_index("Variable")
    assert inc.loc["Cadence", "Sad gear windows"] == 1
    assert inc.loc["Cadence", "Happy gear windows"] == 1
    assert dec.loc["Cadence", "Sad gear windows"] == 1
    assert dec.loc["Cadence", "Happy gear windows"] == 1


def test_sample_level_membership_matches_same_five_second_windows():
    from src.gear_windows import gear_window_membership

    df = _df()
    out = gear_window_membership(df, window_s=5.0)
    # Happy change at t=10 -> t=5..9. Sad shift at t=15 -> t=10..14.
    assert out.loc[df["elapsed_time_s"].between(5, 9), "Happy gear window"].all()
    assert out.loc[df["elapsed_time_s"].between(10, 14), "Sad gear window"].all()
    assert not bool(out.loc[df["elapsed_time_s"].eq(10), "Happy gear window"].iloc[0])
    assert not bool(out.loc[df["elapsed_time_s"].eq(15), "Sad gear window"].iloc[0])
    assert out.loc[df["elapsed_time_s"].between(10, 14), "Gear window classification"].eq("Sad gear").all()


def test_sad_gear_uses_one_first_expected_shift_per_stage():
    df = _df().copy()
    # t=18 is a later corrective shift in stage 2 and must not create a second
    # Sad event. t=23 is in stage 3 after a new grade transition, so it is a
    # distinct stage response and should become the Sad event for that stage.
    for idx in [18, 23]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = "Easier"
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 21"
    out = bad_gear_windows(df, window_s=5.0)
    assert out["Event time (s)"].tolist() == [15.0, 23.0]
    assert out.loc[0, "Shifts in decision cluster"] == 2
    assert out.loc[0, "Additional shifts grouped"] == 1
    assert np.isclose(out.loc[0, "Cadence"], 92.0)


def test_sad_gear_starts_new_decision_after_ten_second_cluster_window():
    df = _df().copy()
    df.loc[18, "gear_shift"] = True
    df.loc[18, "shift_time_s"] = 18.0
    df.loc[26 % len(df), "gear_shift"] = False  # keep source frame length unchanged
    # Extend the frame so a later shift can sit outside the 10 s decision window.
    extra = df.iloc[[-1]].copy()
    extra["elapsed_time_s"] = 26.0
    extra["cadence"] = 106.0
    extra["gear_shift"] = True
    extra["shift_time_s"] = 26.0
    extra["gear_shift_direction"] = "Easier"
    extra["gear_from"] = "41 x 20"
    extra["gear_to"] = "41 x 21"
    df = pd.concat([df, extra], ignore_index=True)
    out = bad_gear_windows(df, window_s=5.0)
    assert out["Event time (s)"].tolist() == [15.0, 26.0]


def test_decreasing_grade_pairs_steady_happy_with_first_harder_sad_shift():
    n = 100
    t = np.arange(n, dtype=float)
    stage = np.repeat([1, 2, 3, 4, 5], 20)
    grade = np.repeat([0.0, 1.0, 2.0, 1.0, 0.0], 20)
    cadence = np.full(n, 90.0)
    # After each descending grade change cadence rises until the rider chooses
    # the first harder shift. These are the Sad windows we want to capture.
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
    # Wrong-direction shift early in stage 4 must be ignored.
    for idx, direction in [(64, "Easier"), (68, "Harder"), (72, "Harder"), (88, "Harder"), (92, "Harder")]:
        df.loc[idx, "gear_shift"] = True
        df.loc[idx, "shift_time_s"] = float(idx)
        df.loc[idx, "gear_shift_direction"] = direction
        df.loc[idx, "gear_from"] = "41 x 20"
        df.loc[idx, "gear_to"] = "41 x 18"

    sad, happy = paired_gear_windows(df, scope="Decreasing")
    assert sad["Event time (s)"].tolist() == [68.0, 88.0]
    assert sad["Shift direction"].eq("Harder").all()
    assert sad["Stage"].tolist() == [4, 5]
    assert happy["Stage"].tolist() == [4, 5]

    summary = bad_happy_summary(df, scope="Decreasing").set_index("Variable")
    assert summary.loc["Cadence", "Paired transitions"] == 2
    assert summary.loc["Cadence", "Sad gear windows"] == 2
    assert summary.loc["Cadence", "Happy gear windows"] == 2
    assert summary.loc["Cadence", "Sad gear mean"] > summary.loc["Cadence", "Happy gear mean"]
