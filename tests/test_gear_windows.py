import numpy as np
import pandas as pd

from src.gear_windows import bad_gear_windows, happy_gear_windows, bad_happy_summary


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


def test_summary_averages_event_level_window_means():
    s = bad_happy_summary(_df(), window_s=5.0).set_index("Variable")
    assert np.isclose(s.loc["Cadence", "Bad gear mean"], 92.0)
    # happy windows: 87 and 97 -> mean 92
    assert np.isclose(s.loc["Cadence", "Happy gear mean"], 92.0)
    assert s.loc["Cadence", "Happy gear windows"] == 2
