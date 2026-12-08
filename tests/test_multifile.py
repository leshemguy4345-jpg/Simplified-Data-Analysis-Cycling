import numpy as np
import pandas as pd

from src.multifile import add_stage_progress, stage_statistics, shift_aligned_mean_trace, between_condition_spread


def test_stage_progress_normalizes_extended_stage():
    df = pd.DataFrame({
        "elapsed_time_s": [0, 22.5, 45, 67.5, 90, 135],
        "stage_number": [1, 1, 2, 2, 2, 3],
        "stage_grade_percent": [0, 0, 0.5, 0.5, 0.5, 1.0],
    })
    out = add_stage_progress(df)
    # Stage 2 spans 45 to 90 in these actual samples, so 67.5 is halfway.
    assert np.isclose(out.loc[3, "stage_progress"], 0.5)
    assert np.isclose(out.loc[3, "stage_position"], 1.5)


def test_stage_statistics_multiple_conditions():
    a = pd.DataFrame({"stage_number": [1,1,2,2], "stage_grade_percent": [0,0,.5,.5], "cadence": [80,82,78,80]})
    b = pd.DataFrame({"stage_number": [1,1,2,2], "stage_grade_percent": [0,0,.5,.5], "cadence": [90,92,88,90]})
    out = stage_statistics({"A": a, "B": b}, "cadence")
    assert set(out["Condition"]) == {"A", "B"}
    assert len(out) == 4
    assert np.isclose(out.loc[(out.Condition=="A") & (out.Stage==1), "Mean"].iloc[0], 81)


def test_shift_aligned_mean_trace_empty_without_shifts():
    df = pd.DataFrame({"elapsed_time_s": np.arange(10), "cadence": np.arange(10) + 80})
    assert shift_aligned_mean_trace(df, "cadence").empty


def test_between_condition_spread():
    summary = pd.DataFrame({
        "Condition": ["A", "B"],
        "Variable": ["Crank torque", "Crank torque"],
        "Units": ["N*m", "N*m"],
        "Average": [30.0, 33.0],
    })
    out = between_condition_spread(summary)
    assert np.isclose(out.loc[0, "Between-condition range"], 3.0)
    assert out.loc[0, "Range / grand mean (%)"] > 9.0


def test_shift_aligned_trace_with_detected_shift_columns():
    t = np.arange(0, 21, dtype=float)
    df = pd.DataFrame({
        "elapsed_time_s": t,
        "cadence": 80 + 0.5 * t,
        "gear_shift": [False] * 10 + [True] + [False] * 10,
        "shift_time_s": [np.nan] * 10 + [10.0] + [np.nan] * 10,
        "gear_shift_direction": [pd.NA] * 10 + ["Harder"] + [pd.NA] * 10,
    })
    out = shift_aligned_mean_trace(df, "cadence", direction="Harder", before_s=2, after_s=2, step_s=1)
    assert len(out) == 5
    assert np.isclose(out.loc[out.relative_time_s.eq(0), "mean"].iloc[0], 85.0)
