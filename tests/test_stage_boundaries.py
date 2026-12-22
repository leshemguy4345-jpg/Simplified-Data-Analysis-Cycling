"""Hand-timed grade changes: boundaries follow the FIT grade, start offset handled."""
import numpy as np
import pandas as pd

from src.stages import add_stage_columns
from tests.synth import JITTER_S, make_ride_human


def _prep(df):
    out = df.copy()
    out["elapsed_time_s"] = (out["timestamp"] - out["timestamp"].iloc[0]).dt.total_seconds()
    return out


def _errors(out, true_stage):
    got = out["stage_number"].astype("float").fillna(0).to_numpy()
    return int((got != true_stage).sum())


def test_fixed_clock_with_offset_misassigns_samples_when_changes_are_hand_timed():
    df, truth = make_ride_human()
    out = add_stage_columns(_prep(df), 6.0, 1.0, start_offset_s=1.0)  # no refinement
    assert _errors(out, truth) > 30          # sum |jitter| = 44 s of wrong samples


def test_refined_boundaries_follow_the_real_changes():
    df, truth = make_ride_human()
    out = add_stage_columns(_prep(df), 6.0, 1.0, start_offset_s=1.0, refine_boundaries=True)
    # only samples within ~1 s of a true change may differ (FIT grade smoothing blurs the step)
    assert _errors(out, truth) <= 12 * 2
    assert out["protocol_boundaries_refined"].iloc[0] == 12
    found = out["stage_boundary_shift_s"].groupby(out["stage_number"]).first().iloc[1:].to_numpy()
    assert np.all(np.abs(found - np.array(JITTER_S)) <= 1.5)
    assert out["grade_source"].iloc[0] == "FIT-grade-aligned stage boundaries"


def test_pre_roll_second_and_trailing_seconds_are_outside_the_protocol():
    df, truth = make_ride_human(pre_roll_s=1, tail_s=5)
    out = add_stage_columns(_prep(df), 6.0, 1.0, start_offset_s=1.0, refine_boundaries=True)
    assert bool(out.loc[0, "outside_protocol_window"]) and pd.isna(out.loc[0, "stage_number"])
    assert out.loc[1, "stage_number"] == 1
    assert out["outside_protocol_window"].sum() >= 1 + 3


def test_grade_lag_setting_corrects_a_delayed_grade_channel():
    df, truth = make_ride_human(lag_s=3)
    no_fix = add_stage_columns(_prep(df), 6.0, 1.0, start_offset_s=1.0, refine_boundaries=True)
    fixed = add_stage_columns(_prep(df), 6.0, 1.0, start_offset_s=1.0, refine_boundaries=True, grade_lag_s=3.0)
    assert _errors(fixed, truth) < _errors(no_fix, truth)
    assert _errors(fixed, truth) <= 12 * 2


def test_falls_back_to_fixed_clock_without_a_grade_channel():
    df, truth = make_ride_human()
    out = add_stage_columns(_prep(df).drop(columns=["grade"]), 6.0, 1.0, start_offset_s=1.0, refine_boundaries=True)
    assert out["protocol_boundaries_refined"].iloc[0] == 0
    assert out.loc[out["elapsed_time_s"] == 61, "stage_number"].iloc[0] == 2   # 1 s offset + 60 s


def test_flat_grade_trace_keeps_nominal_boundaries():
    df, _ = make_ride_human()
    df["grade"] = 0.0
    out = add_stage_columns(_prep(df), 6.0, 1.0, start_offset_s=1.0, refine_boundaries=True)
    assert out["protocol_boundaries_refined"].iloc[0] == 0
    assert out["protocol_boundary_max_abs_shift_s"].iloc[0] == 0.0


def test_full_pipeline_with_uneven_stage_lengths():
    from src.calculations import add_derived_variables
    from src.folded import add_folded_protocol_position, folded_difference_table
    from src.multifile import add_stage_progress
    from src.shifts import gear_shift_events
    from tests.synth import CASSETTE, CHAINRINGS

    df, truth = make_ride_human()
    out = add_derived_variables(
        df, 172.5, 2075.0, CHAINRINGS, CASSETTE,
        protocol_peak_grade_percent=6.0, protocol_grade_step_percent=1.0,
        protocol_start_offset_s=1.0, protocol_refine_boundaries=True,
    )
    assert out["stage_number"].dropna().nunique() == 13
    assert out.loc[out.stage_number.le(7), "grade_phase"].eq("Increasing").all()
    # detected gear shifts line up with the real (hand-timed) grade changes, not the 60 s clock
    ev = gear_shift_events(out)
    assert len(ev) >= 4
    real_changes = np.array([1 + 60 * k + j for k, j in zip(range(1, 13), JITTER_S)], float)
    nearest = [np.min(np.abs(real_changes - t)) for t in ev["shift_time_s"]]
    assert max(nearest) <= 4.0
    # folded + stage progress still well-formed for unequal stage durations
    folded = add_folded_protocol_position(out)
    assert folded["folded_position"].dropna().between(0, 6).all()
    assert folded_difference_table(out, "cadence")["Grade (%)"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    prog = add_stage_progress(out)
    assert prog["stage_progress"].dropna().between(0, 1).all()


def test_auto_grade_lag_estimates_systematic_delay_and_preserves_jitter():
    df, truth = make_ride_human(lag_s=6)
    out = add_stage_columns(
        _prep(df), 6.0, 1.0, start_offset_s=1.0,
        refine_boundaries=True, auto_grade_lag=True,
    )
    lag_used = float(out["protocol_grade_lag_s_used"].iloc[0])
    assert 4.5 <= lag_used <= 7.5
    assert bool(out["protocol_grade_lag_auto"].iloc[0])
    no_fix = add_stage_columns(
        _prep(df), 6.0, 1.0, start_offset_s=1.0,
        refine_boundaries=True, auto_grade_lag=False, grade_lag_s=0.0,
    )
    assert _errors(out, truth) < _errors(no_fix, truth)
    assert _errors(out, truth) <= 36
    assert "auto lag corrected" in out["grade_source"].iloc[0]


def test_auto_grade_lag_can_be_disabled_to_restore_previous_behavior():
    df, _truth = make_ride_human(lag_s=6)
    old = add_stage_columns(
        _prep(df), 6.0, 1.0, start_offset_s=1.0,
        refine_boundaries=True, auto_grade_lag=False, grade_lag_s=0.0,
    )
    auto = add_stage_columns(
        _prep(df), 6.0, 1.0, start_offset_s=1.0,
        refine_boundaries=True, auto_grade_lag=True,
    )
    assert float(old["protocol_grade_lag_s_used"].iloc[0]) == 0.0
    assert float(auto["protocol_grade_lag_s_used"].iloc[0]) > 0.0
    assert not old["stage_boundary_shift_s"].equals(auto["stage_boundary_shift_s"])
