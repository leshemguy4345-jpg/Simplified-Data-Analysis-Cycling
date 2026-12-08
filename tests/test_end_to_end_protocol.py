"""End-to-end: synthetic 13 x 60 s ride (+6 s tail) through the full pipeline."""
import numpy as np
import pandas as pd

from src.calculations import add_derived_variables
from src.folded import add_folded_protocol_position, folded_difference_table
from src.multifile import add_stage_progress
from src.shifts import gear_shift_events
from tests.synth import CASSETTE, CHAINRINGS, make_ride


def _run(**kw):
    return add_derived_variables(
        make_ride(**kw), 172.5, 2075.0, CHAINRINGS, CASSETTE,
        protocol_peak_grade_percent=6.0, protocol_grade_step_percent=1.0,
    )


def test_assigned_grade_matches_true_grade_everywhere_inside_protocol():
    raw = make_ride()
    out = _run()
    inside = ~out["outside_protocol_window"]
    assert inside.sum() == 780
    assert (out.loc[inside, "stage_grade_percent"].to_numpy() == raw.loc[inside, "grade"].round().to_numpy()).all()
    assert out.loc[~inside, "stage_number"].isna().all()


def test_phase_split_is_stage_7_peak_and_means_use_only_protocol_samples():
    out = _run()
    assert out.loc[out.stage_number.le(7), "grade_phase"].eq("Increasing").all()
    assert out.loc[out.stage_number.gt(7), "grade_phase"].eq("Decreasing").all()
    assert out.loc[out.outside_protocol_window, "grade_phase"].isna().all()


def test_shifts_are_found_at_grade_changes_and_directions_are_right():
    ev = gear_shift_events(_run())
    assert len(ev) >= 4
    # shifts to an easier gear happen while grade rises, harder while it falls
    t_peak = 7 * 60
    assert (ev.loc[ev.gear_shift_direction.eq("Easier"), "shift_time_s"] < t_peak + 5).all()
    assert (ev.loc[ev.gear_shift_direction.eq("Harder"), "shift_time_s"] > t_peak - 5).all()


def test_folded_peak_stage_in_both_halves_and_all_grades_present():
    out = add_folded_protocol_position(_run())
    diff = folded_difference_table(out, "cadence")
    assert diff["Grade (%)"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    six = diff.loc[diff["Grade (%)"].eq(6.0)].iloc[0]
    assert np.isclose(six["Increasing mean"], six["Decreasing mean"])  # same shared stage
    assert out["folded_position"].dropna().between(0, 6).all()


def test_stage_progress_is_unaffected_by_trailing_seconds():
    a = add_stage_progress(_run(extra_tail_s=0))
    b = add_stage_progress(_run(extra_tail_s=6))
    last = a.stage_number.eq(13)
    assert np.allclose(a.loc[last, "stage_progress"].to_numpy(), b.loc[b.stage_number.eq(13), "stage_progress"].to_numpy())
