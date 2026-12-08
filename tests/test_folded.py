import numpy as np
import pandas as pd

from src.folded import add_folded_protocol_position, folded_difference_table, folded_stage_summary
from src.stages import add_stage_columns, protocol_grades


def test_protocol_grades_supports_six_percent_peak():
    grades = protocol_grades(6.0, grade_step_percent=0.5)  # legacy 0.5% protocol
    assert grades[0] == 0.0
    assert grades[12] == 6.0
    assert grades[-1] == 0.0
    assert len(grades) == 25


def test_stage_assignment_supports_six_percent_peak():
    df = pd.DataFrame({"elapsed_time_s": [0, 539, 540, 584, 585, 1079, 1080]})
    out = add_stage_columns(df, peak_grade_percent=6.0, grade_step_percent=0.5, stage_duration_s=45.0)  # legacy
    assert out.loc[0, "stage_grade_percent"] == 0.0
    assert out.loc[1, "stage_grade_percent"] == 5.5
    assert out.loc[2, "stage_grade_percent"] == 6.0
    assert out.loc[3, "stage_grade_percent"] == 6.0
    assert out.loc[4, "stage_grade_percent"] == 5.5
    assert out.loc[5, "stage_grade_percent"] == 0.5
    assert out.loc[6, "stage_grade_percent"] == 0.0


def _fold_df():
    # 0%, .5%, 1% up, then .5%, 0% down; peak stage is shared.
    return pd.DataFrame({
        "elapsed_time_s": [0, 20, 45, 65, 90, 110, 135, 155, 180, 200],
        "stage_number": [1,1,2,2,3,3,4,4,5,5],
        "stage_grade_percent": [0,0,.5,.5,1,1,.5,.5,0,0],
        "grade_phase": ["Increasing"]*6 + ["Decreasing"]*4,
        "cadence": [80,82,84,86,88,90,87,85,83,81],
    })


def test_folded_position_reverses_decreasing_within_stage():
    out = add_folded_protocol_position(_fold_df())
    inc0 = out.loc[out.stage_number.eq(1), "folded_position"].tolist()
    dec0 = out.loc[out.stage_number.eq(5), "folded_position"].tolist()
    assert inc0[0] < inc0[1]
    assert dec0[0] > dec0[1]


def test_folded_stage_summary_and_difference():
    df = _fold_df()
    summary = folded_stage_summary(df, "cadence")
    assert set(summary["Phase"]) == {"Increasing", "Decreasing"}
    diff = folded_difference_table(df, "cadence")
    zero = diff.loc[diff["Grade (%)"].eq(0.0)].iloc[0]
    assert np.isclose(zero["Increasing mean"], 81.0)
    assert np.isclose(zero["Decreasing mean"], 82.0)


def test_protocol_grades_supports_one_percent_steps_to_six():
    grades = protocol_grades(6.0, grade_step_percent=1.0)
    assert grades == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]


def test_folded_position_uses_one_percent_stage_width():
    df = pd.DataFrame({
        "elapsed_time_s": [0, 44, 45, 89, 90, 134, 135, 179, 180, 224],
        "stage_number": [1,1,2,2,3,3,4,4,5,5],
        "stage_grade_percent": [0,0,1,1,2,2,1,1,0,0],
        "grade_phase": ["Increasing"]*6 + ["Decreasing"]*4,
        "protocol_grade_step_percent": [1.0]*10,
        "cadence": [80,82,84,86,88,90,87,85,83,81],
    })
    out = add_folded_protocol_position(df)
    assert out.loc[out.stage_number.eq(2), "folded_position"].min() >= 1.0
    assert out.loc[out.stage_number.eq(2), "folded_position"].max() <= 2.0
    assert out["protocol_grade_step_percent"].dropna().eq(1.0).all()
