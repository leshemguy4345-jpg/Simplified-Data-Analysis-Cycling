import numpy as np
import pandas as pd

from src.stages import (
    STAGE_DURATION_S,
    STAGE_GRADES_PERCENT,
    add_stage_columns,
    format_elapsed_hms,
    protocol_grades,
)

LEGACY = dict(peak_grade_percent=5.0, grade_step_percent=0.5, stage_duration_s=45.0)
LEGACY_GRADES = protocol_grades(5.0, 0.5)


# ---------------------------------------------------------------- current protocol
def test_protocol_constants_are_13_stages_of_60_seconds():
    assert STAGE_DURATION_S == 60.0
    assert STAGE_GRADES_PERCENT == [0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0]
    assert protocol_grades() == STAGE_GRADES_PERCENT


def test_fixed_60_second_stage_boundaries():
    df = pd.DataFrame({"elapsed_time_s": [0, 59, 60, 119, 120, 359, 360, 419, 420, 719, 720, 779]})
    out = add_stage_columns(df)
    assert out["stage_number"].tolist() == [1, 1, 2, 2, 3, 6, 7, 7, 8, 12, 13, 13]
    assert out["stage_grade_percent"].tolist() == [0, 0, 1, 1, 2, 5, 6, 6, 5, 1, 0, 0]


def test_stage_changes_are_marked_every_60_seconds():
    df = pd.DataFrame({"elapsed_time_s": list(range(0, 181))})
    out = add_stage_columns(df)
    changes = out.loc[out["stage_change"], ["elapsed_time_s", "stage_number", "stage_grade_percent"]]
    assert changes["elapsed_time_s"].tolist() == [0, 60, 120, 180]
    assert changes["stage_number"].tolist() == [1, 2, 3, 4]
    assert changes["stage_grade_percent"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_full_protocol_grade_sequence_is_0_to_6_to_0():
    df = pd.DataFrame({"elapsed_time_s": [60 * i for i in range(13)]})
    out = add_stage_columns(df)
    assert out["stage_grade_percent"].tolist() == STAGE_GRADES_PERCENT
    assert out["grade_phase"].tolist() == ["Increasing"] * 7 + ["Decreasing"] * 6


def test_extra_seconds_after_780_are_unassigned_not_a_new_stage():
    df = pd.DataFrame({"elapsed_time_s": [778, 779, 780, 783, 790]})
    out = add_stage_columns(df)
    assert out.loc[0, "stage_number"] == 13 and out.loc[1, "stage_number"] == 13
    assert out["stage_number"].iloc[2:].isna().all()
    assert out["outside_protocol_window"].tolist() == [False, False, True, True, True]
    assert out["protocol_expected_duration_s"].eq(780.0).all()


def _grade_trace(total_s=786, compression=0.92, lag_s=3, stage_s=60, grades=None):
    grades = STAGE_GRADES_PERCENT if grades is None else grades
    target = []
    for g in grades:
        target.extend([g] * stage_s)
    target.extend([grades[-1]] * (total_s - len(target)))
    target = pd.Series(target, dtype=float)
    recorded = target.shift(lag_s, fill_value=target.iloc[0]) * compression
    wiggle = pd.Series([((i % 7) - 3) * 0.01 for i in range(len(target))], dtype=float)
    return pd.DataFrame({"elapsed_time_s": np.arange(len(target), dtype=float), "grade": (recorded + wiggle).clip(lower=0)})


def test_few_extra_seconds_do_not_trigger_extended_stage_detection():
    # 786 s file: 6 s longer than the 780 s protocol.
    out = add_stage_columns(_grade_trace(786))
    assert out["extended_stage_number"].dropna().empty
    assert out["protocol_extra_blocks"].eq(0).all()
    assert out.loc[out["elapsed_time_s"] == 420, "stage_number"].iloc[0] == 8
    assert out.loc[out["elapsed_time_s"] == 420, "stage_grade_percent"].iloc[0] == 5.0


def test_fit_grade_is_calibrated_and_snapped_to_one_percent_steps():
    out = add_stage_columns(_grade_trace(780))
    snapped = out["fit_grade_snapped_percent"].dropna()
    assert not snapped.empty
    assert all(abs(v - round(v)) < 1e-9 for v in snapped)
    assert snapped.max() == 6.0 and snapped.min() == 0.0


def test_even_a_late_stop_near_one_stage_longer_is_not_split_by_default():
    # With extended-stage detection off (default) a long file is never re-scheduled.
    out = add_stage_columns(_grade_trace(840))
    assert out["protocol_extra_blocks"].eq(0).all()
    assert out.loc[out["elapsed_time_s"] == 779, "stage_number"].iloc[0] == 13
    assert out["stage_number"].dropna().max() == 13


def test_elapsed_format():
    assert format_elapsed_hms(1) == "0:00:01"
    assert format_elapsed_hms(62) == "0:01:02"
    assert format_elapsed_hms(3661) == "1:01:01"


# ----------------------------------------------- legacy 45 s / 0.5% protocol still supported
def test_legacy_45_second_stage_boundaries():
    df = pd.DataFrame({"elapsed_time_s": [0, 44, 45, 89, 90, 494, 495, 539, 540, 899, 900, 944]})
    out = add_stage_columns(df, **LEGACY)
    assert out["stage_number"].tolist() == [1, 1, 2, 2, 3, 11, 12, 12, 13, 20, 21, 21]
    assert out["stage_grade_percent"].tolist() == [0.0, 0.0, 0.5, 0.5, 1.0, 5.0, 4.5, 4.5, 4.0, 0.5, 0.0, 0.0]


def test_legacy_samples_after_protocol_are_unassigned():
    df = pd.DataFrame({"elapsed_time_s": [944, 945, 1000]})
    out = add_stage_columns(df, **LEGACY)
    assert out.loc[0, "stage_number"] == 21
    assert pd.isna(out.loc[1, "stage_number"]) and pd.isna(out.loc[2, "stage_number"])


def test_legacy_extended_stage_detection_when_explicitly_enabled():
    durations = [45] * 21
    durations[11] += 45  # stage 12 extended
    target = []
    for g, d in zip(LEGACY_GRADES, durations):
        target.extend([g] * d)
    target = pd.Series(target, dtype=float)
    recorded = target.shift(3, fill_value=target.iloc[0]) * 0.92
    df = pd.DataFrame({"elapsed_time_s": np.arange(len(target), dtype=float), "grade": recorded})
    out = add_stage_columns(df, allow_extended_stage=True, **LEGACY)
    assert out["extended_stage_number"].dropna().iloc[0] == 12
    assert out["protocol_extra_blocks"].iloc[0] == 1
    assert out.loc[out["elapsed_time_s"] == 584, "stage_number"].iloc[0] == 12
    assert out.loc[out["elapsed_time_s"] == 585, "stage_number"].iloc[0] == 13


def test_legacy_extended_detection_is_off_by_default():
    durations = [45] * 21
    durations[11] += 45
    target = []
    for g, d in zip(LEGACY_GRADES, durations):
        target.extend([g] * d)
    df = pd.DataFrame({"elapsed_time_s": np.arange(len(target), dtype=float), "grade": pd.Series(target, dtype=float)})
    out = add_stage_columns(df, **LEGACY)
    assert out["extended_stage_number"].dropna().empty
