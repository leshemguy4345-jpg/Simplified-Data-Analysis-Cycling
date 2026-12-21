import pandas as pd

from src.plot_utils import protocol_stage_intervals, sanitize_zoom_window, visible_stage_intervals


def test_protocol_stage_boundaries_are_exact_60_seconds():
    stages = protocol_stage_intervals(200.0)
    assert stages["start_s"].tolist() == [0.0, 60.0, 120.0, 180.0]
    assert stages["grade"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_legacy_45_second_boundaries_still_available_explicitly():
    stages = protocol_stage_intervals(200.0, stage_duration_s=45.0)
    assert stages["start_s"].tolist() == [0.0, 45.0, 90.0, 135.0, 180.0]


def test_visible_stages_keep_real_switch_positions_when_zoomed():
    stages = protocol_stage_intervals(200.0)
    visible = visible_stage_intervals(stages, 70.0, 150.0)
    assert visible["stage"].tolist() == [2, 3]
    # Stage 2 and 3 still begin at the exact protocol boundaries.
    assert visible.loc[visible["stage"] == 2, "start_s"].iloc[0] == 60.0
    assert visible.loc[visible["stage"] == 3, "start_s"].iloc[0] == 120.0


def test_tiny_zoom_between_samples_is_expanded_to_real_data():
    times = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0])
    start, end = sanitize_zoom_window(times, (1.2, 1.4))
    inside = times[(times >= start) & (times <= end)]
    assert len(inside) >= 2


def test_zoom_is_clamped_to_activity_bounds():
    times = pd.Series([10.0, 11.0, 12.0, 13.0])
    start, end = sanitize_zoom_window(times, (-100.0, 100.0))
    assert start == 10.0
    assert end == 13.0


def test_padded_axis_domain_does_not_force_zero_for_positive_data():
    from src.plot_utils import padded_axis_domain
    low, high = padded_axis_domain(pd.Series([70.0, 75.0, 80.0]))
    assert low > 0.0
    assert low < 70.0
    assert high > 80.0


def test_padded_axis_domain_centers_constant_series():
    from src.plot_utils import padded_axis_domain
    low, high = padded_axis_domain(pd.Series([90.0, 90.0, 90.0]))
    assert low < 90.0 < high
    assert (high - 90.0) == (90.0 - low)


def test_grade_change_markers_use_actual_assigned_stage_start_time():
    from src.plot_utils import grade_change_markers

    df = pd.DataFrame({
        "elapsed_time_s": [0.0, 59.0, 60.0, 126.0, 127.0, 128.0],
        "stage_number": [1, 1, 1, 1, 2, 2],
        "stage_grade_percent": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    })
    markers = grade_change_markers(df, x_mode="protocol")
    assert len(markers) == 1
    assert markers.loc[0, "x"] == 1.0
    assert markers.loc[0, "boundary_time_s"] == 127.0
    assert markers.loc[0, "transition"] == "0% -> 1%"
    assert markers.loc[0, "time_label"] == "127.0s"


def test_grade_change_markers_can_use_elapsed_time_as_x():
    from src.plot_utils import grade_change_markers

    df = pd.DataFrame({
        "elapsed_time_s": [0.0, 61.5, 62.0],
        "stage_number": [1, 2, 2],
        "stage_grade_percent": [0.0, 1.0, 1.0],
    })
    markers = grade_change_markers(df, x_mode="elapsed")
    assert markers.loc[0, "x"] == 61.5
