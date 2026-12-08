import numpy as np
import pandas as pd

from src.interactive import range_mask, section_metadata, section_summary, selected_section


def test_range_mask_and_selected_section_are_inclusive():
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "value": [10, 20, 30, 40]})
    mask = range_mask(df["x"], [2.0, 1.0])
    assert mask.tolist() == [False, True, True, False]
    selected = selected_section(df, df["x"], [1.0, 2.0])
    assert selected["value"].tolist() == [20, 30]


def test_section_summary_reports_mean_and_sd():
    df = pd.DataFrame({"cadence": [80.0, 90.0, 100.0], "power": [200.0, 220.0, 240.0]})
    variables = {"Cadence": ("cadence", "rpm"), "Power": ("power", "W")}
    out = section_summary(df, variables).set_index("Variable")
    assert out.loc["Cadence", "Mean"] == 90.0
    assert np.isclose(out.loc["Cadence", "SD"], 10.0)
    assert out.loc["Power", "Mean"] == 220.0
    assert out.loc["Power", "Valid samples"] == 3


def test_section_metadata_preserves_grade_transition_order():
    df = pd.DataFrame(
        {
            "elapsed_time_s": [100.0, 101.0, 102.0, 103.0],
            "stage_grade_percent": [2.0, 2.0, 3.0, 3.0],
        }
    )
    meta = section_metadata(df)
    assert meta["samples"] == 4
    assert meta["start_time_s"] == 100.0
    assert meta["end_time_s"] == 103.0
    assert meta["duration_s"] == 3.0
    assert meta["grade_path"] == "2% -> 3%"
