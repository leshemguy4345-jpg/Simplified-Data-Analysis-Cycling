from io import BytesIO
from zipfile import ZipFile
import re

import pandas as pd

from src.exporters import comparison_graph_export_frame, graph_excel_bytes, single_graph_export_frame


def sample_df():
    return pd.DataFrame({
        "elapsed_time_s": [0.0, 1.0, 2.0, 3.0, 4.0],
        "stage_number": [1, 1, 1, 2, None],
        "stage_grade_percent": [0.0, 0.0, 0.0, 1.0, None],
        "grade_phase": ["Increasing", "Increasing", "Increasing", "Increasing", None],
        "cadence": [80.0, 81.0, 82.0, 83.0, 84.0],
        "power": [200.0, 205.0, 210.0, 215.0, 220.0],
        "torque": [20.0, 21.0, 22.0, 23.0, 24.0],
    })


def test_single_graph_export_filters_to_protocol_and_selected_range():
    out = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
        time_range=(1.0, 2.0),
    )
    assert list(out.columns) == [
        "Time (s)", "Grade (%)", "Stage", "Grade phase", "Cadence (rpm)", "Power (W)"
    ]
    assert out["Time (s)"].tolist() == [1.0, 2.0]
    assert out["Cadence (rpm)"].tolist() == [81.0, 82.0]


def test_comparison_graph_export_keeps_each_condition():
    a = sample_df()
    b = sample_df().copy()
    b["cadence"] = b["cadence"] + 5
    out = comparison_graph_export_frame(
        {"A": a, "B": b},
        {"Cadence (rpm)": "cadence"},
        alignment="Elapsed time",
        x_range=(0.0, 2.0),
    )
    assert set(out["Condition"]) == {"A", "B"}
    assert len(out) == 6
    assert out.groupby("Condition")["Cadence (rpm)"].mean().to_dict() == {"A": 81.0, "B": 86.0}


def _chart_xml(payload: bytes) -> list[str]:
    with ZipFile(BytesIO(payload)) as zf:
        names = sorted(name for name in zf.namelist() if name.startswith("xl/charts/chart") and name.endswith(".xml"))
        return [zf.read(name).decode("utf-8") for name in names]


def test_excel_export_pairs_selected_variables_into_dual_axis_chart():
    data = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)"],
        title="Test export",
        x_column="Grade (%)",
    )
    assert payload[:2] == b"PK"
    charts = _chart_xml(payload)
    assert len(charts) == 1
    xml = charts[0]
    # Website-style pair: two line series and a secondary value axis.
    assert xml.count("<c:ser>") == 2
    assert xml.count("<c:valAx>") >= 2
    assert "dash" in xml.lower()


def test_excel_axis_limits_match_website_padded_domain_rule():
    data = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)"],
        title="Axis domain test",
        x_column="Grade (%)",
    )
    xml = _chart_xml(payload)[0]
    # Cadence visible values are 80..83 -> 12% padding of span 3 = 0.36.
    # Power visible values are 200..215 -> 12% padding of span 15 = 1.8.
    for expected in (79.64, 83.36, 198.2, 216.8):
        assert re.search(rf'val="{expected:g}"', xml)


def test_excel_more_than_two_variables_creates_paired_charts():
    data = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power", "Torque (N*m)": "torque"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)", "Torque (N*m)"],
        title="Three variable test",
        x_column="Grade (%)",
    )
    charts = _chart_xml(payload)
    assert len(charts) == 2
    assert charts[0].count("<c:ser>") == 2
    assert charts[1].count("<c:ser>") == 1


def test_excel_explicit_graph_pairs_can_reuse_same_left_variable():
    df = sample_df().copy()
    df["matched_gear_ratio"] = [2.1, 2.1, 2.2, 2.2, 2.3]
    df["crank_angular_velocity_rad_s"] = [8.0, 8.1, 8.2, 8.3, 8.4]
    data = single_graph_export_frame(
        df,
        {
            "Matched gear ratio": "matched_gear_ratio",
            "Crank torque (N*m)": "torque",
            "Cadence (rpm)": "cadence",
            "Crank angular velocity (rad/s)": "crank_angular_velocity_rad_s",
        },
    )
    graph_pairs = [
        ("Matched gear ratio", "Crank torque (N*m)"),
        ("Matched gear ratio", "Cadence (rpm)"),
        ("Matched gear ratio", "Crank angular velocity (rad/s)"),
    ]
    payload = graph_excel_bytes(
        data,
        list(data.columns[4:]),
        title="Reusable gear ratio",
        x_column="Grade (%)",
        graph_pairs=graph_pairs,
    )
    charts = _chart_xml(payload)
    assert len(charts) == 3
    assert all(xml.count("<c:ser>") == 2 for xml in charts)
    assert all(xml.count("<c:valAx>") >= 2 for xml in charts)


def test_export_frame_can_include_crank_angular_velocity():
    df = sample_df().copy()
    df["crank_angular_velocity_rad_s"] = [8.0, 8.1, 8.2, 8.3, 8.4]
    out = single_graph_export_frame(
        df,
        {"Crank angular velocity (rad/s)": "crank_angular_velocity_rad_s"},
    )
    assert "Crank angular velocity (rad/s)" in out.columns
    assert out["Crank angular velocity (rad/s)"].tolist() == [8.0, 8.1, 8.2, 8.3]


def test_grade_axis_export_contains_visible_grade_labels_and_tick_interval():
    data = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)"],
        title="Grade axis test",
        x_column="Grade (%)",
    )
    with ZipFile(BytesIO(payload)) as zf:
        chart_xml = zf.read("xl/charts/chart1.xml").decode("utf-8")
        shared = zf.read("xl/sharedStrings.xml").decode("utf-8")
    assert "Grade (%)" in shared
    assert "0%" in shared
    assert "1%" in shared
    assert 'tickLblSkip val="1"' in chart_xml


def test_tables_excel_bytes_creates_summary_sad_and_happy_sheets():
    from src.exporters import tables_excel_bytes

    payload = tables_excel_bytes({
        "Summary": pd.DataFrame({"Variable": ["Cadence"], "Mean": [90.0]}),
        "Sad gear events": pd.DataFrame({"Event": ["Sad gear"]}),
        "Happy gear events": pd.DataFrame({"Event": ["Happy gear"]}),
    })
    with ZipFile(BytesIO(payload)) as zf:
        workbook_xml = zf.read("xl/workbook.xml").decode("utf-8")
    assert "Summary" in workbook_xml
    assert "Sad gear events" in workbook_xml
    assert "Happy gear events" in workbook_xml


def test_raw_data_excel_contains_green_and_red_highlight_styles():
    from src.exporters import raw_data_excel_bytes

    data = pd.DataFrame({
        "Time (s)": [1.0, 2.0, 3.0],
        "Sad gear window": [False, True, False],
        "Happy gear window": [True, False, False],
        "Gear window classification": ["Happy gear", "Sad gear", ""],
        "Cadence": [80.0, 81.0, 82.0],
    })
    payload = raw_data_excel_bytes(data)
    with ZipFile(BytesIO(payload)) as zf:
        styles = zf.read("xl/styles.xml").decode("utf-8").upper()
        shared = zf.read("xl/sharedStrings.xml").decode("utf-8")
    assert "D9EAD3" in styles
    assert "F4CCCC" in styles
    assert "Happy gear" in shared
    assert "Sad gear" in shared


def test_folded_style_export_can_chart_two_phase_series_on_grade_axis():
    data = pd.DataFrame({
        "Series": ["Increasing"] * 4 + ["Decreasing"] * 4,
        "Phase": ["Increasing"] * 4 + ["Decreasing"] * 4,
        "Time (s)": [0, 1, 2, 3, 10, 11, 12, 13],
        "Grade (%)": [0, 0, 1, 1, 0, 0, 1, 1],
        "Stage": [1, 1, 2, 2, 4, 4, 3, 3],
        "Folded grade position (%)": [0.1, 0.8, 1.1, 1.8, 0.1, 0.8, 1.1, 1.8],
        "Cadence (rpm)": [80, 81, 82, 83, 78, 79, 80, 81],
    })
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)"],
        title="Folded",
        x_column="Grade (%)",
        condition_column="Series",
        graph_pairs=[("Cadence (rpm)", None)],
    )
    charts = _chart_xml(payload)
    assert len(charts) == 1
    assert charts[0].count("<c:ser>") == 2


def test_grade_axis_chart_explicitly_includes_hidden_helper_labels():
    data = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)"],
        title="Visible grade axis test",
        x_column="Grade (%)",
    )
    xml = _chart_xml(payload)[0]
    # XlsxWriter omits plotVisOnly when hidden source cells should still plot.
    assert 'plotVisOnly' not in xml
