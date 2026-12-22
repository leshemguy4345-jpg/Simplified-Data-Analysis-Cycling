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
        names = [name for name in zf.namelist() if name.startswith("xl/charts/chart") and name.endswith(".xml")]
        names.sort(key=lambda name: int(re.search(r"chart(\d+)\.xml$", name).group(1)))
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
    assert xml.count("<c:ser>") == 3
    assert xml.count("<c:errBars>") == 1
    assert xml.count("<c:valAx>") >= 2
    assert "dash" in xml.lower()


def test_excel_axis_limits_are_rounded_from_website_padded_domain_rule():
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
    # Website padded domains are rounded for downloaded chart axes.
    # Cadence: 79.64..83.36 -> 80..83. Power: 198.2..216.8 -> 198..217.
    for expected in (80.0, 83.0, 198.0, 217.0):
        assert re.search(rf'val="{expected:g}(?:\.0)?"', xml)
    assert 'formatCode="0"' in xml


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
    assert charts[0].count("<c:ser>") == 3
    assert charts[0].count("<c:errBars>") == 1
    assert charts[1].count("<c:ser>") == 2
    assert charts[1].count("<c:errBars>") == 1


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
    assert all(xml.count("<c:ser>") == 3 for xml in charts)
    assert all(xml.count("<c:errBars>") == 1 for xml in charts)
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


def test_excel_grade_changes_are_vertical_error_bar_rules_and_hidden_from_legend():
    data = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)"],
        title="Grade marker test",
        x_column="Grade (%)",
    )
    xml = _chart_xml(payload)[0]
    assert '<c:errBars>' in xml
    assert '<c:errDir val="y"/>' in xml
    assert '<c:noEndCap val="1"/>' in xml
    assert '<c:legendEntry><c:idx val="1"/><c:delete val="1"/></c:legendEntry>' in xml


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
    assert charts[0].count("<c:ser>") == 3
    assert charts[0].count("<c:errBars>") == 1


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


def test_comparison_crank_workbook_has_comparison_and_one_sheet_per_crank():
    from src.exporters import comparison_crank_excel_bytes

    def make_condition(name, cadence_offset):
        base = comparison_graph_export_frame(
            {name: sample_df()},
            {
                "Matched gear ratio": "torque",
                "Cadence (rpm)": "cadence",
                "Power (W)": "power",
            },
            alignment="Elapsed time",
        )
        base["Cadence (rpm)"] = pd.to_numeric(base["Cadence (rpm)"], errors="coerce") + cadence_offset
        return base

    data = pd.concat([
        make_condition("Crank A", 0),
        make_condition("Crank B", 2),
        make_condition("Crank C", 4),
    ], ignore_index=True)
    payload = comparison_crank_excel_bytes(
        data,
        ["Matched gear ratio", "Cadence (rpm)", "Power (W)"],
        title="Three crank export",
        x_column="Grade (%)",
        condition_column="Condition",
        graph_pairs=[
            ("Matched gear ratio", "Cadence (rpm)"),
            ("Matched gear ratio", "Power (W)"),
        ],
        condition_cranks={"Crank A": 135.0, "Crank B": 155.0, "Crank C": 175.0},
    )
    with ZipFile(BytesIO(payload)) as zf:
        workbook_xml = zf.read("xl/workbook.xml").decode("utf-8")
        shared = zf.read("xl/sharedStrings.xml").decode("utf-8")
        chart_names = sorted(name for name in zf.namelist() if name.startswith("xl/charts/chart") and name.endswith(".xml"))
    assert 'name="3 Cranks"' in workbook_xml
    assert 'name="135"' in workbook_xml
    assert 'name="155"' in workbook_xml
    assert 'name="175"' in workbook_xml
    assert 'name="Graph Data"' in workbook_xml and 'state="hidden"' in workbook_xml
    # Comparison sheet: 3 unique-variable charts. Each crank sheet: 2 requested dual-axis charts.
    assert len(chart_names) == 3 + (3 * 2)
    assert "Grade (%)" in shared
    assert "0%" in shared
    assert "1%" in shared


def test_each_crank_sheet_uses_requested_dual_axis_pairs():
    from src.exporters import comparison_crank_excel_bytes

    data = pd.concat([
        comparison_graph_export_frame(
            {"A": sample_df()},
            {"Matched gear ratio": "torque", "Cadence (rpm)": "cadence"},
            alignment="Elapsed time",
        ),
        comparison_graph_export_frame(
            {"B": sample_df()},
            {"Matched gear ratio": "torque", "Cadence (rpm)": "cadence"},
            alignment="Elapsed time",
        ),
    ], ignore_index=True)
    payload = comparison_crank_excel_bytes(
        data,
        ["Matched gear ratio", "Cadence (rpm)"],
        title="Two cranks",
        x_column="Grade (%)",
        graph_pairs=[("Matched gear ratio", "Cadence (rpm)")],
        condition_cranks={"A": 135.0, "B": 175.0},
    )
    charts = _chart_xml(payload)
    # First chart is the comparison Matched gear ratio, second is comparison Cadence.
    # Remaining two are the per-crank dual-axis charts.
    assert len(charts) == 4
    assert all(xml.count("<c:ser>") == 3 for xml in charts[2:])
    assert all(xml.count("<c:errBars>") == 1 for xml in charts[2:])
    assert all(xml.count("<c:valAx>") >= 2 for xml in charts[2:])
    assert all("dash" in xml.lower() for xml in charts[2:])


def test_crank_sheet_axes_reuse_shared_rounded_comparison_domains():
    from src.exporters import comparison_crank_excel_bytes

    def condition(name, cadence_values, ratio_values, torque_values, omega_values):
        base = sample_df().iloc[:4].copy()
        base["cadence"] = cadence_values
        base["torque"] = torque_values
        base["matched_gear_ratio"] = ratio_values
        base["crank_angular_velocity_rad_s"] = omega_values
        return comparison_graph_export_frame(
            {name: base},
            {
                "Matched gear ratio": "matched_gear_ratio",
                "Cadence (rpm)": "cadence",
                "Crank torque (N*m)": "torque",
                "Crank angular velocity (rad/s)": "crank_angular_velocity_rad_s",
            },
            alignment="Elapsed time",
        )

    data = pd.concat([
        condition("135", [70, 72, 74, 76], [1.4, 1.5, 1.6, 1.7], [17.2, 18.0, 18.8, 19.6], [7.3, 7.5, 7.7, 8.0]),
        condition("155", [80, 82, 84, 86], [1.8, 1.9, 2.0, 2.1], [20.1, 21.0, 21.9, 22.8], [8.4, 8.6, 8.8, 9.0]),
        condition("175", [92, 94, 96, 98], [2.2, 2.3, 2.4, 2.5], [23.5, 24.4, 25.3, 26.2], [9.6, 9.8, 10.0, 10.2]),
    ], ignore_index=True)

    payload = comparison_crank_excel_bytes(
        data,
        ["Matched gear ratio", "Cadence (rpm)", "Crank torque (N*m)", "Crank angular velocity (rad/s)"],
        title="Shared axes",
        x_column="Grade (%)",
        graph_pairs=[
            ("Matched gear ratio", "Cadence (rpm)"),
            ("Matched gear ratio", "Crank torque (N*m)"),
            ("Matched gear ratio", "Crank angular velocity (rad/s)"),
        ],
        condition_cranks={"135": 135.0, "155": 155.0, "175": 175.0},
    )
    charts = _chart_xml(payload)

    # Comparison charts are first, then each crank's three dual-axis charts.
    # Every per-crank axis must reuse the corresponding rounded comparison
    # domain, not recalculate its own range.
    comparison_indices = {
        "ratio": 0,
        "cadence": 1,
        "torque": 2,
        "omega": 3,
    }
    per_crank_indices = {
        "cadence": (4, 7, 10),
        "torque": (5, 8, 11),
        "omega": (6, 9, 12),
    }

    ratio_bounds = re.findall(r'<c:max val="([^"]+)"/><c:min val="([^"]+)"/>', charts[comparison_indices["ratio"]])[0]
    for metric, cmp_idx in (("cadence", 1), ("torque", 2), ("omega", 3)):
        metric_bounds = re.findall(r'<c:max val="([^"]+)"/><c:min val="([^"]+)"/>', charts[cmp_idx])[0]
        for idx in per_crank_indices[metric]:
            xml = charts[idx]
            assert f'<c:max val="{ratio_bounds[0]}"/><c:min val="{ratio_bounds[1]}"/>' in xml
            assert f'<c:max val="{metric_bounds[0]}"/><c:min val="{metric_bounds[1]}"/>' in xml

    # Cadence uses whole-number tick labels; ratio, torque, and angular
    # velocity use one decimal place.
    assert 'formatCode="0"' in charts[1]
    assert 'formatCode="0.0"' in charts[0]
    assert 'formatCode="0.0"' in charts[2]
    assert 'formatCode="0.0"' in charts[3]


def test_excel_workbooks_include_analysis_notes_methodology_sheet():
    data = single_graph_export_frame(
        sample_df(),
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)"],
        title="Notes test",
        x_column="Grade (%)",
        source_data=sample_df(),
    )
    with ZipFile(BytesIO(payload)) as zf:
        workbook_xml = zf.read("xl/workbook.xml").decode("utf-8")
        shared = zf.read("xl/sharedStrings.xml").decode("utf-8")
    assert 'name="Analysis Notes"' in workbook_xml
    assert "Sad gear - isolated shift" in shared
    assert "Sad gear - shift cluster" in shared
    assert "Calculated gear ratio" in shared
    assert "Matched gear ratio" in shared
    assert "Grade timing and trainer/FIT delay" in shared


def test_comparison_legends_use_only_crank_lengths_and_individual_titles_include_crank():
    from src.exporters import comparison_crank_excel_bytes

    data = pd.concat([
        comparison_graph_export_frame(
            {"Condition A": sample_df()},
            {"Cadence (rpm)": "cadence"},
            alignment="Elapsed time",
        ),
        comparison_graph_export_frame(
            {"Condition B": sample_df()},
            {"Cadence (rpm)": "cadence"},
            alignment="Elapsed time",
        ),
    ], ignore_index=True)
    payload = comparison_crank_excel_bytes(
        data,
        ["Cadence (rpm)"],
        title="Crank labels",
        x_column="Grade (%)",
        condition_cranks={"Condition A": 135.0, "Condition B": 175.0},
    )
    charts = _chart_xml(payload)
    # First chart is the combined comparison. It should identify the lines only by crank length.
    assert "135 mm" in charts[0]
    assert "175 mm" in charts[0]
    assert "Condition A" not in charts[0]
    assert "Condition B" not in charts[0]
    # Per-crank chart titles include the crank length.
    assert any("Cadence (rpm) 135 mm" in xml for xml in charts[1:])
    assert any("Cadence (rpm) 175 mm" in xml for xml in charts[1:])


def test_individual_dual_axis_legend_keeps_both_variables_and_hides_grade_change():
    from src.exporters import comparison_crank_excel_bytes

    df = sample_df().copy()
    df["matched_gear_ratio"] = [2.1, 2.1, 2.0, 1.9, 1.9]
    data = comparison_graph_export_frame(
        {"A": df},
        {"Matched gear ratio": "matched_gear_ratio", "Cadence (rpm)": "cadence"},
        alignment="Elapsed time",
    )
    payload = comparison_crank_excel_bytes(
        data,
        ["Matched gear ratio", "Cadence (rpm)"],
        title="Legend audit",
        x_column="Grade (%)",
        condition_cranks={"A": 135.0},
        graph_pairs=[("Matched gear ratio", "Cadence (rpm)")],
    )
    charts = _chart_xml(payload)
    individual = next(xml for xml in charts if "Matched gear ratio + Cadence (rpm) 135 mm" in xml)
    assert "Matched gear ratio" in individual
    assert "Cadence (rpm)" in individual
    assert '<c:legendEntry><c:idx val="1"/><c:delete val="1"/></c:legendEntry>' in individual


def test_individual_crank_sheets_include_highlighted_raw_audit_table_to_right():
    from src.exporters import comparison_crank_excel_bytes

    df = sample_df().copy()
    df["crank_torque_Nm"] = [20, 21, 22, 23, 24]
    df["matched_gear_ratio"] = [2.1, 2.1, 2.0, 1.9, 1.9]
    raw = df.iloc[:4].copy()
    raw["Sad gear window"] = [False, True, True, False]
    raw["Sad trigger cadence"] = [False, False, True, False]
    raw["Happy gear window"] = [True, False, False, False]
    raw["Gear window classification"] = ["Happy gear", "Sad gear", "Sad gear", ""]
    data = comparison_graph_export_frame(
        {"A": df},
        {"Cadence (rpm)": "cadence"},
        alignment="Elapsed time",
    )
    payload = comparison_crank_excel_bytes(
        data,
        ["Cadence (rpm)"],
        title="Raw audit",
        x_column="Grade (%)",
        condition_cranks={"A": 135.0},
        raw_data_by_condition={"A": raw},
        source_data={"A": df},
    )
    with ZipFile(BytesIO(payload)) as zf:
        shared = zf.read("xl/sharedStrings.xml").decode("utf-8")
        styles = zf.read("xl/styles.xml").decode("utf-8").upper()
    assert "135 mm raw data with Sad / Happy windows" in shared
    assert "Crank torque (N*m)" in shared
    assert "Matched gear ratio" in shared
    assert "Classification" in shared
    assert "D9EAD3" in styles  # Happy
    assert "F4CCCC" in styles  # Sad
    assert "EA9999" in styles  # Trigger


def test_grade_change_rules_show_actual_time_labels_below_lines():
    df = sample_df().copy()
    df["crank_length_mm"] = 135.0
    data = single_graph_export_frame(
        df,
        {"Cadence (rpm)": "cadence", "Power (W)": "power"},
    )
    payload = graph_excel_bytes(
        data,
        ["Cadence (rpm)", "Power (W)"],
        title="Time label test",
        x_column="Grade (%)",
        source_data=df,
    )
    xml = _chart_xml(payload)[0]
    # The first sample of stage 2 is at 3.0 s in sample_df().
    assert "3.0 s" in xml
    assert '<c:dLblPos val="b"/>' in xml
    assert '<c:errBarType val="plus"/>' in xml
    assert "Cadence (rpm) + Power (W) 135 mm" in xml


def test_combined_crank_chart_title_and_grade_labels_include_all_cranks():
    from src.exporters import comparison_crank_excel_bytes

    a = sample_df().copy()
    b = sample_df().copy()
    b["elapsed_time_s"] = [0.0, 1.0, 2.0, 4.0, 5.0]
    data = pd.concat([
        comparison_graph_export_frame(
            {"A": a}, {"Cadence (rpm)": "cadence"}, alignment="Elapsed time"
        ),
        comparison_graph_export_frame(
            {"B": b}, {"Cadence (rpm)": "cadence"}, alignment="Elapsed time"
        ),
    ], ignore_index=True)
    payload = comparison_crank_excel_bytes(
        data,
        ["Cadence (rpm)"],
        title="Combined time labels",
        x_column="Grade (%)",
        condition_cranks={"A": 135.0, "B": 175.0},
    )
    combined = _chart_xml(payload)[0]
    assert "Cadence (rpm) 135 / 175 mm" in combined
    assert "135 mm: 3.0 s" in combined
    assert "175 mm: 4.0 s" in combined


def test_multi_sad_happy_summary_orders_variables_then_crank_length():
    from src.exporters import _ordered_multi_sad_happy_summary

    rows = []
    variables = [
        "Tangential pedal force", "Cadence", "Power", "Crank angular velocity",
        "Crank torque", "Speed",
    ]
    for condition in ["175 test", "135 test", "155 test"]:
        for variable in variables:
            rows.append({
                "Condition": condition,
                "Variable": variable,
                "Units": "u",
                "Sad gear windows": 2,
                "Sad gear mean": 1.0,
                "Sad gear SD": 0.1,
                "Happy gear windows": 3,
                "Happy gear mean": 2.0,
                "Happy gear SD": 0.2,
                "Sad - happy": -1.0,
            })
    frame = pd.DataFrame(rows)
    out = _ordered_multi_sad_happy_summary(
        frame,
        {"135 test": 135.0, "155 test": 155.0, "175 test": 175.0},
    )
    assert out["Variable"].tolist() == (
        ["Power"] * 3
        + ["Cadence"] * 3
        + ["Crank torque"] * 3
        + ["Crank angular velocity"] * 3
        + ["Tangential pedal force"] * 3
    )
    assert out["Crank length (mm)"].tolist() == [135.0, 155.0, 175.0] * 5
    assert "Speed" not in set(out["Variable"])


def test_multi_sad_happy_workbook_has_three_phase_sheets_plus_notes():
    from src.exporters import multi_sad_happy_comparison_excel_bytes

    base = pd.DataFrame({
        "Condition": ["135", "155", "175"] * 5,
        "Variable": sum(([name] * 3 for name in [
            "Power", "Cadence", "Crank torque", "Crank angular velocity", "Tangential pedal force"
        ]), []),
        "Units": ["u"] * 15,
        "Sad gear windows": [2] * 15,
        "Sad gear mean": list(range(15)),
        "Sad gear SD": [0.1] * 15,
        "Happy gear windows": [3] * 15,
        "Happy gear mean": list(range(15, 30)),
        "Happy gear SD": [0.2] * 15,
        "Sad - happy": [-1.0] * 15,
    })
    payload = multi_sad_happy_comparison_excel_bytes(
        {
            "Increasing grade": base,
            "Decreasing grade": base,
            "Whole trial": base,
        },
        condition_cranks={"135": 135.0, "155": 155.0, "175": 175.0},
    )
    with ZipFile(BytesIO(payload)) as zf:
        workbook_xml = zf.read("xl/workbook.xml").decode("utf-8")
    assert "Increasing grade" in workbook_xml
    assert "Decreasing grade" in workbook_xml
    assert "Whole trial" in workbook_xml
    assert "Analysis Notes" in workbook_xml
