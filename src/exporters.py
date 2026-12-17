from __future__ import annotations

from io import BytesIO
from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.multifile import add_stage_progress
from src.plot_utils import padded_axis_domain


BASE_EXPORT_COLUMNS = {
    "elapsed_time_s": "Time (s)",
    "stage_grade_percent": "Grade (%)",
    "stage_number": "Stage",
    "grade_phase": "Grade phase",
}

# Vega-Lite / Altair default categorical colors. Using the same palette makes
# multi-file Excel exports visually track the website comparison graph.
_ALTAIR_COLORS = [
    "#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B",
    "#EECA3B", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC",
]


def _protocol_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows assigned to the protocol, matching the plotted trace."""
    if "stage_number" not in df.columns:
        return df.iloc[0:0].copy()
    stage = pd.to_numeric(df["stage_number"], errors="coerce")
    return df.loc[stage.notna()].copy()


def single_graph_export_frame(
    df: pd.DataFrame,
    variables: Mapping[str, str],
    time_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Friendly export table for a single-file graph."""
    work = _protocol_rows(df)
    if time_range is not None and "elapsed_time_s" in work.columns:
        lo, hi = sorted((float(time_range[0]), float(time_range[1])))
        elapsed = pd.to_numeric(work["elapsed_time_s"], errors="coerce")
        work = work.loc[elapsed.between(lo, hi, inclusive="both")].copy()

    out = pd.DataFrame(index=work.index)
    for source, label in BASE_EXPORT_COLUMNS.items():
        if source in work.columns:
            if source == "grade_phase":
                out[label] = work[source].astype("string")
            else:
                out[label] = pd.to_numeric(work[source], errors="coerce")
    for label, column in variables.items():
        out[label] = pd.to_numeric(work.get(column), errors="coerce")
    return out.reset_index(drop=True)


def comparison_graph_export_frame(
    analyses: Mapping[str, pd.DataFrame],
    variables: Mapping[str, str],
    alignment: str,
    x_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Long-form export table for the multi-file comparison graph."""
    parts: list[pd.DataFrame] = []
    stage_aligned = str(alignment).startswith("Stage")
    for condition, df in analyses.items():
        work = add_stage_progress(df) if stage_aligned else df.copy()
        work = _protocol_rows(work)
        if x_range is not None:
            xcol = "stage_position" if stage_aligned else "elapsed_time_s"
            x = pd.to_numeric(work.get(xcol), errors="coerce")
            lo, hi = sorted((float(x_range[0]), float(x_range[1])))
            work = work.loc[x.between(lo, hi, inclusive="both")].copy()

        out = pd.DataFrame(index=work.index)
        out["Condition"] = str(condition)
        if stage_aligned:
            out["Protocol position"] = pd.to_numeric(work.get("stage_position"), errors="coerce")
        for source, label in BASE_EXPORT_COLUMNS.items():
            if source in work.columns:
                if source == "grade_phase":
                    out[label] = work[source].astype("string")
                else:
                    out[label] = pd.to_numeric(work[source], errors="coerce")
        for label, column in variables.items():
            out[label] = pd.to_numeric(work.get(column), errors="coerce")
        parts.append(out.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _excel_safe(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if pd.isna(value):
        return None
    return str(value)


def _website_axis_domain(values: pd.Series) -> tuple[float, float] | None:
    """Use the exact same Y-domain rule as the Streamlit/Altair graph."""
    return padded_axis_domain(pd.to_numeric(values, errors="coerce"))


def _grade_axis_labels(data: pd.DataFrame) -> list[str]:
    """Sparse grade labels at the midpoint of each contiguous stage segment."""
    if data.empty or "Stage" not in data.columns or "Grade (%)" not in data.columns:
        return [""] * len(data)

    stage = pd.to_numeric(data["Stage"], errors="coerce")
    grade = pd.to_numeric(data["Grade (%)"], errors="coerce")
    labels = [""] * len(data)

    # A new segment begins whenever stage number changes. This preserves the
    # 0,1,...,6,5,...,0 protocol order even though grades repeat.
    segment_start = 0
    for i in range(1, len(data) + 1):
        end_segment = i == len(data)
        if not end_segment:
            a, b = stage.iloc[i - 1], stage.iloc[i]
            end_segment = (pd.isna(a) != pd.isna(b)) or (pd.notna(a) and pd.notna(b) and not np.isclose(a, b))
        if end_segment:
            mid = segment_start + (i - segment_start - 1) // 2
            g = grade.iloc[mid]
            if pd.notna(g):
                labels[mid] = f"{float(g):g}%"
            segment_start = i
    return labels


def _pair_variables(variable_labels: list[str]) -> list[tuple[str, str | None]]:
    labels = list(variable_labels)
    return [(labels[i], labels[i + 1] if i + 1 < len(labels) else None) for i in range(0, len(labels), 2)]


def _series_rows(data: pd.DataFrame, condition_column: str | None):
    if condition_column and condition_column in data.columns:
        for condition in pd.unique(data[condition_column].dropna()):
            rows = np.flatnonzero(data[condition_column].astype(str).eq(str(condition)).to_numpy())
            if rows.size:
                yield str(condition), int(rows[0]) + 1, int(rows[-1]) + 1
    elif len(data):
        yield None, 1, len(data)


def _set_website_axis(chart, *, axis: str, label: str, domain: tuple[float, float] | None):
    cfg = {
        "name": label,
        "major_gridlines": {"visible": axis == "y"},
        "line": {"color": "#888888", "width": 1},
        "num_font": {"color": "#333333"},
        "name_font": {"color": "#333333", "bold": True},
    }
    if domain is not None:
        cfg["min"] = float(domain[0])
        cfg["max"] = float(domain[1])
    if axis == "y":
        chart.set_y_axis(cfg)
    else:
        # Secondary axis should not add another grid. It mirrors the website's
        # independent right-side scale.
        cfg["major_gridlines"] = {"visible": False}
        chart.set_y2_axis(cfg)


def graph_excel_bytes(
    data: pd.DataFrame,
    variable_labels: list[str],
    *,
    title: str,
    x_column: str,
    condition_column: str | None = None,
    graph_pairs: list[tuple[str, str | None]] | None = None,
) -> bytes:
    """Create a workbook with website-style dual-axis Excel charts.

    When graph_pairs is supplied, each tuple defines one requested graph:
    first variable = solid left axis, second variable = dashed right axis.
    This allows a variable such as gear ratio to be reused across several
    independent graphs. Without graph_pairs, variables are paired in selection
    order for backward compatibility. All charts use the same padded Y-axis
    domain calculation as the website.
    """
    import xlsxwriter

    output = BytesIO()
    workbook = xlsxwriter.Workbook(output, {"in_memory": True})
    data_ws = workbook.add_worksheet("Graph Data")
    charts_ws = workbook.add_worksheet("Charts")

    header_fmt = workbook.add_format({
        "bold": True,
        "font_color": "white",
        "bg_color": "#1F4E78",
        "border": 1,
        "align": "center",
    })
    info_fmt = workbook.add_format({"bold": True, "font_size": 14})
    note_fmt = workbook.add_format({"font_color": "#666666", "italic": True})
    num_fmt = workbook.add_format({"num_format": "0.000"})

    export_data = data.copy()
    if x_column == "Grade (%)":
        export_data["__Chart grade label"] = _grade_axis_labels(export_data)

    columns = list(export_data.columns)
    for col_idx, name in enumerate(columns):
        data_ws.write(0, col_idx, name, header_fmt)
    for row_idx, row in enumerate(export_data.itertuples(index=False, name=None), start=1):
        for col_idx, value in enumerate(row):
            clean = _excel_safe(value)
            if isinstance(clean, float):
                data_ws.write_number(row_idx, col_idx, clean, num_fmt)
            elif isinstance(clean, int):
                data_ws.write_number(row_idx, col_idx, clean)
            elif clean is None:
                data_ws.write_blank(row_idx, col_idx, None)
            else:
                data_ws.write(row_idx, col_idx, clean)

    data_ws.freeze_panes(1, 0)
    if len(export_data):
        data_ws.autofilter(0, 0, len(export_data), max(0, len(columns) - 1))
    for idx, name in enumerate(columns):
        width = min(max(len(str(name)) + 2, 12), 28)
        data_ws.set_column(idx, idx, width)
    if "__Chart grade label" in columns:
        helper_idx = columns.index("__Chart grade label")
        data_ws.set_column(helper_idx, helper_idx, None, None, {"hidden": True})

    charts_ws.write("A1", title, info_fmt)
    charts_ws.write("A2", "Selected variables: " + ", ".join(variable_labels))
    charts_ws.write("A3", f"X axis: {x_column}")
    charts_ws.write(
        "A4",
        "Charts mirror the website: solid line = left axis; dashed line = right axis; Y-axis limits use the same padded visible-data rule.",
        note_fmt,
    )

    if export_data.empty or x_column not in export_data.columns:
        workbook.close()
        return output.getvalue()

    col_index = {name: idx for idx, name in enumerate(columns)}
    valid_labels = [label for label in variable_labels if label in col_index]
    if graph_pairs is None:
        pairs = _pair_variables(valid_labels)
    else:
        pairs = [
            (left, right if right in col_index else None)
            for left, right in graph_pairs
            if left in col_index
        ]
    if not pairs:
        workbook.close()
        return output.getvalue()

    charts_ws.write("A5", "Requested graphs:", note_fmt)
    for pair_idx, (left, right) in enumerate(pairs, start=1):
        pair_text = left if right is None else f"{left} + {right}"
        charts_ws.write(4 + pair_idx, 0, f"Graph {pair_idx}: {pair_text}")

    category_column = "__Chart grade label" if x_column == "Grade (%)" else x_column
    category_idx = col_index[category_column]

    # Excel line charts use category positions. The sparse helper labels show
    # only one grade label per stage, matching the website's protocol-order axis.
    conditions = list(pd.unique(export_data[condition_column].dropna())) if condition_column and condition_column in export_data.columns else [None]
    color_by_condition = {
        str(condition): _ALTAIR_COLORS[i % len(_ALTAIR_COLORS)]
        for i, condition in enumerate(conditions)
        if condition is not None
    }

    for chart_idx, (left_var, right_var) in enumerate(pairs):
        chart = workbook.add_chart({"type": "line"})
        if x_column == "Grade (%)":
            # The grade-axis helper column is hidden to keep the Graph Data sheet tidy.
            # Excel otherwise hides chart categories sourced from hidden cells.
            chart.show_hidden_data()
        left_idx = col_index[left_var]
        right_idx = col_index[right_var] if right_var else None

        for condition, first, last in _series_rows(export_data, condition_column):
            color = color_by_condition.get(str(condition), _ALTAIR_COLORS[0])
            left_name = f"{condition} | {left_var}" if condition is not None else left_var
            chart.add_series({
                "name": left_name,
                "categories": ["Graph Data", first, category_idx, last, category_idx],
                "values": ["Graph Data", first, left_idx, last, left_idx],
                "line": {"color": color, "width": 2.0},
            })
            if right_idx is not None:
                right_name = f"{condition} | {right_var}" if condition is not None else right_var
                chart.add_series({
                    "name": right_name,
                    "categories": ["Graph Data", first, category_idx, last, category_idx],
                    "values": ["Graph Data", first, right_idx, last, right_idx],
                    "y2_axis": True,
                    "line": {"color": color, "width": 2.0, "dash_type": "dash"},
                })

        left_domain = _website_axis_domain(export_data[left_var])
        right_domain = _website_axis_domain(export_data[right_var]) if right_var else None
        _set_website_axis(chart, axis="y", label=left_var, domain=left_domain)
        if right_var:
            _set_website_axis(chart, axis="y2", label=right_var, domain=right_domain)

        if x_column == "Grade (%)":
            chart.set_x_axis({
                "name": "Grade (%)",
                "label_position": "low",
                "major_tick_mark": "none",
                "interval_unit": 1,
                "interval_tick": 1,
                "line": {"color": "#888888", "width": 1},
                "num_font": {"color": "#333333", "size": 10},
                "name_font": {"color": "#333333", "bold": True},
            })
        else:
            chart.set_x_axis({
                "name": x_column,
                "line": {"color": "#888888", "width": 1},
                "num_font": {"color": "#333333"},
                "name_font": {"color": "#333333", "bold": True},
            })

        chart_title = left_var if not right_var else f"{left_var} + {right_var}"
        chart.set_title({"name": chart_title})
        chart.set_legend({"position": "bottom"})
        chart.set_chartarea({"fill": {"color": "#FFFFFF"}, "border": {"none": True}})
        chart.set_plotarea({"fill": {"color": "#FFFFFF"}, "border": {"color": "#D9D9D9"}})
        chart.set_size({"width": 900, "height": 460})
        charts_ws.insert_chart(7 + len(pairs) + chart_idx * 24, 0, chart)

    workbook.close()
    return output.getvalue()


def tables_excel_bytes(tables: Mapping[str, pd.DataFrame], *, title: str | None = None) -> bytes:
    """Create a simple formatted workbook containing one worksheet per table."""
    import xlsxwriter

    output = BytesIO()
    workbook = xlsxwriter.Workbook(output, {"in_memory": True})
    header_fmt = workbook.add_format({
        "bold": True,
        "font_color": "white",
        "bg_color": "#1F4E78",
        "border": 1,
        "align": "center",
    })
    title_fmt = workbook.add_format({"bold": True, "font_size": 14})
    num_fmt = workbook.add_format({"num_format": "0.000"})

    used_names: set[str] = set()
    for table_name, frame in tables.items():
        base = str(table_name or "Table")[:31]
        sheet_name = base
        counter = 2
        while sheet_name in used_names:
            suffix = f" {counter}"
            sheet_name = (base[: 31 - len(suffix)] + suffix)[:31]
            counter += 1
        used_names.add(sheet_name)

        ws = workbook.add_worksheet(sheet_name)
        row_offset = 0
        if title:
            ws.write(0, 0, title, title_fmt)
            row_offset = 2

        data = frame.copy()
        columns = list(data.columns)
        for col_idx, name in enumerate(columns):
            ws.write(row_offset, col_idx, name, header_fmt)
        for row_idx, row in enumerate(data.itertuples(index=False, name=None), start=row_offset + 1):
            for col_idx, value in enumerate(row):
                clean = _excel_safe(value)
                if isinstance(clean, float):
                    ws.write_number(row_idx, col_idx, clean, num_fmt)
                elif isinstance(clean, int):
                    ws.write_number(row_idx, col_idx, clean)
                elif clean is None:
                    ws.write_blank(row_idx, col_idx, None)
                else:
                    ws.write(row_idx, col_idx, clean)
        ws.freeze_panes(row_offset + 1, 0)
        if len(data) and columns:
            ws.autofilter(row_offset, 0, row_offset + len(data), len(columns) - 1)
        for col_idx, name in enumerate(columns):
            values = data[name].astype("string").fillna("") if name in data.columns else pd.Series(dtype="string")
            max_len = max([len(str(name))] + [len(str(v)) for v in values.head(200)]) if len(values) else len(str(name))
            ws.set_column(col_idx, col_idx, min(max(max_len + 2, 12), 30))

    if not used_names:
        workbook.add_worksheet("Tables")
    workbook.close()
    return output.getvalue()


def raw_data_excel_bytes(data: pd.DataFrame, *, title: str = "Cycling FIT Lab Simple raw data") -> bytes:
    """Create a raw-data workbook with sample-level Sad/Happy window highlighting."""
    import xlsxwriter

    output = BytesIO()
    workbook = xlsxwriter.Workbook(output, {"in_memory": True})
    ws = workbook.add_worksheet("Raw Data")

    title_fmt = workbook.add_format({"bold": True, "font_size": 14})
    note_fmt = workbook.add_format({"font_color": "#666666", "italic": True})
    header_fmt = workbook.add_format({
        "bold": True,
        "font_color": "white",
        "bg_color": "#1F4E78",
        "border": 1,
        "align": "center",
    })
    normal_num = workbook.add_format({"num_format": "0.000"})
    happy_fmt = workbook.add_format({"bg_color": "#D9EAD3"})
    happy_num = workbook.add_format({"bg_color": "#D9EAD3", "num_format": "0.000"})
    sad_fmt = workbook.add_format({"bg_color": "#F4CCCC"})
    sad_num = workbook.add_format({"bg_color": "#F4CCCC", "num_format": "0.000"})
    happy_flag_fmt = workbook.add_format({"bg_color": "#B6D7A8", "bold": True})
    sad_flag_fmt = workbook.add_format({"bg_color": "#E6B8AF", "bold": True})

    ws.write("A1", title, title_fmt)
    ws.write("A2", "Happy gear window samples are green. Sad gear window samples are red. If a sample belongs to both, red row highlighting takes precedence and both flag columns remain TRUE.", note_fmt)

    start_row = 3
    columns = list(data.columns)
    for col_idx, name in enumerate(columns):
        ws.write(start_row, col_idx, name, header_fmt)

    sad_col = columns.index("Sad gear window") if "Sad gear window" in columns else None
    happy_col = columns.index("Happy gear window") if "Happy gear window" in columns else None

    for data_idx, row in enumerate(data.itertuples(index=False, name=None), start=start_row + 1):
        sad = bool(row[sad_col]) if sad_col is not None and row[sad_col] is not None else False
        happy = bool(row[happy_col]) if happy_col is not None and row[happy_col] is not None else False
        row_fmt = sad_fmt if sad else happy_fmt if happy else None
        row_num_fmt = sad_num if sad else happy_num if happy else normal_num
        for col_idx, value in enumerate(row):
            clean = _excel_safe(value)
            cell_fmt = row_fmt
            if col_idx == sad_col and sad:
                cell_fmt = sad_flag_fmt
            elif col_idx == happy_col and happy:
                cell_fmt = happy_flag_fmt
            if isinstance(clean, float):
                ws.write_number(data_idx, col_idx, clean, row_num_fmt if cell_fmt == row_fmt else cell_fmt)
            elif isinstance(clean, int) and not isinstance(clean, bool):
                ws.write_number(data_idx, col_idx, clean, cell_fmt)
            elif isinstance(clean, bool):
                ws.write_boolean(data_idx, col_idx, clean, cell_fmt)
            elif clean is None:
                ws.write_blank(data_idx, col_idx, None, cell_fmt)
            else:
                ws.write(data_idx, col_idx, clean, cell_fmt)

    ws.freeze_panes(start_row + 1, 0)
    if len(data) and columns:
        ws.autofilter(start_row, 0, start_row + len(data), len(columns) - 1)
    for col_idx, name in enumerate(columns):
        values = data[name].astype("string").fillna("") if name in data.columns else pd.Series(dtype="string")
        max_len = max([len(str(name))] + [len(str(v)) for v in values.head(250)]) if len(values) else len(str(name))
        ws.set_column(col_idx, col_idx, min(max(max_len + 2, 11), 28))

    workbook.close()
    return output.getvalue()
