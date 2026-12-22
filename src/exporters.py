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


def _axis_decimal_places(label: str) -> int:
    """Preferred downloaded-chart axis precision for a variable label."""
    text = str(label).lower()
    one_decimal_terms = (
        "gear ratio",
        "torque",
        "angular velocity",
        "pedal path velocity",
        "cyclic velocity",
    )
    return 1 if any(term in text for term in one_decimal_terms) else 0


def _rounded_axis_domain(values: pd.Series, label: str) -> tuple[float, float] | None:
    """Round the website-style padded domain to clean export limits.

    Larger-scale variables use whole-number bounds. Smaller-scale variables
    such as gear ratio, torque, and angular velocity use one decimal place.
    """
    domain = _website_axis_domain(values)
    if domain is None:
        return None
    decimals = _axis_decimal_places(label)
    lo = round(float(domain[0]), decimals)
    hi = round(float(domain[1]), decimals)
    if lo >= hi:
        step = 1.0 if decimals == 0 else 0.1
        lo -= step
        hi += step
    return float(lo), float(hi)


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


def _grade_change_mask(data: pd.DataFrame, condition_column: str | None = None) -> np.ndarray:
    """Boolean mask for the first sample of each new stage.

    When multiple conditions are stacked in one export table, each condition is
    evaluated independently so the first row of a new condition is not mistaken
    for a grade change.
    """
    mask = np.zeros(len(data), dtype=bool)
    if data.empty or "Stage" not in data.columns:
        return mask

    def mark_rows(row_positions: np.ndarray) -> None:
        if row_positions.size == 0:
            return
        stage = pd.to_numeric(data.iloc[row_positions]["Stage"], errors="coerce").reset_index(drop=True)
        changed = stage.ne(stage.shift()) & stage.notna()
        if len(changed):
            changed.iloc[0] = False
        mask[row_positions] = changed.to_numpy(dtype=bool)

    if condition_column and condition_column in data.columns:
        values = data[condition_column].astype("string")
        for condition in pd.unique(values):
            rows = np.flatnonzero(values.eq(condition).fillna(False).to_numpy())
            mark_rows(rows)
    else:
        mark_rows(np.arange(len(data), dtype=int))
    return mask


def _write_grade_change_helper(
    worksheet,
    data: pd.DataFrame,
    *,
    column_idx: int,
    domain: tuple[float, float] | None,
    condition_column: str | None = None,
) -> tuple[int, float] | None:
    """Write hidden Y values used to draw grade-change error-bar rules."""
    if domain is None:
        return None
    mask = _grade_change_mask(data, condition_column)
    if not bool(mask.any()):
        return None

    low, high = map(float, domain)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return None
    midpoint = (low + high) / 2.0
    half_span = (high - low) / 2.0

    worksheet.write(0, column_idx, "__Grade change marker")
    for excel_row, is_change in enumerate(mask, start=1):
        if is_change:
            worksheet.write_number(excel_row, column_idx, midpoint)
        else:
            worksheet.write_blank(excel_row, column_idx, None)
    worksheet.set_column(column_idx, column_idx, None, None, {"hidden": True})
    return column_idx, half_span


def _add_grade_change_series(
    chart,
    *,
    data_sheet_name: str,
    first_row: int,
    last_row: int,
    category_idx: int,
    marker_column_idx: int,
    half_span: float,
) -> int:
    """Add vertical grade-change rules to an Excel line chart.

    A hidden helper series is plotted at the midpoint of the primary Y axis.
    Fixed Y-error bars extend from the axis minimum to maximum, producing true
    chart-bound vertical rules that stay aligned when the chart is resized.
    Returns the zero-based series index so it can be removed from the legend.
    """
    marker_series_index = len(chart.series)
    chart.add_series({
        "name": "Grade change",
        "categories": [data_sheet_name, first_row, category_idx, last_row, category_idx],
        "values": [data_sheet_name, first_row, marker_column_idx, last_row, marker_column_idx],
        "line": {"none": True},
        "marker": {"type": "none"},
        "y_error_bars": {
            "type": "fixed",
            "value": float(half_span),
            "end_style": 0,
            "line": {"color": "#777777", "width": 1.0},
        },
    })
    return marker_series_index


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
    decimals = _axis_decimal_places(label)
    cfg = {
        "name": label,
        "major_gridlines": {"visible": axis == "y"},
        "line": {"color": "#888888", "width": 1},
        "num_font": {"color": "#333333"},
        "name_font": {"color": "#333333", "bold": True},
        "num_format": "0.0" if decimals == 1 else "0",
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
        "Charts mirror the website: solid line = left axis; dashed line = right axis; vertical gray rules = grade changes; Y-axis limits use the same padded visible-data rule.",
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

    next_helper_col = len(columns)
    marker_source = next(_series_rows(export_data, condition_column), None)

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

        left_domain = _rounded_axis_domain(export_data[left_var], left_var)
        right_domain = _rounded_axis_domain(export_data[right_var], right_var) if right_var else None
        _set_website_axis(chart, axis="y", label=left_var, domain=left_domain)
        if right_var:
            _set_website_axis(chart, axis="y2", label=right_var, domain=right_domain)

        marker_legend_indices: list[int] = []
        if marker_source is not None:
            _condition, marker_first, marker_last = marker_source
            marker_helper = _write_grade_change_helper(
                data_ws, export_data, column_idx=next_helper_col, domain=left_domain,
                condition_column=condition_column,
            )
            if marker_helper is not None:
                marker_col, half_span = marker_helper
                marker_legend_indices.append(_add_grade_change_series(
                    chart, data_sheet_name="Graph Data", first_row=marker_first, last_row=marker_last,
                    category_idx=category_idx, marker_column_idx=marker_col, half_span=half_span,
                ))
                next_helper_col += 1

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
        legend_options = {"position": "bottom"}
        if marker_legend_indices:
            legend_options["delete_series"] = marker_legend_indices
        chart.set_legend(legend_options)
        chart.set_chartarea({"fill": {"color": "#FFFFFF"}, "border": {"none": True}})
        chart.set_plotarea({"fill": {"color": "#FFFFFF"}, "border": {"color": "#D9D9D9"}})
        chart.set_size({"width": 900, "height": 460})
        charts_ws.insert_chart(7 + len(pairs) + chart_idx * 24, 0, chart)

    workbook.close()
    return output.getvalue()


def _safe_excel_sheet_name(name: str, used: set[str]) -> str:
    """Return a unique Excel-safe worksheet name (<=31 chars)."""
    raw = str(name).strip() or "Sheet"
    for ch in '[]:*?/\\':
        raw = raw.replace(ch, '-')
    base = raw[:31]
    candidate = base
    i = 2
    while candidate.lower() in {x.lower() for x in used}:
        suffix = f"-{i}"
        candidate = (base[:31-len(suffix)] + suffix)[:31]
        i += 1
    used.add(candidate)
    return candidate


def comparison_crank_excel_bytes(
    data: pd.DataFrame,
    variable_labels: list[str],
    *,
    title: str,
    x_column: str,
    condition_column: str = "Condition",
    graph_pairs: list[tuple[str, str | None]] | None = None,
    condition_cranks: Mapping[str, float] | None = None,
) -> bytes:
    """Create a comparison workbook with one sheet per crank length.

    The first visible sheet compares every selected variable across conditions.
    Each following visible sheet corresponds to one condition/crank length and
    contains the requested website-style dual-axis graph pairs. A hidden data
    sheet supports all charts. Grade-axis labels use the same sparse stage
    labels on every sheet, so the individual crank sheets mirror the comparison
    sheet's 0 -> peak -> 0 protocol axis.
    """
    import xlsxwriter

    output = BytesIO()
    workbook = xlsxwriter.Workbook(output, {"in_memory": True})

    header_fmt = workbook.add_format({
        "bold": True, "font_color": "white", "bg_color": "#1F4E78",
        "border": 1, "align": "center",
    })
    info_fmt = workbook.add_format({"bold": True, "font_size": 14})
    note_fmt = workbook.add_format({"font_color": "#666666", "italic": True})
    num_fmt = workbook.add_format({"num_format": "0.000"})

    export_data = data.copy()
    if export_data.empty or condition_column not in export_data.columns:
        ws = workbook.add_worksheet("Comparison")
        ws.write("A1", title, info_fmt)
        ws.write("A3", "No comparison rows are available.", note_fmt)
        workbook.close()
        return output.getvalue()

    if x_column == "Grade (%)":
        export_data["__Chart grade label"] = _grade_axis_labels(export_data)

    columns = list(export_data.columns)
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

    # Unique variables in the order requested by the graph builder. The first
    # comparison sheet uses one chart per variable so crank lengths are easy to compare.
    comparison_variables: list[str] = []
    for left, right in pairs:
        for label in (left, right):
            if label and label not in comparison_variables:
                comparison_variables.append(label)
    for label in valid_labels:
        if label not in comparison_variables:
            comparison_variables.append(label)

    conditions = [str(x) for x in pd.unique(export_data[condition_column].dropna())]
    color_by_condition = {
        condition: _ALTAIR_COLORS[i % len(_ALTAIR_COLORS)]
        for i, condition in enumerate(conditions)
    }

    # Shared rounded Y-axis domains are calculated once from the full
    # comparison dataset, then reused on every individual crank sheet.
    # This makes visual differences between crank lengths directly comparable.
    shared_domains = {
        variable: _rounded_axis_domain(export_data[variable], variable)
        for variable in comparison_variables
        if variable in export_data.columns
    }

    used_sheet_names: set[str] = set()
    comparison_name = _safe_excel_sheet_name(f"{len(conditions)} Cranks", used_sheet_names)
    comparison_ws = workbook.add_worksheet(comparison_name)

    condition_sheet_names: dict[str, str] = {}
    crank_map = {str(k): float(v) for k, v in (condition_cranks or {}).items()}
    for condition in conditions:
        if condition in crank_map:
            crank = crank_map[condition]
            base = f"{crank:g}"
        else:
            base = condition
        condition_sheet_names[condition] = _safe_excel_sheet_name(base, used_sheet_names)
        workbook.add_worksheet(condition_sheet_names[condition])

    data_ws = workbook.add_worksheet(_safe_excel_sheet_name("Graph Data", used_sheet_names))

    # Data table lives on one hidden sheet. Charts explicitly include hidden data.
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
        data_ws.set_column(idx, idx, min(max(len(str(name)) + 2, 12), 28))
    if "__Chart grade label" in columns:
        helper_idx = columns.index("__Chart grade label")
        data_ws.set_column(helper_idx, helper_idx, None, None, {"hidden": True})
    data_ws.hide()

    category_column = "__Chart grade label" if x_column == "Grade (%)" else x_column
    category_idx = col_index.get(category_column)
    if category_idx is None:
        workbook.close()
        return output.getvalue()

    def set_x_axis(chart):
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

    def style_chart(chart, chart_title: str, marker_legend_indices: list[int] | None = None):
        chart.set_title({"name": chart_title})
        legend_options = {"position": "top"}
        if marker_legend_indices:
            legend_options["delete_series"] = marker_legend_indices
        chart.set_legend(legend_options)
        chart.set_chartarea({"fill": {"color": "#FFFFFF"}, "border": {"none": True}})
        chart.set_plotarea({"fill": {"color": "#FFFFFF"}, "border": {"color": "#D9D9D9"}})
        chart.set_size({"width": 820, "height": 430})
        chart.show_hidden_data()
        set_x_axis(chart)

    # First sheet: one comparison chart per variable, with one line per crank/condition.
    comparison_ws.write("A1", title, info_fmt)
    comparison_ws.write("A2", "Comparison across crank lengths")
    comparison_ws.write("A3", f"X axis: {x_column}")
    comparison_ws.write("A4", "Each chart overlays all crank-length conditions for one variable. Vertical gray rules mark grade changes.", note_fmt)

    next_helper_col = len(columns)
    comparison_marker_source = next(_series_rows(export_data, condition_column), None)

    for chart_idx, variable in enumerate(comparison_variables):
        chart = workbook.add_chart({"type": "line"})
        var_idx = col_index[variable]
        for condition, first, last in _series_rows(export_data, condition_column):
            if condition is None:
                continue
            chart.add_series({
                "name": str(condition),
                "categories": [data_ws.name, first, category_idx, last, category_idx],
                "values": [data_ws.name, first, var_idx, last, var_idx],
                "line": {"color": color_by_condition[str(condition)], "width": 2.0},
            })
        variable_domain = shared_domains.get(variable)
        _set_website_axis(chart, axis="y", label=variable, domain=variable_domain)
        marker_legend_indices: list[int] = []
        if comparison_marker_source is not None:
            _condition, marker_first, marker_last = comparison_marker_source
            marker_helper = _write_grade_change_helper(
                data_ws, export_data, column_idx=next_helper_col, domain=variable_domain,
                condition_column=condition_column,
            )
            if marker_helper is not None:
                marker_col, half_span = marker_helper
                marker_legend_indices.append(_add_grade_change_series(
                    chart, data_sheet_name=data_ws.name, first_row=marker_first, last_row=marker_last,
                    category_idx=category_idx, marker_column_idx=marker_col, half_span=half_span,
                ))
                next_helper_col += 1
        style_chart(chart, variable, marker_legend_indices)
        row = 7 + (chart_idx // 2) * 23
        col = 0 if chart_idx % 2 == 0 else 13
        comparison_ws.insert_chart(row, col, chart)

    # Individual sheets: requested dual-axis graph pairs for that crank length.
    for condition in conditions:
        ws = workbook.worksheets().get_by_name(condition_sheet_names[condition]) if False else None
        # XlsxWriter does not expose a name lookup helper consistently, so retain the
        # worksheet object from workbook.worksheets() by matching its name.
        ws = next(sheet for sheet in workbook.worksheets() if sheet.name == condition_sheet_names[condition])
        subset = export_data.loc[export_data[condition_column].astype(str).eq(condition)].copy()
        if subset.empty:
            continue
        rows = np.flatnonzero(export_data[condition_column].astype(str).eq(condition).to_numpy())
        first = int(rows[0]) + 1
        last = int(rows[-1]) + 1

        crank_text = f"{crank_map[condition]:g} mm" if condition in crank_map else condition
        ws.write("A1", f"Crank length: {crank_text}", info_fmt)
        ws.write("A2", f"Condition: {condition}")
        ws.write("A3", f"X axis: {x_column}")
        ws.write("A4", "Solid line = left axis; dashed line = right axis; vertical gray rules = grade changes.", note_fmt)

        for chart_idx, (left_var, right_var) in enumerate(pairs):
            chart = workbook.add_chart({"type": "line"})
            left_idx = col_index[left_var]
            chart.add_series({
                "name": left_var,
                "categories": [data_ws.name, first, category_idx, last, category_idx],
                "values": [data_ws.name, first, left_idx, last, left_idx],
                "line": {"color": "#4C78A8", "width": 2.0},
            })
            if right_var:
                right_idx = col_index[right_var]
                chart.add_series({
                    "name": right_var,
                    "categories": [data_ws.name, first, category_idx, last, category_idx],
                    "values": [data_ws.name, first, right_idx, last, right_idx],
                    "y2_axis": True,
                    "line": {"color": "#E45756", "width": 2.0, "dash_type": "dash"},
                })
            left_domain = shared_domains.get(left_var)
            _set_website_axis(chart, axis="y", label=left_var, domain=left_domain)
            if right_var:
                _set_website_axis(chart, axis="y2", label=right_var, domain=shared_domains.get(right_var))
            marker_legend_indices: list[int] = []
            marker_helper = _write_grade_change_helper(
                data_ws, export_data, column_idx=next_helper_col, domain=left_domain,
                condition_column=condition_column,
            )
            if marker_helper is not None:
                marker_col, half_span = marker_helper
                marker_legend_indices.append(_add_grade_change_series(
                    chart, data_sheet_name=data_ws.name, first_row=first, last_row=last,
                    category_idx=category_idx, marker_column_idx=marker_col, half_span=half_span,
                ))
                next_helper_col += 1
            chart_title = left_var if not right_var else f"{left_var} + {right_var}"
            style_chart(chart, chart_title, marker_legend_indices)
            ws.insert_chart(5 + chart_idx * 23, 1, chart)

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
    trigger_fmt = workbook.add_format({"bg_color": "#EA9999"})
    trigger_num = workbook.add_format({"bg_color": "#EA9999", "num_format": "0.000"})
    happy_flag_fmt = workbook.add_format({"bg_color": "#B6D7A8", "bold": True})
    sad_flag_fmt = workbook.add_format({"bg_color": "#E6B8AF", "bold": True})
    trigger_flag_fmt = workbook.add_format({"bg_color": "#CC6666", "bold": True})

    ws.write("A1", title, title_fmt)
    ws.write("A2", "Happy gear window samples are green. Sad gear samples are light red. The 1-second trigger cadence inside each Sad window is darker red. If windows overlap, Sad/trigger highlighting takes precedence and all flag columns remain TRUE.", note_fmt)

    start_row = 3
    columns = list(data.columns)
    for col_idx, name in enumerate(columns):
        ws.write(start_row, col_idx, name, header_fmt)

    sad_col = columns.index("Sad gear window") if "Sad gear window" in columns else None
    trigger_col = columns.index("Sad trigger cadence") if "Sad trigger cadence" in columns else None
    happy_col = columns.index("Happy gear window") if "Happy gear window" in columns else None

    for data_idx, row in enumerate(data.itertuples(index=False, name=None), start=start_row + 1):
        sad = bool(row[sad_col]) if sad_col is not None and row[sad_col] is not None else False
        trigger = bool(row[trigger_col]) if trigger_col is not None and row[trigger_col] is not None else False
        happy = bool(row[happy_col]) if happy_col is not None and row[happy_col] is not None else False
        row_fmt = trigger_fmt if trigger else sad_fmt if sad else happy_fmt if happy else None
        row_num_fmt = trigger_num if trigger else sad_num if sad else happy_num if happy else normal_num
        for col_idx, value in enumerate(row):
            clean = _excel_safe(value)
            cell_fmt = row_fmt
            if col_idx == trigger_col and trigger:
                cell_fmt = trigger_flag_fmt
            elif col_idx == sad_col and sad:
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
