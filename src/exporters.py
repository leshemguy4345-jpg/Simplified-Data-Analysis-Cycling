from __future__ import annotations

from io import BytesIO
from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.multifile import add_stage_progress


BASE_EXPORT_COLUMNS = {
    "elapsed_time_s": "Time (s)",
    "stage_grade_percent": "Grade (%)",
    "stage_number": "Stage",
    "grade_phase": "Grade phase",
}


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


def graph_excel_bytes(
    data: pd.DataFrame,
    variable_labels: list[str],
    *,
    title: str,
    x_column: str,
    condition_column: str | None = None,
) -> bytes:
    """Create an .xlsx workbook containing graph data and native Excel charts."""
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

    columns = list(data.columns)
    for col_idx, name in enumerate(columns):
        data_ws.write(0, col_idx, name, header_fmt)
    for row_idx, row in enumerate(data.itertuples(index=False, name=None), start=1):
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
    if len(data):
        data_ws.autofilter(0, 0, len(data), max(0, len(columns) - 1))
    for idx, name in enumerate(columns):
        width = min(max(len(str(name)) + 2, 12), 28)
        data_ws.set_column(idx, idx, width)

    charts_ws.write("A1", title, info_fmt)
    charts_ws.write("A2", "Selected variables: " + ", ".join(variable_labels))
    charts_ws.write("A3", f"X axis: {x_column}")
    charts_ws.write("A4", "Charts use the exact rows exported on the Graph Data sheet.", note_fmt)

    if data.empty or x_column not in data.columns:
        workbook.close()
        return output.getvalue()

    col_index = {name: idx for idx, name in enumerate(columns)}
    x_idx = col_index[x_column]
    variable_labels = [label for label in variable_labels if label in col_index]

    # Each selected variable gets its own chart so variables with different units/scales remain readable.
    for chart_idx, variable in enumerate(variable_labels):
        chart = workbook.add_chart({"type": "line"})
        value_idx = col_index[variable]
        if condition_column and condition_column in data.columns:
            for condition in pd.unique(data[condition_column].dropna()):
                mask = data[condition_column].astype(str).eq(str(condition))
                rows = np.flatnonzero(mask.to_numpy())
                if rows.size == 0:
                    continue
                first = int(rows[0]) + 1
                last = int(rows[-1]) + 1
                chart.add_series({
                    "name": str(condition),
                    "categories": ["Graph Data", first, x_idx, last, x_idx],
                    "values": ["Graph Data", first, value_idx, last, value_idx],
                    "line": {"width": 1.5},
                })
        else:
            first, last = 1, len(data)
            chart.add_series({
                "name": variable,
                "categories": ["Graph Data", first, x_idx, last, x_idx],
                "values": ["Graph Data", first, value_idx, last, value_idx],
                "line": {"width": 1.5},
            })

        chart.set_title({"name": variable})
        chart.set_x_axis({"name": x_column})
        chart.set_y_axis({"name": variable, "major_gridlines": {"visible": True}})
        chart.set_legend({"position": "bottom"})
        chart.set_size({"width": 720, "height": 340})
        row = 6 + (chart_idx // 2) * 18
        col = (chart_idx % 2) * 10
        charts_ws.insert_chart(row, col, chart)

    workbook.close()
    return output.getvalue()
