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
    """Write hidden Y values used to draw grade-change error-bar rules.

    The helper points sit just above the primary-axis minimum. A positive-only
    error bar rises almost to the axis maximum, which gives us a vertical rule
    while leaving the helper point near the bottom for its time label.
    """
    if domain is None:
        return None
    mask = _grade_change_mask(data, condition_column)
    if not bool(mask.any()):
        return None

    low, high = map(float, domain)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return None
    span = high - low
    marker_y = low + 0.015 * span
    positive_span = high - marker_y

    worksheet.write(0, column_idx, "__Grade change marker")
    for excel_row, is_change in enumerate(mask, start=1):
        if is_change:
            worksheet.write_number(excel_row, column_idx, marker_y)
        else:
            worksheet.write_blank(excel_row, column_idx, None)
    worksheet.set_column(column_idx, column_idx, None, None, {"hidden": True})
    return column_idx, positive_span


def _grade_change_time_labels(
    data: pd.DataFrame,
    *,
    first_row: int,
    last_row: int,
    condition_column: str | None = None,
    crank_map: Mapping[str, float] | None = None,
    combine_conditions: bool = False,
) -> list[dict | None]:
    """Return custom Excel data labels for grade-change helper points.

    ``first_row``/``last_row`` use the same one-based worksheet data rows as
    the chart series. Labels are the actual elapsed time at the first sample of
    the new stage. On the combined crank sheet, all crank-specific times are
    stacked into one label at the shared stage boundary.
    """
    if data.empty or "Stage" not in data.columns or "Time (s)" not in data.columns:
        return [None] * max(0, last_row - first_row + 1)

    start = max(0, int(first_row) - 1)
    stop = min(len(data), int(last_row))
    subset = data.iloc[start:stop].copy()
    if subset.empty:
        return []

    whole_mask = _grade_change_mask(data, condition_column)
    local_mask = whole_mask[start:stop]
    labels: list[dict | None] = [None] * len(subset)
    crank_lookup = {str(k): float(v) for k, v in (crank_map or {}).items()}

    for local_idx, is_change in enumerate(local_mask):
        if not bool(is_change):
            continue
        row = subset.iloc[local_idx]
        stage_value = pd.to_numeric(pd.Series([row.get("Stage")]), errors="coerce").iloc[0]
        if pd.isna(stage_value):
            continue

        label_text: str | None = None
        if combine_conditions and condition_column and condition_column in data.columns:
            lines: list[str] = []
            stage_num = float(stage_value)
            for condition in pd.unique(data[condition_column].dropna()):
                cond = str(condition)
                cond_rows = data.loc[
                    data[condition_column].astype(str).eq(cond)
                    & pd.to_numeric(data["Stage"], errors="coerce").eq(stage_num)
                ]
                if cond_rows.empty:
                    continue
                time_value = pd.to_numeric(cond_rows["Time (s)"], errors="coerce").dropna()
                if time_value.empty:
                    continue
                prefix = f"{crank_lookup[cond]:g} mm" if cond in crank_lookup else cond
                lines.append(f"{prefix}: {float(time_value.iloc[0]):.1f} s")
            if lines:
                label_text = "\n".join(lines)
        else:
            time_value = pd.to_numeric(pd.Series([row.get("Time (s)")]), errors="coerce").iloc[0]
            if pd.notna(time_value):
                label_text = f"{float(time_value):.1f} s"

        if label_text:
            labels[local_idx] = {
                "value": label_text,
                "position": "below",
                "font": {"size": 7, "color": "#666666"},
            }
    return labels


def _add_grade_change_series(
    chart,
    *,
    data_sheet_name: str,
    first_row: int,
    last_row: int,
    category_idx: int,
    marker_column_idx: int,
    positive_span: float,
    time_labels: list[dict | None] | None = None,
) -> int:
    """Add vertical grade-change rules and bottom time labels to an Excel chart."""
    # XlsxWriter serializes primary-axis series before secondary-axis series,
    # regardless of the order in which they were added. Legend entry indexes
    # follow that serialized order. Since the grade-change helper is a primary
    # axis series, its legend index is the number of existing primary-axis
    # series, not simply len(chart.series).
    marker_series_index = sum(1 for series in chart.series if not series.get("y2_axis"))
    options = {
        "name": "Grade change",
        "categories": [data_sheet_name, first_row, category_idx, last_row, category_idx],
        "values": [data_sheet_name, first_row, marker_column_idx, last_row, marker_column_idx],
        "line": {"none": True},
        "marker": {"type": "none"},
        "y_error_bars": {
            "type": "fixed",
            "value": float(positive_span),
            "direction": "plus",
            "end_style": 0,
            "line": {"color": "#777777", "width": 1.0},
        },
    }
    if time_labels and any(label is not None for label in time_labels):
        options["data_labels"] = {
            "custom": time_labels,
            "position": "below",
            "font": {"size": 7, "color": "#666666"},
        }
    chart.add_series(options)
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



def _first_context_value(df: pd.DataFrame, column: str):
    if column not in df.columns or df.empty:
        return None
    values = df[column].dropna()
    if values.empty:
        return None
    return values.iloc[0]


def _analysis_note_rows(
    context: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
) -> tuple[list[tuple[str, str]], list[dict[str, object]]]:
    """Return methodology notes and per-file analysis metadata for Excel exports."""
    notes = [
        (
            "Protocol",
            "Laboratory protocol is 13 x 60-second stages with grade sequence 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0 percent unless the app settings indicate otherwise.",
        ),
        (
            "Happy gear",
            "Happy gear is the final 5 seconds immediately before each scheduled 60-second stage boundary on the nominal protocol clock. It represents the settled pre-transition state and intentionally does not move with FIT-refined grade timing.",
        ),
        (
            "Sad gear - isolated shift",
            "For an isolated qualifying shift, the app searches up to 7 seconds before the shift, without crossing the current stage start or a previous shift. Increasing grade uses the contiguous 3 seconds with the lowest mean cadence; decreasing grade uses the contiguous 3 seconds with the highest mean cadence. All Sad variables are averaged over that selected 3-second interval.",
        ),
        (
            "Sad gear - shift cluster",
            "If another shift follows strictly less than 7 seconds after the first shift, the shifts are treated as one gear-search decision anchored to the first shift. The app searches the 3 seconds before that first shift and selects the most extreme contiguous 1-second cadence interval: lowest during increasing grade, highest during decreasing grade. All Sad variables for that clustered decision are averaged over the selected 1-second interval.",
        ),
        (
            "Trigger cadence",
            "Trigger cadence is the most extreme contiguous 1-second cadence inside the selected Sad interval. For a clustered decision, the Sad interval itself is already 1 second, so Sad cadence and trigger cadence refer to the same interval.",
        ),
        (
            "Calculated gear ratio",
            "Calculated gear ratio is derived from wheel speed and cadence: gear ratio = 60 x speed_m_per_s / (wheel_circumference_m x cadence_rpm). It is undefined when cadence is zero or invalid.",
        ),
        (
            "Matched gear ratio",
            "Matched gear ratio maps the calculated ratio to a physically available chainring/cassette ratio. The inference is stateful: it prefers staying on the current front ring, allows normal rear-cog shifts, prevents implausible front-ring jumps, and constrains front-ring progression to smaller rings as grade rises and larger rings as grade falls. It is an inferred drivetrain state, not a direct measurement of chainring/cog position.",
        ),
        (
            "Gear shifts",
            "Shift labels are based on stable inferred gear states and local matched-gear labels. Rapid follow-up shifts are retained in raw shift history but can be grouped into one Sad decision according to the <7-second cluster rule.",
        ),
        (
            "Grade identification",
            "The FIT grade channel is smoothed and calibrated to the known protocol range. Near each expected 60-second boundary, the app fits the recorded grade response to locate the transition. Protocol stage grades remain the known laboratory targets rather than the raw FIT grade values.",
        ),
        (
            "Grade timing and trainer/FIT delay",
            "When automatic grade-delay correction is enabled, the app estimates the systematic timing offset of FIT-grade responses across the file using the median detected boundary offset, then subtracts that delay from detected transitions while preserving relative early/late transitions. When disabled, the manually entered grade-channel delay is used. Vertical grade-change rules use the corrected/refined stage boundaries.",
        ),
        (
            "Crank torque and angular velocity",
            "Crank angular velocity = 2*pi*(cadence/60). Crank torque = power / crank angular velocity. Samples with zero or invalid cadence remain undefined for division-based mechanical variables.",
        ),
        (
            "Raw-data highlighting",
            "Happy samples are green, Sad samples are light red, and the 1-second trigger cadence is darker red. Sad/trigger highlighting takes precedence visually if classifications overlap; the Boolean audit columns remain available.",
        ),
        (
            "Interpretation note",
            "Cadence is used to select Sad windows, so Sad-versus-Happy cadence differences are partly selection-driven by design. Other biomechanical variables measured in those cadence-defined windows should be interpreted as values associated with the selected cadence state.",
        ),
    ]

    if context is None:
        return notes, []
    if isinstance(context, pd.DataFrame):
        frames = {"Ride": context}
    else:
        frames = {str(k): v for k, v in context.items() if isinstance(v, pd.DataFrame)}

    meta_rows: list[dict[str, object]] = []
    for condition, df in frames.items():
        if df.empty:
            continue
        row: dict[str, object] = {"Condition": condition}
        mappings = [
            ("Crank length (mm)", "crank_length_mm"),
            ("Wheel circumference (mm)", "wheel_circumference_mm"),
            ("Chainrings", "chainring_teeth_config"),
            ("Cassette", "cassette_teeth_config"),
            ("Grade source", "grade_source"),
            ("Grade delay used (s)", "protocol_grade_lag_s_used"),
            ("Automatic grade delay", "protocol_grade_lag_auto"),
            ("Grade transition MAD (s)", "protocol_grade_lag_mad_s"),
            ("Refined grade boundaries", "protocol_boundaries_refined"),
        ]
        for label, column in mappings:
            row[label] = _first_context_value(df, column)
        meta_rows.append(row)
    return notes, meta_rows


def _add_analysis_notes_sheet(
    workbook,
    context: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
    *,
    used_names: set[str] | None = None,
) -> None:
    """Add a readable methodology sheet without changing the workbook's first sheet."""
    if used_names is None:
        name = "Analysis Notes"
    else:
        name = _safe_excel_sheet_name("Analysis Notes", used_names)
    ws = workbook.add_worksheet(name)
    title_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#1F4E78"})
    section_fmt = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#1F4E78", "border": 1})
    topic_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1, "valign": "top"})
    text_fmt = workbook.add_format({"text_wrap": True, "valign": "top", "border": 1})
    value_fmt = workbook.add_format({"valign": "top", "border": 1})

    notes, metadata = _analysis_note_rows(context)
    ws.write("A1", "Cycling FIT Lab Simple - Analysis Notes", title_fmt)
    ws.write("A3", "Method", section_fmt)
    ws.write("B3", "Definition / implementation", section_fmt)
    row = 3
    for topic, explanation in notes:
        ws.write(row, 0, topic, topic_fmt)
        ws.write(row, 1, explanation, text_fmt)
        row += 1

    if metadata:
        row += 1
        headers = list(metadata[0].keys())
        ws.write(row, 0, "Per-file analysis settings", title_fmt)
        row += 1
        for col, header in enumerate(headers):
            ws.write(row, col, header, section_fmt)
        row += 1
        for item in metadata:
            for col, header in enumerate(headers):
                clean = _excel_safe(item.get(header))
                if isinstance(clean, float):
                    ws.write_number(row, col, clean, value_fmt)
                elif isinstance(clean, int) and not isinstance(clean, bool):
                    ws.write_number(row, col, clean, value_fmt)
                elif isinstance(clean, bool):
                    ws.write_boolean(row, col, clean, value_fmt)
                elif clean is None:
                    ws.write_blank(row, col, None, value_fmt)
                else:
                    ws.write(row, col, clean, value_fmt)
            row += 1

    ws.set_column(0, 0, 28)
    ws.set_column(1, 1, 110)
    if metadata:
        ws.set_column(2, max(2, len(metadata[0]) - 1), 22)
    ws.freeze_panes(3, 0)


def _write_highlighted_raw_table(
    workbook,
    worksheet,
    raw: pd.DataFrame,
    *,
    start_row: int,
    start_col: int,
    title: str,
) -> None:
    """Write the compact audit table requested beside each crank's charts."""
    title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1F4E78"})
    header_fmt = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#1F4E78", "border": 1, "align": "center"})
    normal_num = workbook.add_format({"num_format": "0.000", "border": 1})
    normal_text = workbook.add_format({"border": 1})
    happy_num = workbook.add_format({"bg_color": "#D9EAD3", "num_format": "0.000", "border": 1})
    happy_text = workbook.add_format({"bg_color": "#D9EAD3", "border": 1})
    sad_num = workbook.add_format({"bg_color": "#F4CCCC", "num_format": "0.000", "border": 1})
    sad_text = workbook.add_format({"bg_color": "#F4CCCC", "border": 1})
    trigger_num = workbook.add_format({"bg_color": "#EA9999", "num_format": "0.000", "border": 1})
    trigger_text = workbook.add_format({"bg_color": "#EA9999", "border": 1})

    requested = [
        ("elapsed_time_s", "Time (s)"),
        ("stage_grade_percent", "Grade (%)"),
        ("cadence", "Cadence (rpm)"),
        ("crank_torque_Nm", "Crank torque (N*m)"),
        ("matched_gear_ratio", "Matched gear ratio"),
        ("Sad gear window", "Sad gear"),
        ("Sad trigger cadence", "Trigger"),
        ("Happy gear window", "Happy gear"),
        ("Gear window classification", "Classification"),
    ]
    cols = [(source, label) for source, label in requested if source in raw.columns]
    worksheet.write(start_row, start_col, title, title_fmt)
    header_row = start_row + 1
    for j, (_source, label) in enumerate(cols):
        worksheet.write(header_row, start_col + j, label, header_fmt)

    for i, (_, record) in enumerate(raw.iterrows(), start=header_row + 1):
        sad = bool(record.get("Sad gear window", False))
        trigger = bool(record.get("Sad trigger cadence", False))
        happy = bool(record.get("Happy gear window", False))
        if trigger:
            num_fmt, text_fmt = trigger_num, trigger_text
        elif sad:
            num_fmt, text_fmt = sad_num, sad_text
        elif happy:
            num_fmt, text_fmt = happy_num, happy_text
        else:
            num_fmt, text_fmt = normal_num, normal_text
        for j, (source, _label) in enumerate(cols):
            clean = _excel_safe(record.get(source))
            if isinstance(clean, float):
                worksheet.write_number(i, start_col + j, clean, num_fmt)
            elif isinstance(clean, int) and not isinstance(clean, bool):
                worksheet.write_number(i, start_col + j, clean, num_fmt)
            elif isinstance(clean, bool):
                worksheet.write_boolean(i, start_col + j, clean, text_fmt)
            elif clean is None:
                worksheet.write_blank(i, start_col + j, None, text_fmt)
            else:
                worksheet.write(i, start_col + j, clean, text_fmt)

    for j, (_source, label) in enumerate(cols):
        width = 13
        if label in {"Crank torque (N*m)", "Matched gear ratio", "Classification"}:
            width = 19
        worksheet.set_column(start_col + j, start_col + j, width)


def _single_crank_title_suffix(source_data: pd.DataFrame | Mapping[str, pd.DataFrame] | None) -> str:
    """Return one crank-length suffix when the source represents one crank."""
    frames: list[pd.DataFrame] = []
    if isinstance(source_data, pd.DataFrame):
        frames = [source_data]
    elif isinstance(source_data, Mapping):
        frames = [frame for frame in source_data.values() if isinstance(frame, pd.DataFrame)]
    values: list[float] = []
    for frame in frames:
        if "crank_length_mm" not in frame.columns:
            continue
        nums = pd.to_numeric(frame["crank_length_mm"], errors="coerce").dropna().unique()
        values.extend(float(v) for v in nums if np.isfinite(v))
    unique = sorted(set(values))
    return f" {unique[0]:g} mm" if len(unique) == 1 else ""


def graph_excel_bytes(
    data: pd.DataFrame,
    variable_labels: list[str],
    *,
    title: str,
    x_column: str,
    condition_column: str | None = None,
    graph_pairs: list[tuple[str, str | None]] | None = None,
    source_data: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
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
        "Charts mirror the website: solid line = left axis; dashed line = right axis; vertical gray rules = grade changes; time labels below the rules are the actual elapsed grade-change times; Y-axis limits use the same padded visible-data rule.",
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
                marker_col, positive_span = marker_helper
                time_labels = _grade_change_time_labels(
                    export_data, first_row=marker_first, last_row=marker_last,
                    condition_column=condition_column,
                )
                marker_legend_indices.append(_add_grade_change_series(
                    chart, data_sheet_name="Graph Data", first_row=marker_first, last_row=marker_last,
                    category_idx=category_idx, marker_column_idx=marker_col,
                    positive_span=positive_span, time_labels=time_labels,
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

        pair_title = left_var if not right_var else f"{left_var} + {right_var}"
        chart_title = f"{pair_title}{_single_crank_title_suffix(source_data)}"
        chart.set_title({"name": chart_title})
        legend_options = {"position": "bottom"}
        if marker_legend_indices:
            legend_options["delete_series"] = marker_legend_indices
        chart.set_legend(legend_options)
        chart.set_chartarea({"fill": {"color": "#FFFFFF"}, "border": {"none": True}})
        chart.set_plotarea({"fill": {"color": "#FFFFFF"}, "border": {"color": "#D9D9D9"}})
        chart.set_size({"width": 900, "height": 460})
        charts_ws.insert_chart(7 + len(pairs) + chart_idx * 24, 0, chart)

    _add_analysis_notes_sheet(workbook, source_data)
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
    raw_data_by_condition: Mapping[str, pd.DataFrame] | None = None,
    source_data: Mapping[str, pd.DataFrame] | None = None,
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
    comparison_ws.write("A4", "Each chart overlays all crank-length conditions for one variable. Vertical gray rules mark grade changes; labels below them show the actual elapsed change times for each crank.", note_fmt)

    next_helper_col = len(columns)
    comparison_marker_source = next(_series_rows(export_data, condition_column), None)

    for chart_idx, variable in enumerate(comparison_variables):
        chart = workbook.add_chart({"type": "line"})
        var_idx = col_index[variable]
        for condition, first, last in _series_rows(export_data, condition_column):
            if condition is None:
                continue
            series_name = (
                f"{crank_map[str(condition)]:g} mm"
                if str(condition) in crank_map
                else str(condition)
            )
            chart.add_series({
                "name": series_name,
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
                marker_col, positive_span = marker_helper
                time_labels = _grade_change_time_labels(
                    export_data, first_row=marker_first, last_row=marker_last,
                    condition_column=condition_column, crank_map=crank_map, combine_conditions=True,
                )
                marker_legend_indices.append(_add_grade_change_series(
                    chart, data_sheet_name=data_ws.name, first_row=marker_first, last_row=marker_last,
                    category_idx=category_idx, marker_column_idx=marker_col,
                    positive_span=positive_span, time_labels=time_labels,
                ))
                next_helper_col += 1
        combined_cranks = " / ".join(f"{crank_map[c]:g}" for c in conditions if c in crank_map)
        combined_suffix = f" {combined_cranks} mm" if combined_cranks else ""
        style_chart(chart, f"{variable}{combined_suffix}", marker_legend_indices)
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
        ws.write("A4", "Solid line = left axis; dashed line = right axis; vertical gray rules = grade changes; labels below them show actual elapsed change times.", note_fmt)
        if raw_data_by_condition and condition in raw_data_by_condition:
            _write_highlighted_raw_table(
                workbook, ws, raw_data_by_condition[condition],
                start_row=0, start_col=15,
                title=f"{crank_text} raw data with Sad / Happy windows",
            )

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
                marker_col, positive_span = marker_helper
                time_labels = _grade_change_time_labels(
                    export_data, first_row=first, last_row=last, condition_column=condition_column,
                )
                marker_legend_indices.append(_add_grade_change_series(
                    chart, data_sheet_name=data_ws.name, first_row=first, last_row=last,
                    category_idx=category_idx, marker_column_idx=marker_col,
                    positive_span=positive_span, time_labels=time_labels,
                ))
                next_helper_col += 1
            pair_title = left_var if not right_var else f"{left_var} + {right_var}"
            chart_title = f"{pair_title} {crank_text}"
            style_chart(chart, chart_title, marker_legend_indices)
            ws.insert_chart(5 + chart_idx * 23, 1, chart)

    _add_analysis_notes_sheet(workbook, source_data, used_names=used_sheet_names)
    workbook.close()
    return output.getvalue()


MULTI_SAD_HAPPY_VARIABLE_ORDER = [
    "Power",
    "Cadence",
    "Crank torque",
    "Crank angular velocity",
    "Tangential pedal force",
]


def _ordered_multi_sad_happy_summary(
    frame: pd.DataFrame,
    condition_cranks: Mapping[str, float],
) -> pd.DataFrame:
    """Filter and order a multi-file Sad/Happy summary for crank comparison."""
    columns = [
        "Variable",
        "Crank length (mm)",
        "Units",
        "Sad gear windows",
        "Sad gear mean",
        "Sad gear SD",
        "Happy gear windows",
        "Happy gear mean",
        "Happy gear SD",
        "Sad - happy",
    ]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns)

    work = frame.copy()
    if "Variable" not in work.columns or "Condition" not in work.columns:
        return pd.DataFrame(columns=columns)

    work = work.loc[work["Variable"].isin(MULTI_SAD_HAPPY_VARIABLE_ORDER)].copy()
    work["Crank length (mm)"] = pd.to_numeric(
        work["Condition"].astype(str).map({str(k): float(v) for k, v in condition_cranks.items()}),
        errors="coerce",
    )
    order = {name: idx for idx, name in enumerate(MULTI_SAD_HAPPY_VARIABLE_ORDER)}
    work["__variable_order"] = work["Variable"].map(order)
    work = work.sort_values(
        ["__variable_order", "Crank length (mm)", "Condition"],
        kind="stable",
        na_position="last",
    )
    for col in columns:
        if col not in work.columns:
            work[col] = np.nan
    return work[columns].reset_index(drop=True)


def multi_sad_happy_comparison_excel_bytes(
    summaries: Mapping[str, pd.DataFrame],
    *,
    condition_cranks: Mapping[str, float],
    source_data: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
    title: str = "Multi-file Sad vs Happy crank comparison",
) -> bytes:
    """Create one focused Sad/Happy comparison workbook with three phase sheets.

    Each sheet is ordered by variable first, then crank length, so values from
    different crank conditions sit directly next to one another for comparison.
    """
    ordered = {
        str(sheet_name): _ordered_multi_sad_happy_summary(frame, condition_cranks)
        for sheet_name, frame in summaries.items()
    }
    return tables_excel_bytes(ordered, title=title, source_data=source_data)


def tables_excel_bytes(
    tables: Mapping[str, pd.DataFrame],
    *,
    title: str | None = None,
    source_data: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
) -> bytes:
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
    _add_analysis_notes_sheet(workbook, source_data, used_names=used_names)
    workbook.close()
    return output.getvalue()


def raw_data_excel_bytes(
    data: pd.DataFrame,
    *,
    title: str = "Cycling FIT Lab Simple raw data",
    source_data: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
) -> bytes:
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

    _add_analysis_notes_sheet(workbook, source_data)
    workbook.close()
    return output.getvalue()
