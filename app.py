from __future__ import annotations

from hashlib import sha256
from io import BytesIO

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.calculations import add_derived_variables
from src.fit_parser import parse_fit_upload
from src.folded import folded_difference_table, folded_stage_summary
from src.exporters import comparison_crank_excel_bytes, comparison_graph_export_frame, graph_excel_bytes, multi_sad_happy_comparison_excel_bytes, raw_data_excel_bytes, single_graph_export_frame, tables_excel_bytes
from gear_windows_clustered import CORE_VARIABLES, bad_gear_windows, happy_gear_windows, paired_gear_windows, bad_happy_summary, compare_bad_happy, gear_window_membership
from src.gearing import straight_block_teeth
from src.interactive import section_metadata, section_summary, selected_section
from src.multifile import add_stage_progress, stage_statistics
from src.plot_utils import padded_axis_domain, grade_change_markers
from src.stages import STAGE_DURATION_S, STAGE_GRADES_PERCENT


st.set_page_config(page_title="Cycling FIT Lab Simple", page_icon="🚴", layout="wide")

CORE_OPTIONS = {f"{label} ({units})" if units != "ratio" else label: col for label, (col, units) in CORE_VARIABLES.items()}
EXPORT_OPTIONS = dict(CORE_OPTIONS)
MAIN_GRAPH_OPTIONS = dict(CORE_OPTIONS)
DISPLAY_COLUMNS = [
    "elapsed_time_s", "stage_number", "stage_grade_percent", "grade_phase",
    "gear_shift", "gear_shift_direction", "gear_from", "gear_to",
] + [col for col, _units in CORE_VARIABLES.values()]


def parse_fit_bytes(file_bytes: bytes) -> tuple[pd.DataFrame, list[str]]:
    return parse_fit_upload(BytesIO(file_bytes))


def _parse_teeth(text: str, name: str, minimum: int, maximum: int) -> list[int]:
    pieces = [p.strip() for p in str(text).replace("/", ",").split(",") if p.strip()]
    if not pieces:
        raise ValueError(f"Enter at least one {name} tooth count.")
    try:
        vals = [int(x) for x in pieces]
    except ValueError as exc:
        raise ValueError(f"{name.title()} teeth must be whole numbers separated by commas.") from exc
    if any(v < minimum or v > maximum for v in vals):
        raise ValueError(f"{name.title()} teeth should be between {minimum} and {maximum}.")
    if len(set(vals)) != len(vals):
        raise ValueError(f"Do not enter duplicate {name} tooth counts.")
    return vals


def drivetrain_inputs(prefix: str) -> dict:
    wheel = st.number_input(
        "Wheel circumference (mm)", min_value=1000.0, max_value=3000.0, value=2075.0,
        step=1.0, key=f"{prefix}_wheel",
        help="Used directly in the gear-ratio calculation. Lab default: 2075 mm.",
    )
    mode = st.selectbox("Cassette setup", ["Straight Block (consecutive cogs)", "Custom"], key=f"{prefix}_cassette_mode")
    if mode.startswith("Straight"):
        c1, c2 = st.columns(2)
        smallest = int(c1.number_input("Smallest cassette cog", 8, 59, 16, 1, key=f"{prefix}_smallest"))
        largest = int(c2.number_input("Largest cassette cog", 9, 60, 28, 1, key=f"{prefix}_largest"))
        cassette = list(straight_block_teeth(smallest, largest))
        st.caption(f"Straight block: {smallest}T through {largest}T ({len(cassette)} speeds). Gear 1 = largest rear cog.")
    else:
        cassette = _parse_teeth(
            st.text_input("Cassette teeth, largest to smallest", "28,27,26,25,24,23,22,21,20,19,18,17,16", key=f"{prefix}_cassette"),
            "cassette", 8, 60,
        )
        cassette = sorted(cassette, reverse=True)

    ring_count = st.selectbox("Front chainrings", [1, 2, 3], index=2, format_func=lambda n: f"{n}x", key=f"{prefix}_ring_count")
    defaults = {1: "41", 2: "41,57", 3: "28,41,57"}
    rings = _parse_teeth(
        st.text_input("Chainring teeth, smallest to largest", defaults[ring_count], key=f"{prefix}_rings_{ring_count}"),
        "chainring", 20, 70,
    )
    if len(rings) != int(ring_count):
        raise ValueError(f"You selected {ring_count}x, so enter exactly {ring_count} chainring values.")
    st.caption(
        "Matched gear labels use a stateful drivetrain inference: front-ring use is kept in a "
        "realistic progression through the protocol (larger to smaller as grade rises, then back "
        "to larger as grade falls), while the measured speed/cadence ratio still drives the match."
    )
    return {
        "wheel_circumference_mm": float(wheel),
        "cassette_teeth": sorted(cassette, reverse=True),
        "chainring_teeth": sorted(rings),
    }


def protocol_inputs(prefix: str) -> dict:
    with st.expander("Protocol settings", expanded=False):
        st.caption("Current laboratory protocol: 13 stages × 60 s, 0 → 6 → 0% in 1% steps.")
        start_offset = st.number_input(
            "Seconds recorded before the protocol starts", min_value=0.0, max_value=60.0,
            value=0.0, step=0.5, format="%.1f", key=f"{prefix}_start_offset",
        )
        refine = st.checkbox(
            "Align stage boundaries to the grade changes recorded in the FIT file",
            value=True, key=f"{prefix}_refine",
            help="Recommended when grade changes were made by hand a few seconds early or late.",
        )
        auto_lag = st.checkbox(
            "Automatically estimate and correct FIT grade-channel delay",
            value=True, key=f"{prefix}_auto_grade_lag", disabled=not refine,
            help=(
                "Uses the median timing offset of the detected FIT-grade responses as the systematic "
                "recording delay for this file. Individual early/late transitions relative to that median are preserved."
            ),
        )
        if refine and auto_lag:
            st.caption(
                "Experimental: the app estimates one systematic FIT-grade delay per file and subtracts it from "
                "the detected transitions. Turn this off to return to the previous boundary behavior."
            )
            lag = 0.0
        else:
            lag = st.number_input(
                "Grade channel delay (s), advanced", min_value=0.0, max_value=15.0, value=0.0,
                step=0.5, format="%.1f", key=f"{prefix}_lag", disabled=not refine,
            )
    return {
        "protocol_start_offset_s": float(start_offset),
        "protocol_refine_boundaries": bool(refine),
        "protocol_grade_lag_s": float(lag),
        "protocol_auto_grade_lag": bool(auto_lag and refine),
    }


def process(raw: pd.DataFrame, crank_mm: float, setup: dict, protocol: dict) -> pd.DataFrame:
    return add_derived_variables(
        raw,
        crank_length_mm=float(crank_mm),
        wheel_circumference_mm=setup["wheel_circumference_mm"],
        chainring_teeth=setup["chainring_teeth"],
        cassette_teeth=setup["cassette_teeth"],
        protocol_peak_grade_percent=6.0,
        protocol_grade_step_percent=1.0,
        protocol_stage_duration_s=STAGE_DURATION_S,
        protocol_start_offset_s=protocol["protocol_start_offset_s"],
        protocol_refine_boundaries=protocol["protocol_refine_boundaries"],
        protocol_grade_lag_s=protocol["protocol_grade_lag_s"],
        protocol_auto_grade_lag=protocol["protocol_auto_grade_lag"],
    )


def _grade_lag_status(df: pd.DataFrame) -> str | None:
    if df.empty or "protocol_grade_lag_s_used" not in df.columns:
        return None
    lag = pd.to_numeric(df["protocol_grade_lag_s_used"], errors="coerce").dropna()
    if lag.empty:
        return None
    auto = bool(df["protocol_grade_lag_auto"].iloc[0]) if "protocol_grade_lag_auto" in df.columns else False
    refined = int(pd.to_numeric(df.get("protocol_boundaries_refined"), errors="coerce").dropna().iloc[0]) if "protocol_boundaries_refined" in df.columns else 0
    if auto:
        mad_series = pd.to_numeric(df.get("protocol_grade_lag_mad_s"), errors="coerce").dropna()
        mad_text = f", transition MAD {float(mad_series.iloc[0]):.1f} s" if not mad_series.empty else ""
        return f"Automatic FIT-grade delay correction: {float(lag.iloc[0]):.1f} s used ({refined} refined transitions{mad_text})."
    return f"FIT-grade boundary refinement: manual delay correction {float(lag.iloc[0]):.1f} s ({refined} refined transitions)."


def _multi_grade_lag_table(analyses: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for condition, frame in analyses.items():
        if frame.empty or "protocol_grade_lag_s_used" not in frame.columns:
            continue
        lag = pd.to_numeric(frame["protocol_grade_lag_s_used"], errors="coerce").dropna()
        if lag.empty:
            continue
        mad = pd.to_numeric(frame.get("protocol_grade_lag_mad_s"), errors="coerce").dropna()
        refined = pd.to_numeric(frame.get("protocol_boundaries_refined"), errors="coerce").dropna()
        rows.append({
            "Condition": str(condition),
            "Auto correction": bool(frame["protocol_grade_lag_auto"].iloc[0]) if "protocol_grade_lag_auto" in frame.columns else False,
            "Delay used (s)": float(lag.iloc[0]),
            "Transition MAD (s)": float(mad.iloc[0]) if not mad.empty else np.nan,
            "Refined transitions": int(refined.iloc[0]) if not refined.empty else 0,
        })
    return pd.DataFrame(rows)


def stage_boundary_frame(df: pd.DataFrame) -> pd.DataFrame:
    if not {"stage_number", "elapsed_time_s", "stage_grade_percent"}.issubset(df.columns):
        return pd.DataFrame()
    tmp = df[["stage_number", "elapsed_time_s", "stage_grade_percent"]].copy()
    for c in tmp.columns:
        tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
    tmp = tmp.dropna()
    if tmp.empty:
        return tmp
    out = tmp.groupby("stage_number", as_index=False).agg(
        boundary=("elapsed_time_s", "min"), grade=("stage_grade_percent", "first")
    )
    out["label"] = out["grade"].map(lambda x: f"{x:.0f}%")
    return out




def _grade_axis_for_protocol() -> alt.Axis:
    """Show protocol grade labels while x preserves stage order and within-stage progression."""
    centers = [i + 0.5 for i in range(len(STAGE_GRADES_PERCENT))]
    expr = ""
    for i, grade in enumerate(STAGE_GRADES_PERCENT):
        condition = f"abs(datum.value - {i + 0.5}) < 0.01"
        label = f"'{float(grade):g}%'"
        expr += (" : " if expr else "")
        expr += f"{condition} ? {label}"
    expr += " : ''"
    return alt.Axis(values=centers, labelExpr=expr, title="Grade (%)", labelAngle=0)


def _protocol_x(df: pd.DataFrame) -> pd.Series:
    """Continuous stage-position x coordinate, retaining every sample in protocol order."""
    return pd.to_numeric(add_stage_progress(df).get("stage_position"), errors="coerce")


def _folded_grade_axis(trace: pd.DataFrame) -> alt.Axis:
    grades = sorted(float(x) for x in pd.to_numeric(trace.get("stage_grade_percent"), errors="coerce").dropna().unique())
    diffs = [b - a for a, b in zip(grades[:-1], grades[1:]) if b > a]
    step = min(diffs) if diffs else 1.0
    centers = [g + step / 2.0 for g in grades]
    expr = f"format(datum.value - {step / 2.0}, '.1f') + '%'"
    return alt.Axis(values=centers, labelExpr=expr, title="Grade (%)", labelAngle=0)


def _selection_x_range(event, selection_name: str, field_name: str) -> tuple[float, float] | None:
    """Extract a two-value x interval from Streamlit's Vega-Lite selection state."""
    try:
        selection = event.selection
    except Exception:
        return None
    try:
        payload = selection.get(selection_name)
    except Exception:
        payload = getattr(selection, selection_name, None)
    if not payload:
        return None

    candidates = []
    try:
        candidates.append(payload.get(field_name))
        candidates.append(payload.get("x"))
        candidates.extend(payload.values())
    except Exception:
        return None

    for value in candidates:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                a, b = float(value[0]), float(value[1])
            except (TypeError, ValueError):
                continue
            if np.isfinite(a) and np.isfinite(b) and not np.isclose(a, b):
                return tuple(sorted((a, b)))
    return None


def _single_plot_frame(df: pd.DataFrame, left_variable: str, right_variable: str) -> pd.DataFrame:
    return pd.DataFrame({
        "protocol_x": _protocol_x(df),
        "elapsed_time_s": pd.to_numeric(df.get("elapsed_time_s"), errors="coerce"),
        "left_value": pd.to_numeric(df.get(left_variable), errors="coerce"),
        "right_value": pd.to_numeric(df.get(right_variable), errors="coerce"),
        "stage": pd.to_numeric(df.get("stage_number"), errors="coerce"),
        "grade": pd.to_numeric(df.get("stage_grade_percent"), errors="coerce"),
    }).dropna(subset=["protocol_x"])


def _single_dual_chart_spec(
    plot: pd.DataFrame,
    left_label: str,
    right_label: str,
    x_domain: tuple[float, float] | None = None,
    hover_name: str = "single_hover",
    grade_changes: pd.DataFrame | None = None,
) -> alt.LayerChart:
    left_domain = padded_axis_domain(plot["left_value"])
    right_domain = padded_axis_domain(plot["right_value"])
    domain = list(x_domain) if x_domain is not None else [0, len(STAGE_GRADES_PERCENT)]
    base_x = alt.X(
        "protocol_x:Q",
        axis=_grade_axis_for_protocol(),
        scale=alt.Scale(domain=domain, nice=False),
    )

    left = alt.Chart(plot.dropna(subset=["left_value"])).mark_line(clip=True, strokeWidth=2.0).encode(
        x=base_x,
        y=alt.Y(
            "left_value:Q", title=left_label, axis=alt.Axis(orient="left"),
            scale=alt.Scale(domain=list(left_domain), zero=False, nice=False) if left_domain else alt.Scale(zero=False),
        ),
    )
    right = alt.Chart(plot.dropna(subset=["right_value"])).mark_line(
        clip=True, strokeWidth=2.0, strokeDash=[7, 4]
    ).encode(
        x=base_x,
        y=alt.Y(
            "right_value:Q", title=right_label, axis=alt.Axis(orient="right"),
            scale=alt.Scale(domain=list(right_domain), zero=False, nice=False) if right_domain else alt.Scale(zero=False),
        ),
    )

    # Official Altair nearest-X pattern: transparent x-only points generate a
    # Voronoi hit area, so the pointer does not need to touch either data line.
    first_hover_row = plot.dropna(subset=["protocol_x"]).iloc[0]
    hover = alt.selection_point(
        name=hover_name,
        nearest=True,
        on="pointerover",
        fields=["protocol_x"],
        value=[{"protocol_x": float(first_hover_row["protocol_x"])}],
        empty=False,
        clear=False,
    )
    selector = alt.Chart(plot).mark_point(opacity=0).encode(x=base_x).add_params(hover)
    when_near = alt.when(hover)
    left_points = left.mark_point(size=65).encode(
        opacity=when_near.then(alt.value(1)).otherwise(alt.value(0))
    )
    right_points = right.mark_point(size=65, shape="diamond").encode(
        opacity=when_near.then(alt.value(1)).otherwise(alt.value(0))
    )
    hover_rule = alt.Chart(plot).mark_rule(strokeWidth=1.5, opacity=0.7).encode(
        x=base_x,
        tooltip=[
            alt.Tooltip("elapsed_time_s:Q", title="Time (s)", format=".1f"),
            alt.Tooltip("grade:Q", title="Grade (%)", format=".1f"),
            alt.Tooltip("stage:Q", title="Stage", format=".0f"),
            alt.Tooltip("left_value:Q", title=left_label, format=".3f"),
            alt.Tooltip("right_value:Q", title=right_label, format=".3f"),
        ],
    ).transform_filter(hover)

    # Persistent in-chart readout tied to the same selected sample as the rule.
    # This does not depend on the browser tooltip appearing.
    readout_bg = alt.Chart(pd.DataFrame({"readout_bg": [1]})).mark_rect(
        fill="white", stroke="#777777", opacity=0.92, cornerRadius=4
    ).encode(
        x=alt.value(8), x2=alt.value(700), y=alt.value(8), y2=alt.value(58)
    )
    readout_line1 = alt.Chart(plot).transform_calculate(
        readout="'Time: ' + format(datum.elapsed_time_s, '.1f') + ' s   |   Grade: ' + format(datum.grade, '.1f') + '%   |   Stage: ' + format(datum.stage, '.0f')"
    ).mark_text(align="left", baseline="top", fontSize=12).encode(
        x=alt.value(16), y=alt.value(15), text="readout:N"
    ).transform_filter(hover)
    readout_line2 = alt.Chart(plot).transform_calculate(
        readout="'" + left_label + ": ' + format(datum.left_value, '.3f') + '   |   " + right_label + ": ' + format(datum.right_value, '.3f')"
    ).mark_text(align="left", baseline="top", fontSize=12, fontWeight="bold").encode(
        x=alt.value(16), y=alt.value(36), text="readout:N"
    ).transform_filter(hover)

    boundaries = pd.DataFrame({"protocol_x": np.arange(1, len(STAGE_GRADES_PERCENT), dtype=float)})
    rules = alt.Chart(boundaries).mark_rule(strokeDash=[5, 5], opacity=0.18).encode(x=base_x)

    grade_layers: list[alt.Chart] = []
    if grade_changes is not None and not grade_changes.empty:
        changes = grade_changes.copy()
        changes = changes.rename(columns={"x": "protocol_x"})
        if x_domain is not None:
            changes = changes.loc[changes["protocol_x"].between(float(x_domain[0]), float(x_domain[1]), inclusive="both")].copy()
        if not changes.empty:
            grade_layers.append(
                alt.Chart(changes).mark_rule(strokeWidth=1.6, opacity=0.62, color="#555555").encode(
                    x=base_x,
                    tooltip=[
                        alt.Tooltip("transition:N", title="Grade change"),
                        alt.Tooltip("boundary_time_s:Q", title="Time (s)", format=".1f"),
                    ],
                )
            )
            grade_layers.append(
                alt.Chart(changes).mark_text(angle=270, align="left", baseline="middle", dx=4, fontSize=9, color="#555555").encode(
                    x=base_x, y=alt.value(72), text="time_label:N",
                    tooltip=[
                        alt.Tooltip("transition:N", title="Grade change"),
                        alt.Tooltip("boundary_time_s:Q", title="Time (s)", format=".1f"),
                    ],
                )
            )

    return alt.layer(
        left, right, rules, *grade_layers, selector, left_points, right_points,
        hover_rule, readout_bg, readout_line1, readout_line2,
    ).resolve_scale(y="independent").properties(height=460)

def _render_single_section_summary(
    df: pd.DataFrame,
    time_range: tuple[float, float],
    left_label: str,
    left_variable: str,
    right_label: str,
    right_variable: str,
) -> None:
    elapsed = pd.to_numeric(df.get("elapsed_time_s"), errors="coerce")
    subset = selected_section(df, elapsed, time_range)
    subset = subset.loc[pd.to_numeric(subset.get("stage_number"), errors="coerce").notna()].copy()
    if subset.empty:
        st.info("No protocol samples fall inside that selected section.")
        return

    meta = section_metadata(subset)
    summary = section_summary(subset, CORE_VARIABLES)
    by_variable = summary.set_index("Variable")
    left_name = next((label for label, (col, _units) in CORE_VARIABLES.items() if col == left_variable), left_label)
    right_name = next((label for label, (col, _units) in CORE_VARIABLES.items() if col == right_variable), right_label)

    st.markdown("#### Selected section averages")
    m1, m2, m3, m4 = st.columns(4)
    left_mean = by_variable.loc[left_name, "Mean"] if left_name in by_variable.index else np.nan
    right_mean = by_variable.loc[right_name, "Mean"] if right_name in by_variable.index else np.nan
    m1.metric(f"Average {left_label}", f"{left_mean:.3f}" if np.isfinite(left_mean) else "n/a")
    m2.metric(f"Average {right_label}", f"{right_mean:.3f}" if np.isfinite(right_mean) else "n/a")
    if np.isfinite(meta["start_time_s"]) and np.isfinite(meta["end_time_s"]):
        m3.metric("Time range", f"{meta['start_time_s']:.1f} to {meta['end_time_s']:.1f} s")
    else:
        m3.metric("Time range", "n/a")
    m4.metric("Grade path", str(meta["grade_path"]))

    st.dataframe(
        summary,
        hide_index=True,
        width="stretch",
        column_config={
            "Mean": st.column_config.NumberColumn(format="%.3f"),
            "SD": st.column_config.NumberColumn(format="%.3f"),
            "Min": st.column_config.NumberColumn(format="%.3f"),
            "Max": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.markdown("#### Selected section (zoomed)")
    zoom_plot = _single_plot_frame(subset, left_variable, right_variable)
    if zoom_plot.empty:
        return
    lo = float(zoom_plot["protocol_x"].min())
    hi = float(zoom_plot["protocol_x"].max())
    if not np.isfinite(lo) or not np.isfinite(hi):
        return
    if np.isclose(lo, hi):
        lo -= 0.02
        hi += 0.02
    zoom_chart = _single_dual_chart_spec(
        zoom_plot,
        left_label,
        right_label,
        x_domain=(lo, hi),
        hover_name="single_zoom_hover",
        grade_changes=grade_change_markers(df, x_mode="protocol"),
    )
    st.altair_chart(zoom_chart, width="stretch", key=f"single_zoom_{left_variable}_{right_variable}")
    st.caption("The readout box is always visible. Move the cursor horizontally across the zoomed graph to update the vertical guide and values; when the cursor leaves, the last inspected sample remains displayed.")

def dual_line_chart(
    df: pd.DataFrame,
    left_label: str,
    left_variable: str,
    right_label: str,
    right_variable: str,
) -> None:
    plot = _single_plot_frame(df, left_variable, right_variable)
    if plot.empty or plot[["left_value", "right_value"]].notna().sum().sum() == 0:
        st.info("No usable data are available for these variables.")
        return

    chart = _single_dual_chart_spec(
        plot,
        left_label,
        right_label,
        hover_name="single_overview_hover",
        grade_changes=grade_change_markers(df, x_mode="protocol"),
    )
    st.altair_chart(
        chart,
        width="stretch",
        key=f"single_overview_{left_variable}_{right_variable}",
    )
    st.caption(
        f"The readout box is always visible. Move the cursor horizontally across the graph to update the vertical guide and the time, grade, stage, {left_label}, and {right_label}; the last inspected sample remains displayed when the cursor leaves. "
        f"Solid line / left axis: {left_label}. Dashed line / right axis: {right_label}. "
        "Dark vertical markers show the actual/refined grade-change samples; the label above each marker is the elapsed time of that change."
    )

    st.markdown("#### Select a section for averages")
    valid_time = pd.to_numeric(plot["elapsed_time_s"], errors="coerce").dropna()
    if valid_time.empty:
        return
    t_min = float(valid_time.min())
    t_max = float(valid_time.max())
    diffs = np.diff(np.sort(valid_time.unique()))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    step = float(np.median(diffs)) if len(diffs) else 1.0
    step = min(max(step, 0.1), 5.0)
    st.caption("Drag either handle to cut the trial to the exact time window you want. The averages and zoomed graph update immediately.")
    time_range = st.slider(
        "Selected time range (s)",
        min_value=t_min,
        max_value=t_max,
        value=(t_min, t_max),
        step=step,
        format="%.1f",
        key=f"single_section_slider_{left_variable}_{right_variable}",
    )
    _render_single_section_summary(
        df,
        (float(time_range[0]), float(time_range[1])),
        left_label,
        left_variable,
        right_label,
        right_variable,
    )
    _single_graph_export_controls(
        df,
        (float(time_range[0]), float(time_range[1])),
        [left_label, right_label],
        key_prefix=f"single_{left_variable}_{right_variable}",
    )

def folded_trace(data: pd.DataFrame, variable: str, condition: str | None = None) -> pd.DataFrame:
    required = {"elapsed_time_s", "stage_number", "stage_grade_percent", variable}
    if not required.issubset(data.columns):
        return pd.DataFrame()
    trace = data[list(required)].copy()
    for c in required:
        trace[c] = pd.to_numeric(trace[c], errors="coerce")
    trace = trace.dropna()
    if trace.empty:
        return trace
    peak_grade = float(trace["stage_grade_percent"].max())
    peak_stage = int(trace.loc[trace["stage_grade_percent"].eq(peak_grade), "stage_number"].min())
    inc = trace.loc[trace["stage_number"].le(peak_stage)].copy()
    dec = trace.loc[trace["stage_number"].ge(peak_stage)].copy()
    if inc.empty or dec.empty:
        return pd.DataFrame()
    # Keep the point-by-point trace, but express the horizontal position as
    # grade stage + within-stage progress. The decreasing phase is reversed
    # inside each stage so equivalent grades align left-to-right.
    unique_grades = sorted(float(x) for x in trace["stage_grade_percent"].dropna().unique())
    diffs = [b - a for a, b in zip(unique_grades[:-1], unique_grades[1:]) if b > a]
    step = min(diffs) if diffs else 1.0

    def add_progress(frame: pd.DataFrame, reverse: bool) -> pd.DataFrame:
        frame = frame.copy()
        progress = pd.Series(np.nan, index=frame.index, dtype=float)
        for stage_num, group in frame.groupby("stage_number", sort=False):
            t = group["elapsed_time_s"]
            lo, hi = float(t.min()), float(t.max())
            p = pd.Series(0.0, index=group.index) if hi <= lo else (t - lo) / (hi - lo)
            progress.loc[group.index] = 1.0 - p if reverse else p
        frame["folded_grade_x"] = frame["stage_grade_percent"] + step * progress
        return frame

    inc = add_progress(inc, reverse=False)
    dec = add_progress(dec, reverse=True)
    inc["Phase"] = "Increasing"
    dec["Phase"] = "Decreasing"
    out = pd.concat([inc, dec], ignore_index=True)
    out["Condition"] = condition if condition is not None else "Ride"
    return out.sort_values(["Condition", "Phase", "folded_grade_x"]).reset_index(drop=True)


def _folded_export_frame(trace: pd.DataFrame, variable_label: str, variable: str) -> pd.DataFrame:
    """Long-form folded trace used by CSV and Excel chart downloads."""
    if trace.empty:
        return pd.DataFrame()
    out = pd.DataFrame({
        "Series": trace.get("Series", trace.get("Phase", pd.Series("Ride", index=trace.index))).astype(str),
        "Phase": trace.get("Phase", pd.Series(pd.NA, index=trace.index)).astype("string"),
        "Time (s)": pd.to_numeric(trace.get("elapsed_time_s"), errors="coerce"),
        "Grade (%)": pd.to_numeric(trace.get("stage_grade_percent"), errors="coerce"),
        "Stage": pd.to_numeric(trace.get("stage_number"), errors="coerce"),
        "Folded grade position (%)": pd.to_numeric(trace.get("folded_grade_x"), errors="coerce"),
        variable_label: pd.to_numeric(trace.get(variable), errors="coerce"),
    })
    if "Condition" in trace.columns:
        out.insert(0, "Condition", trace["Condition"].astype(str))
    return out.reset_index(drop=True)


def folded_section(df: pd.DataFrame, key_prefix: str = "single") -> None:
    st.subheader("Folded comparison")
    st.caption("Increasing grade stays in its original order. Decreasing grade is flipped left-to-right so equivalent grades align.")
    label = st.selectbox("Variable", list(CORE_OPTIONS), key=f"{key_prefix}_fold_var")
    variable = CORE_OPTIONS[label]
    trace = folded_trace(df, variable)
    if trace.empty:
        st.info("The folded comparison needs valid protocol-stage data.")
        return
    domain = padded_axis_domain(trace[variable])
    chart = alt.Chart(trace).mark_line().encode(
        x=alt.X("folded_grade_x:Q", axis=_folded_grade_axis(trace)),
        y=alt.Y(f"{variable}:Q", title=label, scale=alt.Scale(domain=list(domain), zero=False, nice=False) if domain else alt.Scale(zero=False)),
        color=alt.Color("Phase:N", sort=["Increasing", "Decreasing"]),
        tooltip=["Phase:N", alt.Tooltip("elapsed_time_s:Q", title="Time (s)", format=".1f"), alt.Tooltip("stage_grade_percent:Q", title="Grade (%)", format=".1f"), alt.Tooltip(f"{variable}:Q", format=".3f")],
    ).properties(height=430)
    st.altair_chart(chart, width="stretch")

    folded_export = _folded_export_frame(trace, label, variable)
    if not folded_export.empty:
        c1, c2 = st.columns(2)
        c1.download_button(
            "Download folded graph data CSV",
            folded_export.to_csv(index=False).encode("utf-8"),
            "folded_graph_data.csv",
            "text/csv",
            key=f"{key_prefix}_fold_graph_csv",
        )
        excel = graph_excel_bytes(
            folded_export,
            [label],
            title="Cycling FIT Lab Simple - Folded comparison",
            x_column="Grade (%)",
            condition_column="Series",
            graph_pairs=[(label, None)],
            source_data=df,
        )
        c2.download_button(
            "Download folded Excel with chart",
            excel,
            "folded_comparison_chart.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{key_prefix}_fold_graph_xlsx",
        )

    diff = folded_difference_table(df, variable)
    if not diff.empty:
        st.dataframe(diff, hide_index=True, width="stretch")
        st.download_button("Download folded comparison table CSV", diff.to_csv(index=False).encode(), "folded_comparison_table.csv", "text/csv", key=f"{key_prefix}_fold_table_dl")

def gear_window_section(df: pd.DataFrame, key_prefix: str = "single") -> None:
    st.subheader("Cadence-selected sad gear vs 5-second happy gear")
    st.caption(
        "Happy gear = the final 5.0 s immediately before each scheduled stage boundary, representing steady state. "
        "Sad gear has two cases. For an isolated shift, search up to 7.0 s before the shift and select the 3.0 s interval with the most extreme mean cadence: "
        "lowest while grade increases, highest while grade decreases. If another shift follows less than 7.0 s after the first, treat it as one shift cluster: "
        "search the 3.0 s before the first shift and select the most extreme 1.0 s cadence interval. The lookback never crosses a previous shift or the current stage start. "
        "Happy gear remains the final 5.0 s before each scheduled stage boundary."
    )

    scope_map = {
        "Increasing grade": "Increasing",
        "Decreasing grade": "Decreasing",
        "Whole trial": "Whole trial",
    }
    selected_label = st.selectbox(
        "Grade section",
        list(scope_map),
        index=2,
        key=f"{key_prefix}_sad_happy_scope",
        help="Choose increasing grade, decreasing grade, or the whole trial for this single FIT file.",
    )
    scope = scope_map[selected_label]
    slug = {"Increasing": "increasing", "Decreasing": "decreasing", "Whole trial": "whole"}[scope]

    summary = bad_happy_summary(df, sad_window_s=3.0, happy_window_s=5.0, scope=scope)
    st.dataframe(summary, hide_index=True, width="stretch", column_config={
        "Sad gear mean": st.column_config.NumberColumn(format="%.3f"),
        "Sad gear SD": st.column_config.NumberColumn(format="%.3f"),
        "Happy gear mean": st.column_config.NumberColumn(format="%.3f"),
        "Happy gear SD": st.column_config.NumberColumn(format="%.3f"),
        "Sad - happy": st.column_config.NumberColumn(format="%.3f"),
    })
    sad, happy = paired_gear_windows(df, sad_window_s=3.0, happy_window_s=5.0, scope=scope)
    trigger_vals = pd.to_numeric(sad.get("Trigger cadence (rpm)", pd.Series(dtype=float)), errors="coerce").dropna()
    if len(trigger_vals):
        trigger_sd = float(trigger_vals.std(ddof=1)) if len(trigger_vals) >= 2 else np.nan
        st.caption(
            f"Trigger cadence across {len(trigger_vals)} Sad decisions: mean {float(trigger_vals.mean()):.1f} rpm"
            + (f", SD {trigger_sd:.1f} rpm." if np.isfinite(trigger_sd) else ".")
        )

    d1, d2, d3 = st.columns(3)
    if not summary.empty:
        d1.download_button(
            "Download selected summary CSV",
            summary.to_csv(index=False).encode("utf-8"),
            f"sad_happy_summary_{slug}.csv",
            "text/csv",
            key=f"{key_prefix}_sad_happy_summary_{slug}_csv",
        )
    d2.download_button(
        "Download selected tables Excel",
        tables_excel_bytes(
            {"Summary": summary, "Sad gear events": sad, "Happy gear events": happy},
            title=f"Sad vs Happy gear - {selected_label}",
            source_data=df,
        ),
        f"sad_happy_tables_{slug}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"{key_prefix}_sad_happy_{slug}_xlsx",
    )

    all_phase_tables: dict[str, pd.DataFrame] = {}
    for phase_label, phase_scope, short in [
        ("Increasing", "Increasing", "Inc"),
        ("Decreasing", "Decreasing", "Dec"),
        ("Whole trial", "Whole trial", "Whole"),
    ]:
        all_phase_tables[f"{short} Summary"] = bad_happy_summary(df, sad_window_s=3.0, happy_window_s=5.0, scope=phase_scope)
        phase_sad, phase_happy = paired_gear_windows(df, sad_window_s=3.0, happy_window_s=5.0, scope=phase_scope)
        all_phase_tables[f"{short} Sad events"] = phase_sad
        all_phase_tables[f"{short} Happy events"] = phase_happy
    d3.download_button(
        "Download all 3 sections Excel",
        tables_excel_bytes(all_phase_tables, title="Sad vs Happy gear - all grade sections", source_data=df),
        "sad_happy_all_grade_sections.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"{key_prefix}_sad_happy_all_sections_xlsx",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.expander(f"Sad gear shift windows ({len(sad)})", expanded=False):
            st.caption("Isolated shift: the selected Sad interval is the lowest 3 s mean cadence during increasing grade, or highest 3 s mean cadence during decreasing grade, found within up to 7 s before the shift. Shift cluster: if another shift follows <7 s after the first, search only the 3 s before the first shift and select the most extreme 1 s cadence interval. The event table identifies the window type and duration explicitly.")
            st.dataframe(sad, hide_index=True, width="stretch")
            if not sad.empty:
                st.download_button(
                    "Download sad gear decision windows CSV",
                    sad.to_csv(index=False).encode(),
                    f"sad_gear_3s_windows_{slug}.csv",
                    "text/csv",
                    key=f"{key_prefix}_sad_{slug}_dl",
                )
    with c2:
        with st.expander(f"Happy gear stage-end windows ({len(happy)})", expanded=False):
            st.caption("Each row is the final 5 s before a scheduled stage boundary on the fixed protocol clock. For a 60 s protocol these are 55-60, 115-120, 175-180 s, etc.")
            st.dataframe(happy, hide_index=True, width="stretch")
            if not happy.empty:
                st.download_button(
                    "Download happy gear windows CSV",
                    happy.to_csv(index=False).encode(),
                    f"happy_gear_5s_windows_{slug}.csv",
                    "text/csv",
                    key=f"{key_prefix}_happy_{slug}_dl",
                )

def raw_export(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in DISPLAY_COLUMNS if c in df.columns]
    out = df[cols].copy()
    membership = gear_window_membership(df, sad_window_s=3.0, happy_window_s=5.0)
    for column in ["Sad gear window", "Sad trigger cadence", "Happy gear window", "Gear window classification"]:
        out[column] = membership[column].reindex(out.index).values
    audit_cols = ["Sad gear window", "Sad trigger cadence", "Happy gear window", "Gear window classification"]
    front = [c for c in ["elapsed_time_s", "stage_number", "stage_grade_percent", "grade_phase"] if c in out.columns]
    rest = [c for c in out.columns if c not in front + audit_cols]
    return out[front + audit_cols + rest]


def _raw_export_style(frame: pd.DataFrame):
    def highlight(row: pd.Series) -> list[str]:
        sad = bool(row.get("Sad gear window", False))
        trigger = bool(row.get("Sad trigger cadence", False))
        happy = bool(row.get("Happy gear window", False))
        if trigger:
            style = "background-color: #ea9999"
        elif sad:
            style = "background-color: #f4cccc"
        elif happy:
            style = "background-color: #d9ead3"
        else:
            style = ""
        return [style] * len(row)

    return frame.style.apply(highlight, axis=1)

def _graph_export_variable_mapping(labels: list[str]) -> dict[str, str]:
    return {label: EXPORT_OPTIONS[label] for label in labels if label in EXPORT_OPTIONS}


def _graph_pair_controls(default_labels: list[str], key_prefix: str) -> list[tuple[str, str]]:
    """Build one or more explicit two-variable export graphs."""
    options = list(EXPORT_OPTIONS)
    defaults = [label for label in dict.fromkeys(default_labels) if label in EXPORT_OPTIONS]
    if not defaults:
        defaults = options[:2]
    if len(defaults) == 1:
        defaults.append(next((x for x in options if x != defaults[0]), defaults[0]))

    count_key = f"{key_prefix}_export_graph_count"
    if count_key not in st.session_state:
        st.session_state[count_key] = 1

    st.markdown("##### Excel graph builder")
    st.caption(
        "Each exported graph has its own left-axis and right-axis variable. "
        "Use Add graph to create as many separate dual-axis Excel charts as you need."
    )

    add_col, remove_col, _ = st.columns([1, 1, 4])
    if add_col.button("+ Add graph", key=f"{key_prefix}_add_export_graph"):
        st.session_state[count_key] = min(int(st.session_state[count_key]) + 1, 12)
        st.rerun()
    if remove_col.button(
        "Remove last",
        key=f"{key_prefix}_remove_export_graph",
        disabled=int(st.session_state[count_key]) <= 1,
    ):
        st.session_state[count_key] = max(1, int(st.session_state[count_key]) - 1)
        st.rerun()

    pairs: list[tuple[str, str]] = []
    count = int(st.session_state[count_key])
    for idx in range(count):
        st.markdown(f"**Graph {idx + 1}**")
        c1, c2 = st.columns(2)

        if idx == 0:
            left_default, right_default = defaults[0], defaults[1]
        else:
            left_default = "Matched gear ratio" if "Matched gear ratio" in EXPORT_OPTIONS else defaults[0]
            preferred_rights = [
                "Crank torque (N*m)",
                "Cadence (rpm)",
                "Crank angular velocity (rad/s)",
                "Power (W)",
            ]
            right_default = next(
                (label for label in preferred_rights if label in EXPORT_OPTIONS and label != left_default),
                defaults[1],
            )

        left = c1.selectbox(
            f"Graph {idx + 1} left Y-axis",
            options,
            index=options.index(left_default),
            key=f"{key_prefix}_export_graph_{idx}_left",
        )
        right = c2.selectbox(
            f"Graph {idx + 1} right Y-axis",
            options,
            index=options.index(right_default),
            key=f"{key_prefix}_export_graph_{idx}_right",
        )
        pairs.append((left, right))

    duplicate_graphs = [i + 1 for i, (left, right) in enumerate(pairs) if left == right]
    if duplicate_graphs:
        st.warning(
            "Choose two different variables for "
            + ", ".join(f"Graph {i}" for i in duplicate_graphs)
            + ". The download buttons are disabled until each graph has two different variables."
        )
    return pairs


def _flatten_graph_pairs(graph_pairs: list[tuple[str, str]]) -> list[str]:
    labels: list[str] = []
    for left, right in graph_pairs:
        for label in (left, right):
            if label not in labels:
                labels.append(label)
    return labels


def _single_graph_export_controls(
    df: pd.DataFrame,
    selected_time_range: tuple[float, float],
    default_labels: list[str],
    key_prefix: str,
) -> None:
    st.markdown("#### Download graph data and Excel charts")
    st.caption(
        "Build one or more two-variable Excel graphs. Each graph keeps its own primary and secondary Y-axis. "
        "CSV contains the underlying rows for every variable used by any graph."
    )
    graph_pairs = _graph_pair_controls(default_labels, key_prefix)
    x_axis = st.selectbox(
        "Excel chart X-axis",
        ["Grade (%)", "Time (s)"],
        index=0,
        key=f"{key_prefix}_excel_x_axis",
        help="Grade (%) shows the 0 -> 6 -> 0 protocol sequence on the downloaded chart.",
    )
    scope = st.radio(
        "Export range",
        ["Selected section", "Whole trial"],
        horizontal=True,
        key=f"{key_prefix}_export_scope",
    )
    invalid_pair = any(left == right for left, right in graph_pairs)
    labels = _flatten_graph_pairs(graph_pairs)
    variables = _graph_export_variable_mapping(labels)
    time_range = selected_time_range if scope == "Selected section" else None
    export = single_graph_export_frame(df, variables, time_range=time_range)
    if export.empty:
        st.info("No graph rows are available for that export range.")
        return
    slug = "selected_section" if scope == "Selected section" else "whole_trial"
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download graph data CSV",
        export.to_csv(index=False).encode("utf-8"),
        f"cycling_graph_{slug}.csv",
        "text/csv",
        key=f"{key_prefix}_graph_csv",
        disabled=invalid_pair,
    )
    excel = graph_excel_bytes(
        export,
        labels,
        title=f"Cycling FIT Lab Simple - {scope}",
        x_column=x_axis,
        graph_pairs=graph_pairs,
        source_data=df,
    )
    c2.download_button(
        "Download Excel with charts",
        excel,
        f"cycling_graph_{slug}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"{key_prefix}_graph_xlsx",
        disabled=invalid_pair,
    )


def _comparison_raw_export_tables(
    analyses: dict[str, pd.DataFrame],
    alignment: str,
    x_range: tuple[float, float] | None,
) -> dict[str, pd.DataFrame]:
    """Raw audit tables matching the selected comparison export range."""
    result: dict[str, pd.DataFrame] = {}
    stage_aligned = str(alignment).startswith("Stage")
    for condition, df in analyses.items():
        work = add_stage_progress(df) if stage_aligned else df.copy()
        if x_range is not None:
            xcol = "stage_position" if stage_aligned else "elapsed_time_s"
            x = pd.to_numeric(work.get(xcol), errors="coerce")
            lo, hi = sorted((float(x_range[0]), float(x_range[1])))
            keep_index = work.index[x.between(lo, hi, inclusive="both")]
            selected = df.loc[df.index.intersection(keep_index)].copy()
        else:
            selected = df.copy()
        result[str(condition)] = raw_export(selected).reset_index(drop=True)
    return result


def _comparison_graph_export_controls(
    analyses: dict[str, pd.DataFrame],
    alignment: str,
    selected_x_range: tuple[float, float],
    default_labels: list[str],
    key_prefix: str,
    condition_cranks: dict[str, float] | None = None,
) -> None:
    st.markdown("#### Download crank comparison workbook")
    st.caption(
        "Build one or more two-variable graphs. The Excel download creates a comparison sheet across all crank lengths "
        "plus a separate sheet for each crank length. Each crank sheet keeps the requested left/right Y-axis pair and the same grade X-axis. "
        "CSV contains all variables used by any graph."
    )
    graph_pairs = _graph_pair_controls(default_labels, key_prefix)
    x_axis = st.selectbox(
        "Excel chart X-axis",
        ["Grade (%)", "Time (s)"],
        index=0,
        key=f"{key_prefix}_excel_x_axis",
        help="Grade (%) shows the protocol grade sequence on the downloaded comparison chart.",
    )
    scope = st.radio(
        "Export range",
        ["Selected section", "Whole trial"],
        horizontal=True,
        key=f"{key_prefix}_export_scope",
    )
    invalid_pair = any(left == right for left, right in graph_pairs)
    labels = _flatten_graph_pairs(graph_pairs)
    variables = _graph_export_variable_mapping(labels)
    x_range = selected_x_range if scope == "Selected section" else None
    export = comparison_graph_export_frame(analyses, variables, alignment, x_range=x_range)
    if export.empty:
        st.info("No comparison rows are available for that export range.")
        return
    slug = "selected_section" if scope == "Selected section" else "whole_trial"
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download comparison CSV",
        export.to_csv(index=False).encode("utf-8"),
        f"cycling_comparison_{slug}.csv",
        "text/csv",
        key=f"{key_prefix}_graph_csv",
        disabled=invalid_pair,
    )
    raw_tables = _comparison_raw_export_tables(analyses, alignment, x_range)
    excel = comparison_crank_excel_bytes(
        export,
        labels,
        title=f"Cycling FIT Lab Simple comparison - {scope}",
        x_column=x_axis,
        condition_column="Condition",
        graph_pairs=graph_pairs,
        condition_cranks=condition_cranks,
        raw_data_by_condition=raw_tables,
        source_data=analyses,
    )
    c2.download_button(
        "Download Excel with charts",
        excel,
        f"cycling_comparison_{slug}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"{key_prefix}_graph_xlsx",
        disabled=invalid_pair,
    )


def single_mode() -> None:
    st.header("Single FIT file")
    upload = st.file_uploader("Upload FIT activity file", type=["fit", "FIT"], key="single_upload")
    if upload is None:
        st.info("Upload a FIT file to begin.")
        return
    c1, c2 = st.columns([1, 2])
    crank = c1.number_input("Crank length (mm)", 100.0, 220.0, 175.0, 2.5, format="%.1f", key="single_crank")
    with c2:
        try:
            setup = drivetrain_inputs("single")
        except ValueError as exc:
            st.error(str(exc)); return
    protocol = protocol_inputs("single")
    b = upload.getvalue()
    signature = (sha256(b).hexdigest(), float(crank), tuple(setup["chainring_teeth"]), tuple(setup["cassette_teeth"]), setup["wheel_circumference_mm"], tuple(protocol.items()))
    if st.button("Calculate / update analysis", type="primary", key="single_process"):
        try:
            raw, _fields = parse_fit_bytes(b)
            st.session_state["simple_single_df"] = process(raw, crank, setup, protocol)
            st.session_state["simple_single_signature"] = signature
        except Exception as exc:
            st.error(f"Calculation error: {exc}")
            return
    df = st.session_state.get("simple_single_df")
    if not isinstance(df, pd.DataFrame) or st.session_state.get("simple_single_signature") != signature:
        st.info("Click **Calculate / update analysis** after the setup is ready.")
        return
    st.success(f"Analysis ready: {len(df):,} recorded samples")
    lag_status = _grade_lag_status(df)
    if lag_status:
        st.caption(lag_status)
    tabs = st.tabs(["Graph", "Sad vs happy gear", "Folded comparison", "Raw data"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        options = list(MAIN_GRAPH_OPTIONS)
        left_default = options.index("Cadence (rpm)") if "Cadence (rpm)" in options else 0
        right_default = options.index("Power (W)") if "Power (W)" in options else min(1, len(options) - 1)
        left_label = c1.selectbox("Left Y-axis variable", options, index=left_default, key="single_graph_left_var")
        right_label = c2.selectbox("Right Y-axis variable", options, index=right_default, key="single_graph_right_var")
        dual_line_chart(df, left_label, MAIN_GRAPH_OPTIONS[left_label], right_label, MAIN_GRAPH_OPTIONS[right_label])
    with tabs[1]:
        gear_window_section(df)
    with tabs[2]:
        folded_section(df)
    with tabs[3]:
        export = raw_export(df)
        st.caption("Happy gear samples are highlighted green, Sad gear samples light red, and the 1-second trigger cadence inside each Sad window darker red. If a sample belongs to both Happy and Sad windows, Sad highlighting takes precedence and all audit flags remain visible.")
        st.dataframe(_raw_export_style(export), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button(
            "Download simplified processed CSV",
            export.to_csv(index=False).encode(),
            "cycling_fit_simple_analysis.csv",
            "text/csv",
        )
        c2.download_button(
            "Download highlighted raw data Excel",
            raw_data_excel_bytes(export, source_data=df),
            "cycling_fit_simple_analysis_highlighted.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def _compare_plot_frame(
    analyses: dict[str, pd.DataFrame],
    left_variable: str,
    right_variable: str,
    alignment: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for condition, df in analyses.items():
        work = add_stage_progress(df) if alignment.startswith("Stage") else df.copy()
        xcol = "stage_position" if alignment.startswith("Stage") else "elapsed_time_s"
        frame = pd.DataFrame({
            "x": pd.to_numeric(work.get(xcol), errors="coerce"),
            "elapsed_time_s": pd.to_numeric(work.get("elapsed_time_s"), errors="coerce"),
            "grade": pd.to_numeric(work.get("stage_grade_percent"), errors="coerce"),
            "left_value": pd.to_numeric(work.get(left_variable), errors="coerce"),
            "right_value": pd.to_numeric(work.get(right_variable), errors="coerce"),
        }).dropna(subset=["x"])
        frame["Condition"] = condition
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _compare_chart_spec(
    plot: pd.DataFrame,
    left_label: str,
    right_label: str,
    alignment: str,
    x_domain: tuple[float, float] | None = None,
    hover_name: str = "multi_hover",
    grade_changes: pd.DataFrame | None = None,
) -> alt.LayerChart:
    left_domain = padded_axis_domain(plot["left_value"])
    right_domain = padded_axis_domain(plot["right_value"])
    if alignment.startswith("Stage"):
        domain = list(x_domain) if x_domain is not None else [0, len(STAGE_GRADES_PERCENT)]
        x_enc = alt.X("x:Q", axis=_grade_axis_for_protocol(), scale=alt.Scale(domain=domain, nice=False))
    else:
        x_enc = alt.X(
            "x:Q",
            title="Elapsed time (s)",
            scale=alt.Scale(domain=list(x_domain), nice=False) if x_domain is not None else alt.Scale(nice=True),
        )

    left = alt.Chart(plot.dropna(subset=["left_value"])).mark_line(strokeWidth=2.0, clip=True).encode(
        x=x_enc,
        y=alt.Y(
            "left_value:Q", title=left_label, axis=alt.Axis(orient="left"),
            scale=alt.Scale(domain=list(left_domain), zero=False, nice=False) if left_domain else alt.Scale(zero=False),
        ),
        color=alt.Color("Condition:N", title="Condition"),
    )
    right = alt.Chart(plot.dropna(subset=["right_value"])).mark_line(
        strokeWidth=2.0, strokeDash=[7, 4], clip=True
    ).encode(
        x=x_enc,
        y=alt.Y(
            "right_value:Q", title=right_label, axis=alt.Axis(orient="right"),
            scale=alt.Scale(domain=list(right_domain), zero=False, nice=False) if right_domain else alt.Scale(zero=False),
        ),
        color=alt.Color("Condition:N", title="Condition"),
    )

    first_hover_row = plot.dropna(subset=["x", "Condition"]).iloc[0]
    hover = alt.selection_point(
        name=hover_name,
        nearest=True,
        on="pointerover",
        fields=["x", "Condition"],
        value=[{
            "x": float(first_hover_row["x"]),
            "Condition": str(first_hover_row["Condition"]),
        }],
        empty=False,
        clear=False,
    )
    selector = alt.Chart(plot).mark_point(opacity=0).encode(
        x=x_enc, detail="Condition:N"
    ).add_params(hover)
    hover_rule = alt.Chart(plot).mark_rule(strokeWidth=1.5, opacity=0.7).encode(
        x=x_enc,
        tooltip=[
            alt.Tooltip("Condition:N", title="Condition"),
            alt.Tooltip("elapsed_time_s:Q", title="Time (s)", format=".1f"),
            alt.Tooltip("grade:Q", title="Grade (%)", format=".1f"),
            alt.Tooltip("left_value:Q", title=left_label, format=".3f"),
            alt.Tooltip("right_value:Q", title=right_label, format=".3f"),
        ],
    ).transform_filter(hover)
    readout_bg = alt.Chart(pd.DataFrame({"readout_bg": [1]})).mark_rect(
        fill="white", stroke="#777777", opacity=0.92, cornerRadius=4
    ).encode(
        x=alt.value(8), x2=alt.value(720), y=alt.value(8), y2=alt.value(58)
    )
    readout_line1 = alt.Chart(plot).transform_calculate(
        readout="'Condition: ' + datum.Condition + '   |   Time: ' + format(datum.elapsed_time_s, '.1f') + ' s   |   Grade: ' + format(datum.grade, '.1f') + '%'"
    ).mark_text(align="left", baseline="top", fontSize=12).encode(
        x=alt.value(16), y=alt.value(15), text="readout:N"
    ).transform_filter(hover)
    readout_line2 = alt.Chart(plot).transform_calculate(
        readout="'" + left_label + ": ' + format(datum.left_value, '.3f') + '   |   " + right_label + ": ' + format(datum.right_value, '.3f')"
    ).mark_text(align="left", baseline="top", fontSize=12, fontWeight="bold").encode(
        x=alt.value(16), y=alt.value(36), text="readout:N"
    ).transform_filter(hover)

    layers: list[alt.Chart | alt.LayerChart] = [left, right]
    if alignment.startswith("Stage"):
        boundaries = pd.DataFrame({"x": np.arange(1, len(STAGE_GRADES_PERCENT), dtype=float)})
        layers.append(alt.Chart(boundaries).mark_rule(strokeDash=[5, 5], opacity=0.16).encode(x=x_enc))
    if grade_changes is not None and not grade_changes.empty:
        changes = grade_changes.copy()
        if x_domain is not None:
            changes = changes.loc[changes["x"].between(float(x_domain[0]), float(x_domain[1]), inclusive="both")].copy()
        if not changes.empty:
            if alignment.startswith("Stage"):
                # Multiple files share the same normalized boundary X location.
                # Combine their exact elapsed times into one tooltip/label per boundary.
                grouped_rows = []
                for xval, group in changes.groupby("x", sort=True):
                    transition = str(group["transition"].iloc[0])
                    times = "; ".join(f"{r.Condition}: {float(r.boundary_time_s):.1f}s" for r in group.itertuples())
                    grouped_rows.append({"x": float(xval), "transition": transition, "times": times, "time_label": transition})
                shown = pd.DataFrame(grouped_rows)
                layers.append(alt.Chart(shown).mark_rule(strokeWidth=1.6, opacity=0.60, color="#555555").encode(
                    x=x_enc, tooltip=[alt.Tooltip("transition:N", title="Grade change"), alt.Tooltip("times:N", title="Exact times")]))
                layers.append(alt.Chart(shown).mark_text(angle=270, align="left", baseline="middle", dx=4, fontSize=9, color="#555555").encode(
                    x=x_enc, y=alt.value(72), text="time_label:N", tooltip=[alt.Tooltip("times:N", title="Exact times")]))
            else:
                layers.append(alt.Chart(changes).mark_rule(strokeWidth=1.4, opacity=0.55).encode(
                    x=x_enc, color=alt.Color("Condition:N", legend=None),
                    tooltip=[alt.Tooltip("Condition:N"), alt.Tooltip("transition:N", title="Grade change"), alt.Tooltip("boundary_time_s:Q", title="Time (s)", format=".1f")]))
    layers.extend([selector, hover_rule, readout_bg, readout_line1, readout_line2])
    return alt.layer(*layers).resolve_scale(y="independent").properties(height=460)

def _compare_selected_summaries(
    analyses: dict[str, pd.DataFrame],
    alignment: str,
    x_range: tuple[float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_parts: list[pd.DataFrame] = []
    meta_rows: list[dict[str, object]] = []
    for condition, df in analyses.items():
        work = add_stage_progress(df) if alignment.startswith("Stage") else df.copy()
        xcol = "stage_position" if alignment.startswith("Stage") else "elapsed_time_s"
        subset = selected_section(work, pd.to_numeric(work.get(xcol), errors="coerce"), x_range)
        if subset.empty:
            continue
        summary = section_summary(subset, CORE_VARIABLES)
        summary.insert(0, "Condition", condition)
        summary_parts.append(summary)
        meta = section_metadata(subset)
        meta_rows.append({
            "Condition": condition,
            "Samples": meta["samples"],
            "Start time (s)": meta["start_time_s"],
            "End time (s)": meta["end_time_s"],
            "Duration (s)": meta["duration_s"],
            "Grade path": meta["grade_path"],
        })
    summary_table = pd.concat(summary_parts, ignore_index=True) if summary_parts else pd.DataFrame()
    return pd.DataFrame(meta_rows), summary_table



def _comparison_grade_change_markers(analyses: dict[str, pd.DataFrame], alignment: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    stage_aligned = str(alignment).startswith("Stage")
    for condition, df in analyses.items():
        part = grade_change_markers(df, x_mode="protocol" if stage_aligned else "elapsed")
        if part.empty:
            continue
        part = part.copy()
        part["Condition"] = str(condition)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

def compare_dual_line_chart(
    analyses: dict[str, pd.DataFrame],
    left_label: str,
    left_variable: str,
    right_label: str,
    right_variable: str,
    alignment: str,
    condition_cranks: dict[str, float] | None = None,
) -> None:
    plot = _compare_plot_frame(analyses, left_variable, right_variable, alignment)
    if plot.empty or plot[["left_value", "right_value"]].notna().sum().sum() == 0:
        st.info("No usable comparison data.")
        return

    chart = _compare_chart_spec(
        plot,
        left_label,
        right_label,
        alignment,
        hover_name="multi_overview_hover",
        grade_changes=_comparison_grade_change_markers(analyses, alignment),
    )
    st.altair_chart(
        chart,
        width="stretch",
        key=f"multi_overview_{alignment}_{left_variable}_{right_variable}",
    )
    st.caption(
        f"The readout box is always visible. Move the cursor horizontally across the graph to update the vertical guide and condition, time, grade, {left_label}, and {right_label}; the last inspected sample remains displayed when the cursor leaves. "
        f"Solid lines / left axis: {left_label}. Dashed lines / right axis: {right_label}."
    )

    st.markdown("#### Select a comparison section for averages")
    xvals = pd.to_numeric(plot["x"], errors="coerce").dropna()
    if xvals.empty:
        return
    x_min, x_max = float(xvals.min()), float(xvals.max())
    if alignment.startswith("Stage"):
        step = 0.05
        slider_label = "Selected protocol section"
        st.caption("The graph still labels the X axis by grade. Use these handles to cut the same stage-aligned section across all files.")
    else:
        diffs = np.diff(np.sort(xvals.unique()))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        step = float(np.median(diffs)) if len(diffs) else 1.0
        step = min(max(step, 0.1), 5.0)
        slider_label = "Selected time range (s)"
    x_range = st.slider(
        slider_label,
        min_value=x_min,
        max_value=x_max,
        value=(x_min, x_max),
        step=float(step),
        format="%.2f" if alignment.startswith("Stage") else "%.1f",
        key=f"multi_section_slider_{alignment}_{left_variable}_{right_variable}",
    )
    x_range = (float(x_range[0]), float(x_range[1]))

    meta, summary = _compare_selected_summaries(analyses, alignment, x_range)
    st.markdown("#### Selected section by condition")
    if not meta.empty:
        st.dataframe(meta, hide_index=True, width="stretch", column_config={
            "Start time (s)": st.column_config.NumberColumn(format="%.1f"),
            "End time (s)": st.column_config.NumberColumn(format="%.1f"),
            "Duration (s)": st.column_config.NumberColumn(format="%.1f"),
        })
    st.markdown("#### Selected section averages")
    if not summary.empty:
        st.dataframe(summary, hide_index=True, width="stretch", column_config={
            "Mean": st.column_config.NumberColumn(format="%.3f"),
            "SD": st.column_config.NumberColumn(format="%.3f"),
            "Min": st.column_config.NumberColumn(format="%.3f"),
            "Max": st.column_config.NumberColumn(format="%.3f"),
        })

    st.markdown("#### Selected section (zoomed)")
    zoom_plot = plot.loc[plot["x"].between(x_range[0], x_range[1], inclusive="both")].copy()
    if zoom_plot.empty:
        st.info("No samples fall inside this selected comparison section.")
        return
    zoom_chart = _compare_chart_spec(
        zoom_plot,
        left_label,
        right_label,
        alignment,
        x_domain=x_range,
        hover_name="multi_zoom_hover",
        grade_changes=_comparison_grade_change_markers(analyses, alignment),
    )
    st.altair_chart(zoom_chart, width="stretch", key=f"multi_zoom_{alignment}_{left_variable}_{right_variable}")
    _comparison_graph_export_controls(
        analyses,
        alignment,
        x_range,
        [left_label, right_label],
        key_prefix=f"multi_{alignment}_{left_variable}_{right_variable}",
        condition_cranks=condition_cranks,
    )

def compare_folded(analyses: dict[str, pd.DataFrame]) -> None:
    st.subheader("Folded comparison across files")
    label = st.selectbox("Folded variable", list(CORE_OPTIONS), key="multi_fold_var")
    variable = CORE_OPTIONS[label]
    frames = [folded_trace(df, variable, condition) for condition, df in analyses.items()]
    frames = [f for f in frames if not f.empty]
    if not frames:
        st.info("No folded data are available."); return
    long = pd.concat(frames, ignore_index=True)
    long["Series"] = long["Condition"].astype(str) + " | " + long["Phase"].astype(str)
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("folded_grade_x:Q", axis=_folded_grade_axis(long)),
        y=alt.Y(f"{variable}:Q", title=label, scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N"),
        tooltip=["Condition:N", "Phase:N", alt.Tooltip("elapsed_time_s:Q", title="Time (s)", format=".1f"), alt.Tooltip("stage_grade_percent:Q", title="Grade (%)", format=".1f"), alt.Tooltip(f"{variable}:Q", format=".3f")],
    ).properties(height=460)
    st.altair_chart(chart, width="stretch")

    folded_export = _folded_export_frame(long, label, variable)
    if not folded_export.empty:
        c1, c2 = st.columns(2)
        c1.download_button(
            "Download folded graph data CSV",
            folded_export.to_csv(index=False).encode("utf-8"),
            "folded_multi_file_graph_data.csv",
            "text/csv",
            key="multi_fold_graph_csv",
        )
        excel = graph_excel_bytes(
            folded_export,
            [label],
            title="Cycling FIT Lab Simple - Folded comparison across files",
            x_column="Grade (%)",
            condition_column="Series",
            graph_pairs=[(label, None)],
            source_data=analyses,
        )
        c2.download_button(
            "Download folded Excel with chart",
            excel,
            "folded_multi_file_chart.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="multi_fold_graph_xlsx",
        )

    parts = []
    for condition, df in analyses.items():
        summary = folded_stage_summary(df, variable, duplicate_peak=True)
        if not summary.empty:
            summary.insert(0, "Condition", condition); parts.append(summary)
    if parts:
        table = pd.concat(parts, ignore_index=True)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download folded multi-file table CSV", table.to_csv(index=False).encode(), "folded_multi_file_table.csv", "text/csv")

def compare_mode() -> None:
    st.header("Compare 2-3 FIT files")
    uploads = st.file_uploader("Upload 2-3 FIT files", type=["fit", "FIT"], accept_multiple_files=True, key="multi_upload")
    if not uploads:
        st.info("Upload two or three FIT files to begin."); return
    if len(uploads) < 2:
        st.info("Add at least one more FIT file."); return
    uploads = uploads[:3]
    conditions = []
    default_cranks = [135.0, 175.0, 170.0]
    st.markdown("#### Conditions")
    for i, f in enumerate(uploads):
        h = sha256(f.getvalue()).hexdigest()
        c1, c2 = st.columns([2, 1])
        label = c1.text_input(f"File {i+1} label", f.name.rsplit(".", 1)[0][:30], key=f"multi_label_{h}")
        crank = c2.number_input(f"Crank length {i+1} (mm)", 100.0, 220.0, default_cranks[i], 2.5, format="%.1f", key=f"multi_crank_{h}")
        conditions.append({"file": f, "hash": h, "label": label.strip() or f"File {i+1}", "crank": float(crank)})
    if len({x["label"] for x in conditions}) != len(conditions):
        st.error("Give each file a different label."); return
    st.markdown("#### Shared bike setup")
    try:
        setup = drivetrain_inputs("multi")
    except ValueError as exc:
        st.error(str(exc)); return
    protocol = protocol_inputs("multi")
    signature = tuple((x["hash"], x["label"], x["crank"]) for x in conditions) + (tuple(setup["chainring_teeth"]), tuple(setup["cassette_teeth"]), setup["wheel_circumference_mm"], tuple(protocol.items()))
    if st.button("Process / update comparison", type="primary", key="multi_process"):
        analyses = {}
        try:
            for item in conditions:
                raw, _fields = parse_fit_bytes(item["file"].getvalue())
                analyses[item["label"]] = process(raw, item["crank"], setup, protocol)
        except Exception as exc:
            st.error(f"Comparison error: {exc}"); return
        st.session_state["simple_multi"] = analyses
        st.session_state["simple_multi_signature"] = signature
    analyses = st.session_state.get("simple_multi")
    if not isinstance(analyses, dict) or st.session_state.get("simple_multi_signature") != signature:
        st.info("Click **Process / update comparison** after the setup is ready."); return
    st.success("Comparison ready: " + " vs ".join(analyses))
    lag_table = _multi_grade_lag_table(analyses)
    if not lag_table.empty:
        st.caption("Grade-boundary timing used for each file:")
        st.dataframe(
            lag_table, hide_index=True, width="stretch",
            column_config={
                "Delay used (s)": st.column_config.NumberColumn(format="%.1f"),
                "Transition MAD (s)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
    condition_cranks = {item["label"]: float(item["crank"]) for item in conditions}
    tabs = st.tabs(["Compare traces", "Sad vs happy gear", "Folded comparison"])
    with tabs[0]:
        options = list(MAIN_GRAPH_OPTIONS)
        left_default = options.index("Cadence (rpm)") if "Cadence (rpm)" in options else 0
        right_default = options.index("Power (W)") if "Power (W)" in options else min(1, len(options) - 1)
        c1, c2, c3 = st.columns([2, 2, 2])
        left_label = c1.selectbox("Left Y-axis variable", options, index=left_default, key="multi_left_var")
        right_label = c2.selectbox("Right Y-axis variable", options, index=right_default, key="multi_right_var")
        alignment = c3.selectbox("Alignment", ["Stage aligned (0-100% within each stage)", "Elapsed time"], key="multi_align")
        left_variable = MAIN_GRAPH_OPTIONS[left_label]
        right_variable = MAIN_GRAPH_OPTIONS[right_label]
        compare_dual_line_chart(
            analyses, left_label, left_variable, right_label, right_variable, alignment,
            condition_cranks=condition_cranks,
        )
        s1, s2 = st.columns(2)
        left_stats = stage_statistics(analyses, left_variable)
        right_stats = stage_statistics(analyses, right_variable)
        with s1:
            st.markdown(f"**Stage statistics: {left_label}**")
            if not left_stats.empty:
                st.dataframe(left_stats, hide_index=True, width="stretch")
        with s2:
            st.markdown(f"**Stage statistics: {right_label}**")
            if not right_stats.empty:
                st.dataframe(right_stats, hide_index=True, width="stretch")
    with tabs[1]:
        st.caption("Happy = final 5 s before each scheduled 60-second stage boundary. Sad isolated shift = the most extreme 3 s mean cadence found within up to 7 s before the shift. Sad shift cluster = if another shift follows <7 s after the first, search the 3 s before that first shift and select the most extreme 1 s cadence interval. Increasing grade uses low cadence; decreasing grade uses high cadence. The lookback does not cross a previous shift or stage start.")
        focus_variables = {
            name: CORE_VARIABLES[name]
            for name in ["Power", "Cadence", "Crank torque", "Crank angular velocity", "Tangential pedal force"]
        }
        comparison_summaries = {
            "Increasing grade": compare_bad_happy(
                analyses, variables=focus_variables, sad_window_s=3.0, happy_window_s=5.0, scope="Increasing"
            ),
            "Decreasing grade": compare_bad_happy(
                analyses, variables=focus_variables, sad_window_s=3.0, happy_window_s=5.0, scope="Decreasing"
            ),
            "Whole trial": compare_bad_happy(
                analyses, variables=focus_variables, sad_window_s=3.0, happy_window_s=5.0, scope="Whole trial"
            ),
        }
        st.download_button(
            "Download 3-section Sad/Happy crank comparison Excel",
            multi_sad_happy_comparison_excel_bytes(
                comparison_summaries,
                condition_cranks=condition_cranks,
                source_data=analyses,
            ),
            "multi_file_sad_happy_crank_comparison.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="multi_sad_happy_three_section_xlsx",
        )
        st.caption(
            "Excel comparison sheets focus on Power, Cadence, Crank torque, Crank angular velocity, and Tangential pedal force. "
            "Rows are grouped by variable, then ordered by crank length."
        )
        scopes = [
            ("Increasing grade", "Increasing", "increasing"),
            ("Decreasing grade", "Decreasing", "decreasing"),
            ("Whole trial", "Whole trial", "whole"),
        ]
        scope_tabs = st.tabs([label for label, _scope, _slug in scopes])
        for scope_tab, (label, scope, slug) in zip(scope_tabs, scopes):
            with scope_tab:
                bh = compare_bad_happy(analyses, sad_window_s=3.0, happy_window_s=5.0, scope=scope)
                st.dataframe(bh, hide_index=True, width="stretch")
                sad_parts = []
                happy_parts = []
                for condition, condition_df in analyses.items():
                    sad_part, happy_part = paired_gear_windows(condition_df, sad_window_s=3.0, happy_window_s=5.0, scope=scope)
                    if not sad_part.empty:
                        sad_part.insert(0, "Condition", condition)
                        sad_parts.append(sad_part)
                    if not happy_part.empty:
                        happy_part.insert(0, "Condition", condition)
                        happy_parts.append(happy_part)
                sad_events = pd.concat(sad_parts, ignore_index=True) if sad_parts else pd.DataFrame()
                happy_events = pd.concat(happy_parts, ignore_index=True) if happy_parts else pd.DataFrame()
                if not bh.empty:
                    st.download_button(
                        "Download multi-file Sad/Happy summary CSV",
                        bh.to_csv(index=False).encode(),
                        f"multi_file_sad_happy_{slug}.csv",
                        "text/csv",
                        key=f"multi_sad_happy_{slug}_dl",
                    )
                c1, c2 = st.columns(2)
                with c1:
                    with st.expander(f"Sad gear events ({len(sad_events)})", expanded=False):
                        st.dataframe(sad_events, hide_index=True, width="stretch")
                        if not sad_events.empty:
                            st.download_button("Download multi-file sad gear windows CSV", sad_events.to_csv(index=False).encode(), f"multi_file_sad_windows_{slug}.csv", "text/csv", key=f"multi_sad_events_{slug}_csv")
                with c2:
                    with st.expander(f"Happy gear events ({len(happy_events)})", expanded=False):
                        st.dataframe(happy_events, hide_index=True, width="stretch")
                        if not happy_events.empty:
                            st.download_button("Download multi-file happy gear windows CSV", happy_events.to_csv(index=False).encode(), f"multi_file_happy_windows_{slug}.csv", "text/csv", key=f"multi_happy_events_{slug}_csv")
    with tabs[2]:
        compare_folded(analyses)


st.title("Cycling FIT Lab Simple")
st.caption("Core cycling biomechanics, drivetrain ratios, folded grade comparison, cadence-selected isolated/cluster Sad gear windows, and 5-second Happy gear windows.")
st.info("FIT files can contain GPS/location and timestamps. This simplified app displays and exports only the selected cycling-analysis fields, not GPS coordinates.")
mode = st.radio("Analysis mode", ["Single FIT file", "Compare 2-3 FIT files"], horizontal=True)
if mode == "Single FIT file":
    single_mode()
else:
    compare_mode()
