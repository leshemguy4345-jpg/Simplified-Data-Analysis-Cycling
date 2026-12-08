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
from src.gear_windows import CORE_VARIABLES, bad_gear_windows, happy_gear_windows, bad_happy_summary, compare_bad_happy
from src.gearing import straight_block_teeth
from src.multifile import add_stage_progress, stage_statistics
from src.plot_utils import padded_axis_domain
from src.stages import STAGE_DURATION_S


st.set_page_config(page_title="Cycling FIT Lab Simple", page_icon="🚴", layout="wide")

CORE_OPTIONS = {f"{label} ({units})" if units != "ratio" else label: col for label, (col, units) in CORE_VARIABLES.items()}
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
        lag = st.number_input(
            "Grade channel delay (s), advanced", min_value=0.0, max_value=15.0, value=0.0,
            step=0.5, format="%.1f", key=f"{prefix}_lag",
        )
    return {"protocol_start_offset_s": float(start_offset), "protocol_refine_boundaries": bool(refine), "protocol_grade_lag_s": float(lag)}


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
    )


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


def line_chart(df: pd.DataFrame, variable_label: str, variable: str) -> None:
    plot = pd.DataFrame({
        "elapsed_time_s": pd.to_numeric(df.get("elapsed_time_s"), errors="coerce"),
        "value": pd.to_numeric(df.get(variable), errors="coerce"),
        "stage": pd.to_numeric(df.get("stage_number"), errors="coerce"),
        "grade": pd.to_numeric(df.get("stage_grade_percent"), errors="coerce"),
    }).dropna(subset=["elapsed_time_s", "value"])
    if plot.empty:
        st.info("No usable data are available for this variable.")
        return
    domain = padded_axis_domain(plot["value"])
    chart = alt.Chart(plot).mark_line(clip=True).encode(
        x=alt.X("elapsed_time_s:Q", title="Elapsed time (s)"),
        y=alt.Y("value:Q", title=variable_label, scale=alt.Scale(domain=list(domain), zero=False, nice=False) if domain else alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("elapsed_time_s:Q", title="Time (s)", format=".1f"),
            alt.Tooltip("value:Q", title=variable_label, format=".3f"),
            alt.Tooltip("stage:Q", title="Stage", format=".0f"),
            alt.Tooltip("grade:Q", title="Grade (%)", format=".1f"),
        ],
    ).properties(height=460)
    boundaries = stage_boundary_frame(df)
    if not boundaries.empty:
        rules = alt.Chart(boundaries.iloc[1:]).mark_rule(strokeDash=[5, 5], opacity=0.45).encode(x="boundary:Q")
        chart = chart + rules
    st.altair_chart(chart, width="stretch")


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
    inc["folded_elapsed_s"] = inc["elapsed_time_s"] - float(inc["elapsed_time_s"].min())
    dec["folded_elapsed_s"] = float(dec["elapsed_time_s"].max()) - dec["elapsed_time_s"]
    inc["Phase"] = "Increasing"
    dec["Phase"] = "Decreasing"
    out = pd.concat([inc, dec], ignore_index=True)
    out["Condition"] = condition if condition is not None else "Ride"
    return out.sort_values(["Condition", "Phase", "folded_elapsed_s"]).reset_index(drop=True)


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
        x=alt.X("folded_elapsed_s:Q", title="Folded elapsed time (s)"),
        y=alt.Y(f"{variable}:Q", title=label, scale=alt.Scale(domain=list(domain), zero=False, nice=False) if domain else alt.Scale(zero=False)),
        color=alt.Color("Phase:N", sort=["Increasing", "Decreasing"]),
        tooltip=["Phase:N", alt.Tooltip("folded_elapsed_s:Q", format=".1f"), alt.Tooltip("stage_grade_percent:Q", title="Grade (%)", format=".1f"), alt.Tooltip(f"{variable}:Q", format=".3f")],
    ).properties(height=430)
    st.altair_chart(chart, width="stretch")
    diff = folded_difference_table(df, variable)
    if not diff.empty:
        st.dataframe(diff, hide_index=True, width="stretch")
        st.download_button("Download folded comparison CSV", diff.to_csv(index=False).encode(), "folded_comparison.csv", "text/csv", key=f"{key_prefix}_fold_dl")


def gear_window_section(df: pd.DataFrame, key_prefix: str = "single") -> None:
    st.subheader("5-second bad gear vs happy gear")
    st.caption(
        "Bad gear = the 5.0 s immediately before each confirmed gear shift. Happy gear = the 5.0 s immediately before each grade change. "
        "Each event is averaged first, then the event-level means are summarized."
    )
    summary = bad_happy_summary(df, window_s=5.0)
    st.dataframe(summary, hide_index=True, width="stretch", column_config={
        "Bad gear mean": st.column_config.NumberColumn(format="%.3f"),
        "Bad gear SD": st.column_config.NumberColumn(format="%.3f"),
        "Happy gear mean": st.column_config.NumberColumn(format="%.3f"),
        "Happy gear SD": st.column_config.NumberColumn(format="%.3f"),
        "Bad - happy": st.column_config.NumberColumn(format="%.3f"),
    })
    bad = bad_gear_windows(df, window_s=5.0)
    happy = happy_gear_windows(df, window_s=5.0)
    c1, c2 = st.columns(2)
    with c1:
        with st.expander(f"Bad gear events ({len(bad)})", expanded=False):
            st.dataframe(bad, hide_index=True, width="stretch")
            if not bad.empty:
                st.download_button("Download bad gear windows", bad.to_csv(index=False).encode(), "bad_gear_5s_windows.csv", "text/csv", key=f"{key_prefix}_bad_dl")
    with c2:
        with st.expander(f"Happy gear events ({len(happy)})", expanded=False):
            st.dataframe(happy, hide_index=True, width="stretch")
            if not happy.empty:
                st.download_button("Download happy gear windows", happy.to_csv(index=False).encode(), "happy_gear_5s_windows.csv", "text/csv", key=f"{key_prefix}_happy_dl")


def raw_export(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in DISPLAY_COLUMNS if c in df.columns]
    return df[cols].copy()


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
    tabs = st.tabs(["Graph", "Bad vs happy gear", "Folded comparison", "Raw data"])
    with tabs[0]:
        label = st.selectbox("Variable", list(CORE_OPTIONS), key="single_graph_var")
        line_chart(df, label, CORE_OPTIONS[label])
    with tabs[1]:
        gear_window_section(df)
    with tabs[2]:
        folded_section(df)
    with tabs[3]:
        export = raw_export(df)
        st.dataframe(export, hide_index=True, width="stretch")
        st.download_button("Download simplified processed CSV", export.to_csv(index=False).encode(), "cycling_fit_simple_analysis.csv", "text/csv")


def compare_line_chart(analyses: dict[str, pd.DataFrame], label: str, variable: str, alignment: str) -> None:
    frames = []
    xcol = "elapsed_time_s"
    xtitle = "Elapsed time (s)"
    for condition, df in analyses.items():
        work = add_stage_progress(df) if alignment.startswith("Stage") else df.copy()
        if alignment.startswith("Stage"):
            xcol = "stage_position"; xtitle = "Protocol position (stage-normalized)"
        tmp = pd.DataFrame({"x": pd.to_numeric(work.get(xcol), errors="coerce"), "value": pd.to_numeric(work.get(variable), errors="coerce")}).dropna()
        tmp["Condition"] = condition
        frames.append(tmp)
    long = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if long.empty:
        st.info("No usable comparison data."); return
    domain = padded_axis_domain(long["value"])
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("x:Q", title=xtitle),
        y=alt.Y("value:Q", title=label, scale=alt.Scale(domain=list(domain), zero=False, nice=False) if domain else alt.Scale(zero=False)),
        color=alt.Color("Condition:N"),
        tooltip=["Condition:N", alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("value:Q", title=label, format=".3f")],
    ).properties(height=460)
    if alignment.startswith("Stage"):
        boundaries = pd.DataFrame({"x": np.arange(1, 13, dtype=float)})
        chart = chart + alt.Chart(boundaries).mark_rule(strokeDash=[5, 5], opacity=0.35).encode(x="x:Q")
    st.altair_chart(chart, width="stretch")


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
        x=alt.X("folded_elapsed_s:Q", title="Folded elapsed time (s)"),
        y=alt.Y(f"{variable}:Q", title=label, scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N"),
        tooltip=["Condition:N", "Phase:N", alt.Tooltip("stage_grade_percent:Q", title="Grade (%)", format=".1f"), alt.Tooltip(f"{variable}:Q", format=".3f")],
    ).properties(height=460)
    st.altair_chart(chart, width="stretch")
    parts = []
    for condition, df in analyses.items():
        s = folded_stage_summary(df, variable, duplicate_peak=True)
        if not s.empty:
            s.insert(0, "Condition", condition); parts.append(s)
    if parts:
        table = pd.concat(parts, ignore_index=True)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download folded multi-file table", table.to_csv(index=False).encode(), "folded_multi_file.csv", "text/csv")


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
    tabs = st.tabs(["Compare traces", "Bad vs happy gear", "Folded comparison"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        label = c1.selectbox("Variable", list(CORE_OPTIONS), key="multi_var")
        alignment = c2.selectbox("Alignment", ["Stage aligned (0-100% within each stage)", "Elapsed time"], key="multi_align")
        variable = CORE_OPTIONS[label]
        compare_line_chart(analyses, label, variable, alignment)
        stats = stage_statistics(analyses, variable)
        if not stats.empty:
            st.dataframe(stats, hide_index=True, width="stretch")
    with tabs[1]:
        st.caption("Same 5-second definitions as the single-file view, summarized separately for each condition.")
        bh = compare_bad_happy(analyses, window_s=5.0)
        st.dataframe(bh, hide_index=True, width="stretch")
        if not bh.empty:
            st.download_button("Download multi-file bad/happy summary", bh.to_csv(index=False).encode(), "multi_file_bad_happy.csv", "text/csv")
    with tabs[2]:
        compare_folded(analyses)


st.title("Cycling FIT Lab Simple")
st.caption("Core cycling biomechanics, drivetrain ratios, folded grade comparison, and 5-second bad-gear vs happy-gear windows.")
st.info("FIT files can contain GPS/location and timestamps. This simplified app displays and exports only the selected cycling-analysis fields, not GPS coordinates.")
mode = st.radio("Analysis mode", ["Single FIT file", "Compare 2-3 FIT files"], horizontal=True)
if mode == "Single FIT file":
    single_mode()
else:
    compare_mode()
