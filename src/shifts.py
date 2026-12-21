from __future__ import annotations

import numpy as np
import pandas as pd


# (source column, output pre-shift column)
PRE_SHIFT_METRICS = [
    ("power", "power_before_shift_W"),
    ("cadence", "cadence_before_shift_rpm"),
    ("crank_torque_Nm", "crank_torque_before_shift_Nm"),
    ("work_per_revolution_J", "work_per_revolution_before_shift_J"),
    ("effective_tangential_force_N", "tangential_force_before_shift_N"),
    ("pedal_force_impulse_per_rev_N_s", "pedal_force_impulse_before_shift_N_s"),
    ("torque_impulse_Nm_s", "torque_impulse_before_shift_Nm_s"),
    ("pedal_path_velocity_m_s", "pedal_path_velocity_before_shift_m_s"),
    ("cyclic_velocity_m_s2", "cyclic_velocity_before_shift_m_s2"),
    ("phase_reference_cadence_rpm", "phase_reference_cadence_before_shift_rpm"),
    ("phase_cadence_ratio", "phase_cadence_ratio_before_shift"),
    ("relative_cadence_error_phase", "relative_cadence_error_phase_before_shift"),
    ("relative_cadence_error_phase_percent", "relative_cadence_error_phase_before_shift_percent"),
    ("local_reference_cadence_rpm", "local_reference_cadence_before_shift_rpm"),
    ("local_cadence_ratio", "local_cadence_ratio_before_shift"),
    ("local_relative_cadence_error", "local_relative_cadence_error_before_shift"),
    ("local_relative_cadence_error_percent", "local_relative_cadence_error_before_shift_percent"),
    ("cadence_rate_5s_rpm_per_s", "cadence_rate_5s_before_shift_rpm_per_s"),
    ("cadence_log_rate_5s_percent_per_s", "cadence_log_rate_5s_before_shift_percent_per_s"),
    ("accumulated_abs_cadence_error_s", "accumulated_abs_cadence_error_before_shift_s"),
    ("accumulated_cadence_error_outside_5pct_s", "accumulated_cadence_error_outside_5pct_before_shift_s"),
    ("normalized_torque_ratio", "normalized_torque_before_shift_ratio"),
    ("normalized_torque_impulse_ratio", "normalized_torque_impulse_before_shift_ratio"),
]


PRE_SHIFT_SUMMARY_SPECS = [
    ("Power", "power_before_shift_W", "W", True),
    ("Cadence", "cadence_before_shift_rpm", "rpm", True),
    ("Phase cadence ratio", "phase_cadence_ratio_before_shift", "ratio", True),
    ("Relative cadence error (phase)", "relative_cadence_error_phase_before_shift_percent", "%", False),
    ("Local reference cadence", "local_reference_cadence_before_shift_rpm", "rpm", True),
    ("Local cadence ratio", "local_cadence_ratio_before_shift", "ratio", True),
    ("Local relative cadence error", "local_relative_cadence_error_before_shift_percent", "%", False),
    ("Cadence rate of change (5 s)", "cadence_rate_5s_before_shift_rpm_per_s", "rpm/s", False),
    ("Cadence log rate (5 s)", "cadence_log_rate_5s_before_shift_percent_per_s", "%/s", False),
    ("Accumulated |cadence error|", "accumulated_abs_cadence_error_before_shift_s", "s", True),
    ("Accumulated error outside ±5%", "accumulated_cadence_error_outside_5pct_before_shift_s", "s", True),
    ("Crank torque", "crank_torque_before_shift_Nm", "N*m", True),
    ("Work / revolution", "work_per_revolution_before_shift_J", "J", True),
    ("Tangential force", "tangential_force_before_shift_N", "N", True),
    ("Pedal-force impulse / revolution", "pedal_force_impulse_before_shift_N_s", "N*s", True),
    ("Torque impulse / revolution", "torque_impulse_before_shift_Nm_s", "N*m*s", True),
    ("Normalized torque", "normalized_torque_before_shift_ratio", "ratio", True),
    ("Normalized torque impulse", "normalized_torque_impulse_before_shift_ratio", "ratio", True),
    ("Pedal path velocity", "pedal_path_velocity_before_shift_m_s", "m/s", True),
    ("Cyclic velocity", "cyclic_velocity_before_shift_m_s2", "m/s^2", True),
]


def _ratio_clusters(values: pd.Series, tolerance: float = 0.015) -> dict[float, tuple[int, float]]:
    """Cluster nearly equivalent physical ratios.

    Speed/cadence inference can alternate between two front/rear combinations
    whose ratios are effectively the same. Such alternation is not reliable
    evidence of a real shift. A 1.5% span is intentionally much smaller than a
    normal adjacent rear-cog step, while absorbing common cross-chainring ratio
    duplicates.
    """
    unique = sorted({float(v) for v in pd.to_numeric(values, errors="coerce") if np.isfinite(v) and v > 0})
    if not unique:
        return {}

    clusters: list[list[float]] = []
    for value in unique:
        if not clusters:
            clusters.append([value])
            continue
        trial = clusters[-1] + [value]
        lo, hi = min(trial), max(trial)
        midpoint = (lo + hi) / 2.0
        if midpoint > 0 and (hi - lo) / midpoint <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])

    mapping: dict[float, tuple[int, float]] = {}
    for cluster_id, cluster in enumerate(clusters, start=1):
        center = float(np.median(cluster))
        for value in cluster:
            mapping[value] = (cluster_id, center)
    return mapping


def _representative_labels(
    ratios: pd.Series,
    labels: pd.Series,
    cluster_map: dict[float, tuple[int, float]],
) -> dict[int, str]:
    grouped: dict[int, list[str]] = {}
    for ratio, label in zip(pd.to_numeric(ratios, errors="coerce"), labels.astype("string")):
        if not np.isfinite(ratio) or pd.isna(label):
            continue
        key = float(ratio)
        if key not in cluster_map:
            continue
        cluster_id = cluster_map[key][0]
        grouped.setdefault(cluster_id, []).append(str(label))

    result: dict[int, str] = {}
    for cluster_id, vals in grouped.items():
        # mode, with deterministic tie-breaking
        counts = pd.Series(vals).value_counts()
        max_count = int(counts.max())
        result[cluster_id] = sorted(counts[counts == max_count].index.tolist())[0]
    return result


def detect_stable_gear_states(
    df: pd.DataFrame,
    gear_label_col: str = "matched_gear_label",
    gear_ratio_col: str = "matched_gear_ratio",
    time_col: str = "elapsed_time_s",
    equivalent_ratio_tolerance: float = 0.015,
    min_persistence_s: float = 3.0,
) -> pd.DataFrame:
    """Return robust inferred gear states and confirmed shift onsets.

    The detector has two safeguards against false shifts:
      1. ratios within ``equivalent_ratio_tolerance`` are treated as the same
         effective gear state because speed/cadence cannot reliably distinguish
         near-identical front/rear combinations;
      2. a new state must persist for ``min_persistence_s`` before it is
         accepted. The reported shift time is back-dated to the first sample of
         that persistent run, so pre-shift metrics still refer to the sample
         immediately before the apparent shift.

    Short-lived one- or two-sample gear flips are retained as diagnostics but
    suppressed as shifts.
    """
    out = pd.DataFrame(index=df.index)
    out["detected_gear_ratio"] = np.nan
    out["detected_gear_label"] = pd.Series(pd.NA, index=df.index, dtype="string")
    out["gear_state_cluster"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    out["gear_state_transient_suppressed"] = False
    out["confirmed_shift_onset"] = False

    if gear_ratio_col not in df.columns or gear_label_col not in df.columns or df.empty:
        return out

    ratios = pd.to_numeric(df[gear_ratio_col], errors="coerce")
    labels = df[gear_label_col].astype("string")
    cluster_map = _ratio_clusters(ratios, equivalent_ratio_tolerance)
    if not cluster_map:
        return out

    representative = _representative_labels(ratios, labels, cluster_map)
    raw_cluster = pd.Series(pd.NA, index=df.index, dtype="Int64")
    cluster_center = pd.Series(np.nan, index=df.index, dtype=float)
    for idx, ratio in ratios.items():
        if np.isfinite(ratio) and float(ratio) in cluster_map:
            cid, center = cluster_map[float(ratio)]
            raw_cluster.at[idx] = cid
            cluster_center.at[idx] = center

    times = pd.to_numeric(df[time_col], errors="coerce") if time_col in df.columns else pd.Series(np.arange(len(df), dtype=float), index=df.index)
    valid_dts = times.diff().dropna()
    valid_dts = valid_dts[(valid_dts > 0) & np.isfinite(valid_dts)]
    typical_dt = float(valid_dts.median()) if len(valid_dts) else 1.0
    if not np.isfinite(typical_dt) or typical_dt <= 0:
        typical_dt = 1.0

    # Build contiguous runs. Missing states are explicit gaps.
    runs: list[dict] = []
    positions = list(range(len(df)))
    if not positions:
        return out
    start = 0
    prev = raw_cluster.iloc[0]
    for pos in range(1, len(df)):
        cur = raw_cluster.iloc[pos]
        same = (pd.isna(cur) and pd.isna(prev)) or (pd.notna(cur) and pd.notna(prev) and int(cur) == int(prev))
        if not same:
            runs.append({"start": start, "end": pos - 1, "cluster": prev})
            start = pos
        prev = cur
    runs.append({"start": start, "end": len(df) - 1, "cluster": prev})

    for run in runs:
        if pd.isna(run["cluster"]):
            run["duration"] = 0.0
            run["stable"] = False
            continue
        t0 = times.iloc[run["start"]]
        t1 = times.iloc[run["end"]]
        if np.isfinite(t0) and np.isfinite(t1):
            duration = max(typical_dt, float(t1 - t0 + typical_dt))
        else:
            duration = float(run["end"] - run["start"] + 1) * typical_dt
        run["duration"] = duration
        run["stable"] = duration >= min_persistence_s

    stable_runs = [r for r in runs if r.get("stable")]
    if not stable_runs:
        return out

    # Use the first confirmed state as the initial state and back-fill any noisy
    # samples before it. Then hold the last confirmed state across short flips.
    current_cluster = int(stable_runs[0]["cluster"])
    first_start = int(stable_runs[0]["start"])
    detected = pd.Series(current_cluster, index=df.index, dtype="Int64")

    # Missing samples remain missing; they should not create an inferred shift.
    detected.loc[raw_cluster.isna()] = pd.NA

    stable_run_by_start = {int(r["start"]): r for r in stable_runs}
    for run in runs:
        s, e = int(run["start"]), int(run["end"])
        if pd.isna(run["cluster"]):
            continue
        cid = int(run["cluster"])
        if run.get("stable"):
            if s != first_start and cid != current_cluster:
                # Do not claim a shift across a data gap because the actual
                # transition time is unknown.
                previous_row_valid = s > 0 and pd.notna(raw_cluster.iloc[s - 1])
                if previous_row_valid:
                    out.iloc[s, out.columns.get_loc("confirmed_shift_onset")] = True
                current_cluster = cid
            detected.iloc[s : e + 1] = current_cluster
        else:
            # Suppress transient flips and keep the last confirmed state.
            detected.iloc[s : e + 1] = current_cluster
            out.iloc[s : e + 1, out.columns.get_loc("gear_state_transient_suppressed")] = True

    # If there are stable states after an invalid gap, update displayed state at
    # that stable run without creating a shift event across the gap.
    for run in stable_runs:
        s, e = int(run["start"]), int(run["end"])
        cid = int(run["cluster"])
        detected.iloc[s : e + 1] = cid
        # carry this stable state forward through following short non-missing runs
        pos = e + 1
        while pos < len(df) and pd.notna(raw_cluster.iloc[pos]):
            if pos in stable_run_by_start and int(stable_run_by_start[pos]["cluster"]) != cid:
                break
            if not bool(out.iloc[pos]["confirmed_shift_onset"]):
                detected.iloc[pos] = cid
            pos += 1

    out["gear_state_cluster"] = detected

    # Assign a representative gear label *locally* for each contiguous detected
    # state segment.  A ratio cluster can contain near-equivalent combinations
    # from different chainrings (for example 28x18 and 41x26).  Using one global
    # label for that cluster across the whole ride can therefore make a later
    # rear-cog shift look like an impossible front-ring reversal.  The stateful
    # matcher has already inferred a phase-plausible chainring path, so preserve
    # that local label here rather than borrowing a label from another part of
    # the trial.
    detected_values = detected.tolist()
    seg_start = 0
    while seg_start < len(df):
        cid_value = detected_values[seg_start]
        if pd.isna(cid_value):
            seg_start += 1
            continue
        cid = int(cid_value)
        seg_end = seg_start
        while seg_end + 1 < len(df):
            nxt = detected_values[seg_end + 1]
            if pd.isna(nxt) or int(nxt) != cid:
                break
            seg_end += 1

        seg_positions = list(range(seg_start, seg_end + 1))
        local_labels = []
        local_ratios = []
        for pos in seg_positions:
            # Only use samples that actually belonged to this ratio cluster.
            # Suppressed transient rows may carry the detected state but should
            # not vote for its physical front/rear label.
            rcid = raw_cluster.iloc[pos]
            label = labels.iloc[pos]
            ratio = ratios.iloc[pos]
            if pd.notna(rcid) and int(rcid) == cid and pd.notna(label):
                local_labels.append(str(label))
                if np.isfinite(ratio):
                    local_ratios.append((str(label), float(ratio)))

        if local_labels:
            counts = pd.Series(local_labels).value_counts()
            max_count = int(counts.max())
            # Deterministic tie-break: prefer the label nearest the center of
            # this local segment, then lexical order only as a final fallback.
            tied = set(counts[counts == max_count].index.tolist())
            center_pos = (seg_start + seg_end) / 2.0
            ranked = []
            for label in tied:
                label_positions = [
                    pos for pos in seg_positions
                    if pd.notna(labels.iloc[pos]) and str(labels.iloc[pos]) == label
                    and pd.notna(raw_cluster.iloc[pos]) and int(raw_cluster.iloc[pos]) == cid
                ]
                distance = min((abs(pos - center_pos) for pos in label_positions), default=np.inf)
                ranked.append((distance, label))
            chosen_label = sorted(ranked)[0][1]

            chosen_ratios = [r for lab, r in local_ratios if lab == chosen_label]
            chosen_ratio = float(np.median(chosen_ratios)) if chosen_ratios else np.nan
        else:
            # Fallback for unusual cases where a detected segment contains only
            # held/suppressed rows.  Retain the old cluster-level representative.
            chosen_label = representative.get(cid)
            centers = [center for _, (cluster_id, center) in cluster_map.items() if cluster_id == cid]
            chosen_ratio = float(centers[0]) if centers else np.nan

        idx_slice = df.index[seg_start : seg_end + 1]
        if chosen_label is not None:
            out.loc[idx_slice, "detected_gear_label"] = str(chosen_label)
        if np.isfinite(chosen_ratio):
            out.loc[idx_slice, "detected_gear_ratio"] = float(chosen_ratio)

        seg_start = seg_end + 1

    return out


def add_gear_shift_columns(
    df: pd.DataFrame,
    gear_label_col: str = "matched_gear_label",
    gear_ratio_col: str = "matched_gear_ratio",
    time_col: str = "elapsed_time_s",
    equivalent_ratio_tolerance: float = 0.015,
    min_persistence_s: float = 3.0,
) -> pd.DataFrame:
    """Mark robust inferred gear transitions and capture pre-shift metrics.

    Raw nearest-gear matching remains untouched. Gear-shift events are generated
    from the robust state detector, which suppresses near-equivalent ratio swaps
    and requires a new state to persist before calling it a shift.
    """
    out = df.copy()

    stable = detect_stable_gear_states(
        out,
        gear_label_col=gear_label_col,
        gear_ratio_col=gear_ratio_col,
        time_col=time_col,
        equivalent_ratio_tolerance=equivalent_ratio_tolerance,
        min_persistence_s=min_persistence_s,
    )
    for col in stable.columns:
        out[col] = stable[col]

    out["gear_shift"] = False
    out["gear_shift_marker"] = ""
    out["gear_from"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["gear_to"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["gear_ratio_from"] = np.nan
    out["gear_ratio_to"] = np.nan
    out["gear_shift_direction"] = pd.Series(pd.NA, index=out.index, dtype="string")
    for _, output_col in PRE_SHIFT_METRICS:
        out[output_col] = np.nan
    out["pre_shift_time_s"] = np.nan
    out["shift_time_s"] = np.nan

    shift_mask = out["confirmed_shift_onset"].fillna(False).astype(bool)
    out.loc[shift_mask, "gear_shift"] = True
    out.loc[shift_mask, "gear_shift_marker"] = "GEAR SHIFT"

    detected_labels = out["detected_gear_label"].astype("string")
    detected_ratios = pd.to_numeric(out["detected_gear_ratio"], errors="coerce")

    for idx in out.index[shift_mask]:
        pos = out.index.get_loc(idx)
        if not isinstance(pos, (int, np.integer)) or pos <= 0:
            continue
        prev_idx = out.index[pos - 1]
        out.at[idx, "gear_from"] = detected_labels.at[prev_idx]
        out.at[idx, "gear_to"] = detected_labels.at[idx]
        out.at[idx, "gear_ratio_from"] = detected_ratios.at[prev_idx]
        out.at[idx, "gear_ratio_to"] = detected_ratios.at[idx]
        if np.isfinite(out.at[idx, "gear_ratio_from"]) and np.isfinite(out.at[idx, "gear_ratio_to"]):
            if out.at[idx, "gear_ratio_to"] > out.at[idx, "gear_ratio_from"]:
                out.at[idx, "gear_shift_direction"] = "Harder"
            elif out.at[idx, "gear_ratio_to"] < out.at[idx, "gear_ratio_from"]:
                out.at[idx, "gear_shift_direction"] = "Easier"

        for source_col, output_col in PRE_SHIFT_METRICS:
            if source_col in out.columns:
                value = pd.to_numeric(pd.Series([out.at[prev_idx, source_col]]), errors="coerce").iloc[0]
                out.at[idx, output_col] = value
        if time_col in out.columns:
            out.at[idx, "pre_shift_time_s"] = pd.to_numeric(pd.Series([out.at[prev_idx, time_col]]), errors="coerce").iloc[0]
            out.at[idx, "shift_time_s"] = pd.to_numeric(pd.Series([out.at[idx, time_col]]), errors="coerce").iloc[0]

    return out


def gear_shift_events(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per confirmed gear shift with analysis-friendly columns."""
    if "gear_shift" not in df.columns:
        return pd.DataFrame()

    events = df.loc[df["gear_shift"].fillna(False)].copy()
    if events.empty:
        return events

    preferred = [
        "shift_time_s",
        "elapsed_time",
        "stage_number",
        "stage_grade_percent",
        "grade_phase",
        "gear_from",
        "gear_to",
        "gear_ratio_from",
        "gear_ratio_to",
        "gear_shift_direction",
    ] + [output for _, output in PRE_SHIFT_METRICS] + [
        "cadence",
        "power",
        "speed_kmh",
        "calculated_gear_ratio",
        "matched_gear_ratio",
        "detected_gear_ratio",
        "detected_gear_label",
    ]
    return events[[c for c in preferred if c in events.columns]].copy()


def _cv_percent(values: pd.Series) -> float:
    if len(values) < 2:
        return np.nan
    mean = float(values.mean())
    if not np.isfinite(mean) or abs(mean) < 1e-12:
        return np.nan
    return float(values.std(ddof=1) / abs(mean) * 100.0)


def pre_shift_metric_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Summarize candidate metrics immediately before supplied shift events."""
    rows = []
    for label, column, units, cv_allowed in PRE_SHIFT_SUMMARY_SPECS:
        if column in events.columns:
            values = pd.to_numeric(events[column], errors="coerce").dropna()
        else:
            values = pd.Series(dtype=float)
        rows.append(
            {
                "metric": label,
                "units": units,
                "n_shifts": int(len(values)),
                "mean": float(values.mean()) if len(values) else np.nan,
                "sd": float(values.std(ddof=1)) if len(values) >= 2 else np.nan,
                "cv_percent": _cv_percent(values) if cv_allowed else np.nan,
            }
        )
    return pd.DataFrame(rows)
