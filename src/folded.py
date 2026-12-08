from __future__ import annotations

import numpy as np
import pandas as pd


def _phase_and_peak(df: pd.DataFrame) -> tuple[pd.Series, float, int | None]:
    stage = pd.to_numeric(df.get("stage_number"), errors="coerce")
    grade = pd.to_numeric(df.get("stage_grade_percent"), errors="coerce")
    valid = pd.DataFrame({"stage": stage, "grade": grade}).dropna()
    if valid.empty:
        return pd.Series(pd.NA, index=df.index, dtype="string"), np.nan, None
    peak = float(valid["grade"].max())
    peak_stage = int(valid.loc[valid["grade"].eq(peak), "stage"].min())
    if "grade_phase" in df.columns:
        phase = df["grade_phase"].astype("string")
    else:
        phase = pd.Series(pd.NA, index=df.index, dtype="string")
        phase.loc[stage.le(peak_stage)] = "Increasing"
        phase.loc[stage.gt(peak_stage)] = "Decreasing"
    return phase, peak, peak_stage


def add_folded_protocol_position(df: pd.DataFrame) -> pd.DataFrame:
    """Map increasing and decreasing halves onto a common 0->peak protocol axis.

    Each nominal protocol grade stage occupies one unit on the folded x-axis.
    The decreasing half is reversed within stage so equivalent portions of a
    grade stage align with the increasing half. The shared peak stage is placed
    at the peak coordinate rather than duplicated as a full interval.
    """
    out = df.copy()
    if "stage_number" not in out.columns or "stage_grade_percent" not in out.columns or "elapsed_time_s" not in out.columns:
        out["fold_phase"] = pd.NA
        out["folded_position"] = np.nan
        out["stage_progress"] = np.nan
        return out

    stage = pd.to_numeric(out["stage_number"], errors="coerce")
    grade = pd.to_numeric(out["stage_grade_percent"], errors="coerce")
    elapsed = pd.to_numeric(out["elapsed_time_s"], errors="coerce")
    phase, peak, peak_stage = _phase_and_peak(out)
    if "protocol_grade_step_percent" in out.columns:
        step_vals = pd.to_numeric(out["protocol_grade_step_percent"], errors="coerce").dropna()
        grade_step = float(step_vals.iloc[0]) if not step_vals.empty else np.nan
    else:
        grade_step = np.nan
    if not np.isfinite(grade_step) or grade_step <= 0:
        unique_grades = sorted(float(x) for x in grade.dropna().unique())
        diffs = [b - a for a, b in zip(unique_grades[:-1], unique_grades[1:]) if b - a > 1e-9]
        grade_step = min(diffs) if diffs else 0.5

    progress = pd.Series(np.nan, index=out.index, dtype=float)
    for stage_num in sorted(stage.dropna().unique()):
        mask = stage.eq(stage_num) & elapsed.notna()
        if not mask.any():
            continue
        times = elapsed.loc[mask]
        start, end = float(times.min()), float(times.max())
        if end <= start:
            progress.loc[mask] = 0.0
        else:
            progress.loc[mask] = ((times - start) / (end - start)).clip(0.0, 1.0)

    folded = pd.Series(np.nan, index=out.index, dtype=float)
    inc = phase.eq("Increasing") & grade.notna() & progress.notna()
    dec = phase.eq("Decreasing") & grade.notna() & progress.notna()
    # One unit corresponds to one protocol grade stage.
    folded.loc[inc] = grade.loc[inc] / grade_step + progress.loc[inc]
    folded.loc[dec] = grade.loc[dec] / grade_step + (1.0 - progress.loc[dec])
    if peak_stage is not None:
        peak_mask = stage.eq(peak_stage)
        folded.loc[peak_mask] = peak / grade_step

    out["fold_phase"] = phase
    out["stage_progress"] = progress
    out["folded_position"] = folded
    out["folded_grade_equivalent_percent"] = folded * grade_step
    out["protocol_peak_grade_percent"] = peak
    out["protocol_grade_step_percent"] = grade_step
    return out


def folded_stage_summary(df: pd.DataFrame, variable: str, duplicate_peak: bool = True) -> pd.DataFrame:
    """Mean/SD/N by grade for increasing and decreasing protocol halves."""
    if variable not in df.columns:
        return pd.DataFrame()
    work = add_folded_protocol_position(df)
    value = pd.to_numeric(work[variable], errors="coerce")
    grade = pd.to_numeric(work["stage_grade_percent"], errors="coerce")
    phase = work["fold_phase"].astype("string")
    tmp = pd.DataFrame({"phase": phase, "grade": grade, "value": value}).dropna()
    if tmp.empty:
        return pd.DataFrame()

    rows = []
    for (ph, g), group in tmp.groupby(["phase", "grade"], sort=True):
        vals = group["value"].dropna()
        rows.append({
            "Phase": str(ph),
            "Grade (%)": float(g),
            "N": int(len(vals)),
            "Mean": float(vals.mean()) if len(vals) else np.nan,
            "SD": float(vals.std(ddof=1)) if len(vals) >= 2 else np.nan,
        })
    result = pd.DataFrame(rows)
    if result.empty or not duplicate_peak:
        return result

    peak = float(tmp["grade"].max())
    have_dec_peak = ((result["Phase"] == "Decreasing") & result["Grade (%)"].eq(peak)).any()
    inc_peak = result.loc[(result["Phase"] == "Increasing") & result["Grade (%)"].eq(peak)]
    if not have_dec_peak and not inc_peak.empty:
        copy = inc_peak.iloc[[0]].copy()
        copy["Phase"] = "Decreasing"
        copy["Shared peak"] = True
        result["Shared peak"] = False
        result = pd.concat([result, copy], ignore_index=True)
    elif "Shared peak" not in result.columns:
        result["Shared peak"] = False
    return result.sort_values(["Phase", "Grade (%)"]).reset_index(drop=True)


def folded_difference_table(df: pd.DataFrame, variable: str) -> pd.DataFrame:
    """Wide grade-by-grade comparison of increasing vs decreasing means."""
    summary = folded_stage_summary(df, variable, duplicate_peak=True)
    if summary.empty:
        return pd.DataFrame()
    means = summary.pivot_table(index="Grade (%)", columns="Phase", values="Mean", aggfunc="first")
    sds = summary.pivot_table(index="Grade (%)", columns="Phase", values="SD", aggfunc="first")
    out = pd.DataFrame(index=sorted(means.index))
    out.index.name = "Grade (%)"
    out["Increasing mean"] = means.get("Increasing")
    out["Decreasing mean"] = means.get("Decreasing")
    out["Increasing SD"] = sds.get("Increasing")
    out["Decreasing SD"] = sds.get("Decreasing")
    out["Difference (decreasing - increasing)"] = out["Decreasing mean"] - out["Increasing mean"]
    denom = out["Increasing mean"].abs().replace(0, np.nan)
    out["Difference (%)"] = out["Difference (decreasing - increasing)"] / denom * 100.0
    return out.reset_index()
