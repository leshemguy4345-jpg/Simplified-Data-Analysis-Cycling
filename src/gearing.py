from __future__ import annotations

import numpy as np
import pandas as pd


# 13-speed straight-block preset requested for rapid setup.
# Gear numbering follows the lab convention used in this app:
# rear Gear 1 = largest cassette sprocket; front Gear 1 = smallest chainring.
STRAIGHT_BLOCK_14_26_TEETH = tuple(range(26, 13, -1))
STRAIGHT_BLOCK_16_28_TEETH = tuple(range(28, 15, -1))


def straight_block_teeth(smallest_teeth: int, largest_teeth: int) -> tuple[int, ...]:
    """Build a consecutive straight-block cassette in Gear-1-to-highest-gear order."""
    smallest = int(smallest_teeth)
    largest = int(largest_teeth)
    if smallest < 8 or largest > 60:
        raise ValueError("Cassette tooth counts should be between 8 and 60.")
    if largest < smallest:
        raise ValueError("Largest cog must have at least as many teeth as the smallest cog.")
    return tuple(range(largest, smallest - 1, -1))


def normalize_teeth(values, name: str) -> list[int]:
    """Validate and normalize a list of drivetrain tooth counts."""
    if values is None:
        raise ValueError(f"{name} are required.")

    normalized: list[int] = []
    for value in values:
        if value is None or pd.isna(value):
            raise ValueError(f"Enter the number of teeth for every {name.lower()} position.")
        try:
            teeth = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"All {name.lower()} tooth counts must be whole numbers.") from exc
        if teeth <= 0:
            raise ValueError(f"All {name.lower()} tooth counts must be greater than zero.")
        normalized.append(teeth)

    if not normalized:
        raise ValueError(f"At least one {name.lower()} tooth count is required.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"Duplicate {name.lower()} tooth counts were entered. Each position should have its actual tooth count.")
    return normalized


def available_gear_combinations(chainring_teeth, cassette_teeth) -> pd.DataFrame:
    """Return every physically available front/rear gear combination.

    Position numbering follows the app's cycling convention regardless of the
    order in which tooth counts were entered:
      * chainring Gear 1 = smallest chainring
      * cassette Gear 1 = largest sprocket
    """
    chainrings = sorted(normalize_teeth(chainring_teeth, "Chainring"))
    cassette = sorted(normalize_teeth(cassette_teeth, "Cassette"), reverse=True)

    rows = []
    for front_position, front_teeth in enumerate(chainrings, start=1):
        for cassette_position, rear_teeth in enumerate(cassette, start=1):
            rows.append(
                {
                    "chainring_position": front_position,
                    "chainring_teeth": front_teeth,
                    "cassette_position": cassette_position,
                    "cassette_teeth": rear_teeth,
                    "gear_ratio": front_teeth / rear_teeth,
                    "gear_label": f"{front_teeth} × {rear_teeth}",
                }
            )

    return pd.DataFrame(rows)



def _empty_match_result(index) -> pd.DataFrame:
    """Create the standard gear-matching result frame."""
    result = pd.DataFrame(index=index)
    result["matched_gear_ratio"] = np.nan
    result["matched_chainring_position"] = pd.Series(pd.NA, index=index, dtype="Int64")
    result["matched_chainring_teeth"] = pd.Series(pd.NA, index=index, dtype="Int64")
    result["matched_cassette_position"] = pd.Series(pd.NA, index=index, dtype="Int64")
    result["matched_cassette_teeth"] = pd.Series(pd.NA, index=index, dtype="Int64")
    result["matched_gear_label"] = pd.Series(pd.NA, index=index, dtype="string")
    result["gear_ratio_match_error"] = np.nan
    result["gear_ratio_match_error_percent"] = np.nan
    return result


def _write_match(result: pd.DataFrame, idx, raw_ratio: float, match: pd.Series) -> None:
    matched_ratio = float(match["gear_ratio"])
    error = float(raw_ratio - matched_ratio)
    result.at[idx, "matched_gear_ratio"] = matched_ratio
    result.at[idx, "matched_chainring_position"] = int(match["chainring_position"])
    result.at[idx, "matched_chainring_teeth"] = int(match["chainring_teeth"])
    result.at[idx, "matched_cassette_position"] = int(match["cassette_position"])
    result.at[idx, "matched_cassette_teeth"] = int(match["cassette_teeth"])
    result.at[idx, "matched_gear_label"] = str(match["gear_label"])
    result.at[idx, "gear_ratio_match_error"] = error
    result.at[idx, "gear_ratio_match_error_percent"] = 100.0 * error / matched_ratio


def match_stateful_gears(
    raw_ratios: pd.Series,
    chainring_teeth,
    cassette_teeth,
    grade_phase: pd.Series | None = None,
    stage_grade_percent: pd.Series | None = None,
    front_shift_penalty: float = 0.02,
    chainline_penalty: float = 0.0025,
    grade_ring_penalty: float = 0.0015,
) -> pd.DataFrame:
    """Match ratios to a physically plausible front/rear gear sequence.

    Unlike :func:`match_nearest_gears`, this matcher does not choose every sample
    independently.  It infers a *chainring path* across the trial, then chooses
    the closest cassette sprocket within that ring at each sample.

    The path is constrained to the laboratory protocol:
      * increasing grade: front ring may stay the same or move one ring smaller
      * decreasing grade: front ring may stay the same or move one ring larger

    A weak chainline preference favors middle cassette sprockets and a weak
    grade-based prior favors larger rings at low grade and smaller rings near
    the peak.  Both are deliberately weaker than actual ratio error, so a rider
    whose measured ratio clearly indicates a medium-ring start is not forced
    onto the largest ring.

    This is an inference from speed/cadence and entered drivetrain geometry.
    FIT files do not directly report the front chainring, so near-equivalent
    combinations remain intrinsically ambiguous.
    """
    combos = available_gear_combinations(chainring_teeth, cassette_teeth)
    result = _empty_match_result(raw_ratios.index)
    if raw_ratios.empty or combos.empty:
        return result

    raw = pd.to_numeric(raw_ratios, errors="coerce").astype(float)
    valid = raw.notna() & np.isfinite(raw) & raw.gt(0)
    if not valid.any():
        return result

    chainrings = sorted(combos["chainring_teeth"].unique().tolist())
    ring_positions = list(range(1, len(chainrings) + 1))  # 1=smallest, N=largest
    n_rings = len(ring_positions)
    cassette_count = int(combos["cassette_position"].max())
    cassette_center = (cassette_count + 1.0) / 2.0
    cassette_half_span = max(1.0, (cassette_count - 1.0) / 2.0)

    phase = (
        grade_phase.reindex(raw.index).astype("string")
        if grade_phase is not None
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )
    grade = (
        pd.to_numeric(stage_grade_percent.reindex(raw.index), errors="coerce")
        if stage_grade_percent is not None
        else pd.Series(np.nan, index=raw.index, dtype=float)
    )
    finite_grade = grade[np.isfinite(grade)]
    peak_grade = float(finite_grade.max()) if len(finite_grade) else np.nan

    # Use a short median only to choose the front-ring path.  The final cassette
    # match and reported error still use the unsmoothed calculated ratio.
    path_ratio = raw.where(valid).rolling(window=5, center=True, min_periods=1).median()

    # Precompute the best rear sprocket and emission cost for every ring/sample.
    best_combo: dict[tuple[object, int], pd.Series] = {}
    emission = np.full((len(raw), n_rings), np.inf, dtype=float)
    raw_index = list(raw.index)
    for t, idx in enumerate(raw_index):
        r = float(path_ratio.at[idx]) if pd.notna(path_ratio.at[idx]) else np.nan
        if not np.isfinite(r) or r <= 0:
            continue
        g = float(grade.at[idx]) if pd.notna(grade.at[idx]) else np.nan
        for j, ring_pos in enumerate(ring_positions):
            ring_combos = combos[combos["chainring_position"].eq(ring_pos)]
            ratios = ring_combos["gear_ratio"].to_numpy(dtype=float)
            # Log-ratio error treats the same percentage mismatch similarly at
            # low and high gears.
            k = int(np.argmin(np.abs(np.log(r / ratios))))
            match = ring_combos.iloc[k]
            best_combo[(idx, ring_pos)] = match
            ratio_cost = abs(float(np.log(r / float(match["gear_ratio"]))))
            rear_pos = float(match["cassette_position"])
            chainline = ((rear_pos - cassette_center) / cassette_half_span) ** 2
            cost = ratio_cost + float(chainline_penalty) * chainline
            if np.isfinite(g) and np.isfinite(peak_grade) and peak_grade > 0 and n_rings > 1:
                # Preferred front position moves smoothly from largest at 0%
                # to smallest at the peak, but this is only a weak prior.
                preferred = n_rings - (n_rings - 1) * min(max(g / peak_grade, 0.0), 1.0)
                cost += float(grade_ring_penalty) * (ring_pos - preferred) ** 2
            emission[t, j] = cost

    # Dynamic programming over contiguous valid stretches.  Front-ring changes
    # are monotonic within each protocol half and may move only one ring at a time.
    selected_ring = pd.Series(pd.NA, index=raw.index, dtype="Int64")
    valid_positions = np.flatnonzero(valid.to_numpy())
    segments: list[tuple[int, int]] = []
    if len(valid_positions):
        seg_start = int(valid_positions[0])
        prev = seg_start
        for pos in valid_positions[1:]:
            pos = int(pos)
            if pos != prev + 1:
                segments.append((seg_start, prev))
                seg_start = pos
            prev = pos
        segments.append((seg_start, prev))

    for start, end in segments:
        length = end - start + 1
        dp = np.full((length, n_rings), np.inf, dtype=float)
        back = np.full((length, n_rings), -1, dtype=int)
        # Mild start preference for the largest ring only when the measured
        # ratio fit is otherwise comparable.  A clear medium/small-ring fit wins.
        for j, ring_pos in enumerate(ring_positions):
            start_bias = 0.0015 * (n_rings - ring_pos)
            dp[0, j] = emission[start, j] + start_bias

        for local_t in range(1, length):
            t = start + local_t
            idx = raw_index[t]
            ph = str(phase.at[idx]) if pd.notna(phase.at[idx]) else ""
            for j, curr_pos in enumerate(ring_positions):
                if not np.isfinite(emission[t, j]):
                    continue
                best_cost = np.inf
                best_prev = -1
                for k, prev_pos in enumerate(ring_positions):
                    if not np.isfinite(dp[local_t - 1, k]):
                        continue
                    delta = curr_pos - prev_pos
                    if abs(delta) > 1:
                        continue
                    if ph == "Increasing" and delta > 0:
                        continue  # no small -> large front-ring reversal uphill
                    if ph == "Decreasing" and delta < 0:
                        continue  # no large -> small front-ring reversal downhill
                    transition = 0.0 if delta == 0 else float(front_shift_penalty)
                    candidate = dp[local_t - 1, k] + transition + emission[t, j]
                    if candidate < best_cost:
                        best_cost = candidate
                        best_prev = k
                dp[local_t, j] = best_cost
                back[local_t, j] = best_prev

        j = int(np.argmin(dp[-1]))
        for local_t in range(length - 1, -1, -1):
            t = start + local_t
            selected_ring.iat[t] = ring_positions[j]
            if local_t > 0:
                prev_j = int(back[local_t, j])
                if prev_j < 0:
                    prev_j = j
                j = prev_j

    # Final rear-cog choice uses the original, unsmoothed ratio within the
    # inferred front ring so reported errors remain transparent.
    for idx in raw.index[valid]:
        ring_pos = selected_ring.at[idx]
        if pd.isna(ring_pos):
            continue
        ring_combos = combos[combos["chainring_position"].eq(int(ring_pos))]
        rr = float(raw.at[idx])
        ratios = ring_combos["gear_ratio"].to_numpy(dtype=float)
        k = int(np.argmin(np.abs(np.log(rr / ratios))))
        match = ring_combos.iloc[k]
        _write_match(result, idx, rr, match)

    result["gear_match_method"] = pd.Series("stateful phase-aware", index=result.index, dtype="string")
    result.loc[~valid, "gear_match_method"] = pd.NA
    return result

def match_nearest_gears(raw_ratios: pd.Series, chainring_teeth, cassette_teeth) -> pd.DataFrame:
    """Snap each calculated ratio to the nearest ratio available on the entered bike.

    The matching criterion is absolute difference in gear ratio. Samples with a
    missing, non-finite, or non-positive calculated ratio remain unassigned.
    """
    combos = available_gear_combinations(chainring_teeth, cassette_teeth)
    available = combos["gear_ratio"].to_numpy(dtype=float)

    raw = pd.to_numeric(raw_ratios, errors="coerce").to_numpy(dtype=float)
    result = _empty_match_result(raw_ratios.index)

    valid_positions = np.flatnonzero(np.isfinite(raw) & (raw > 0))
    for pos in valid_positions:
        nearest_idx = int(np.argmin(np.abs(available - raw[pos])))
        match = combos.iloc[nearest_idx]
        idx = raw_ratios.index[pos]
        _write_match(result, idx, float(raw[pos]), match)

    return result
