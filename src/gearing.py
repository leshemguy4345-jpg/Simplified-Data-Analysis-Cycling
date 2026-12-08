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


def match_nearest_gears(raw_ratios: pd.Series, chainring_teeth, cassette_teeth) -> pd.DataFrame:
    """Snap each calculated ratio to the nearest ratio available on the entered bike.

    The matching criterion is absolute difference in gear ratio. Samples with a
    missing, non-finite, or non-positive calculated ratio remain unassigned.
    """
    combos = available_gear_combinations(chainring_teeth, cassette_teeth)
    available = combos["gear_ratio"].to_numpy(dtype=float)

    raw = pd.to_numeric(raw_ratios, errors="coerce").to_numpy(dtype=float)
    result = pd.DataFrame(index=raw_ratios.index)
    result["matched_gear_ratio"] = np.nan
    result["matched_chainring_position"] = pd.Series(pd.NA, index=raw_ratios.index, dtype="Int64")
    result["matched_chainring_teeth"] = pd.Series(pd.NA, index=raw_ratios.index, dtype="Int64")
    result["matched_cassette_position"] = pd.Series(pd.NA, index=raw_ratios.index, dtype="Int64")
    result["matched_cassette_teeth"] = pd.Series(pd.NA, index=raw_ratios.index, dtype="Int64")
    result["matched_gear_label"] = pd.Series(pd.NA, index=raw_ratios.index, dtype="string")
    result["gear_ratio_match_error"] = np.nan
    result["gear_ratio_match_error_percent"] = np.nan

    valid_positions = np.flatnonzero(np.isfinite(raw) & (raw > 0))
    for pos in valid_positions:
        nearest_idx = int(np.argmin(np.abs(available - raw[pos])))
        match = combos.iloc[nearest_idx]
        idx = raw_ratios.index[pos]
        matched_ratio = float(match["gear_ratio"])
        error = float(raw[pos] - matched_ratio)

        result.at[idx, "matched_gear_ratio"] = matched_ratio
        result.at[idx, "matched_chainring_position"] = int(match["chainring_position"])
        result.at[idx, "matched_chainring_teeth"] = int(match["chainring_teeth"])
        result.at[idx, "matched_cassette_position"] = int(match["cassette_position"])
        result.at[idx, "matched_cassette_teeth"] = int(match["cassette_teeth"])
        result.at[idx, "matched_gear_label"] = str(match["gear_label"])
        result.at[idx, "gear_ratio_match_error"] = error
        result.at[idx, "gear_ratio_match_error_percent"] = 100.0 * error / matched_ratio

    return result
