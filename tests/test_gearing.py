import math

import pandas as pd

from src.gearing import STRAIGHT_BLOCK_14_26_TEETH, STRAIGHT_BLOCK_16_28_TEETH, straight_block_teeth, available_gear_combinations, match_nearest_gears


def test_available_ratios_are_front_divided_by_rear():
    table = available_gear_combinations([52, 36], [13, 19])
    assert len(table) == 4
    row = table[(table["chainring_teeth"] == 52) & (table["cassette_teeth"] == 19)].iloc[0]
    assert math.isclose(row["gear_ratio"], 52 / 19, rel_tol=1e-12)


def test_nearest_match_example_266_to_263():
    matches = match_nearest_gears(pd.Series([2.66]), [50], [19, 21])
    assert math.isclose(matches.loc[0, "matched_gear_ratio"], 50 / 19, rel_tol=1e-12)
    assert matches.loc[0, "matched_gear_label"] == "50 × 19"


def test_gear_numbering_uses_largest_rear_and_smallest_front_as_gear_1():
    table = available_gear_combinations([52, 36], [11, 13, 19])
    # Front Gear 1 is the smaller chainring.
    front = table[["chainring_position", "chainring_teeth"]].drop_duplicates().sort_values("chainring_position")
    assert front["chainring_teeth"].tolist() == [36, 52]
    # Rear Gear 1 is the largest cassette cog.
    rear = table[["cassette_position", "cassette_teeth"]].drop_duplicates().sort_values("cassette_position")
    assert rear["cassette_teeth"].tolist() == [19, 13, 11]


def test_straight_block_14_26_preset_has_13_gears_in_numbered_order():
    assert len(STRAIGHT_BLOCK_14_26_TEETH) == 13
    assert STRAIGHT_BLOCK_14_26_TEETH[0] == 26
    assert STRAIGHT_BLOCK_14_26_TEETH[-1] == 14
    assert sorted(STRAIGHT_BLOCK_14_26_TEETH) == list(range(14, 27))


def test_straight_block_16_28_preset_has_13_gears_in_numbered_order():
    assert len(STRAIGHT_BLOCK_16_28_TEETH) == 13
    assert STRAIGHT_BLOCK_16_28_TEETH[0] == 28
    assert STRAIGHT_BLOCK_16_28_TEETH[-1] == 16
    assert sorted(STRAIGHT_BLOCK_16_28_TEETH) == list(range(16, 29))


def test_editable_straight_block_builds_consecutive_range():
    block = straight_block_teeth(16, 28)
    assert block == tuple(range(28, 15, -1))
    assert len(block) == 13


def test_editable_straight_block_supports_other_ranges():
    block = straight_block_teeth(14, 26)
    assert block[0] == 26
    assert block[-1] == 14
    assert len(block) == 13
