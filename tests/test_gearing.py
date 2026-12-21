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


def test_stateful_matcher_uses_big_medium_small_medium_big_progression():
    import numpy as np
    from src.gearing import match_stateful_gears

    rings = [28, 41, 57]
    cassette = list(range(28, 15, -1))
    stage_ratios = [3.0, 2.7, 2.4, 2.1, 1.8, 1.5, 1.25, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]
    raw = pd.Series(np.repeat(stage_ratios, 10))
    phase = pd.Series(["Increasing"] * 70 + ["Decreasing"] * 60)
    grade = pd.Series(np.repeat([0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0], 10))

    out = match_stateful_gears(raw, rings, cassette, grade_phase=phase, stage_grade_percent=grade)
    by_stage = out.groupby(np.repeat(np.arange(1, 14), 10))["matched_chainring_teeth"].agg(
        lambda s: int(s.mode().iloc[0])
    )

    assert by_stage.iloc[0] == 57
    assert 41 in by_stage.iloc[3:7].tolist()
    assert by_stage.iloc[6] == 28
    assert by_stage.iloc[7] in (28, 41)
    assert by_stage.iloc[-1] == 57

    increasing = by_stage.iloc[:7].tolist()
    decreasing = by_stage.iloc[7:].tolist()
    assert all(a >= b for a, b in zip(increasing, increasing[1:]))
    assert all(a <= b for a, b in zip(decreasing, decreasing[1:]))


def test_stateful_matcher_allows_medium_small_medium_for_lower_ratio_rider():
    import numpy as np
    from src.gearing import match_stateful_gears

    rings = [28, 41, 57]
    cassette = list(range(28, 15, -1))
    stage_ratios = [1.9, 1.8, 1.7, 1.6, 1.5, 1.35, 1.15, 1.35, 1.5, 1.6, 1.7, 1.8, 1.9]
    raw = pd.Series(np.repeat(stage_ratios, 10))
    phase = pd.Series(["Increasing"] * 70 + ["Decreasing"] * 60)
    grade = pd.Series(np.repeat([0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0], 10))

    out = match_stateful_gears(raw, rings, cassette, grade_phase=phase, stage_grade_percent=grade)
    by_stage = out.groupby(np.repeat(np.arange(1, 14), 10))["matched_chainring_teeth"].agg(
        lambda s: int(s.mode().iloc[0])
    )

    assert by_stage.iloc[0] == 41
    assert by_stage.iloc[6] == 28
    assert by_stage.iloc[-1] == 41
    assert 57 not in by_stage.tolist()


def test_stateful_matcher_never_jumps_more_than_one_front_ring_position():
    import numpy as np
    from src.gearing import match_stateful_gears

    rings = [28, 41, 57]
    cassette = list(range(28, 15, -1))
    raw = pd.Series(np.linspace(3.2, 1.1, 70).tolist() + np.linspace(1.1, 3.2, 60).tolist())
    phase = pd.Series(["Increasing"] * 70 + ["Decreasing"] * 60)
    grade = pd.Series(np.repeat([0, 1, 2, 3, 4, 5, 6], 10).tolist() + np.repeat([5, 4, 3, 2, 1, 0], 10).tolist())

    out = match_stateful_gears(raw, rings, cassette, grade_phase=phase, stage_grade_percent=grade)
    positions = out["matched_chainring_position"].dropna().astype(int).to_numpy()
    assert (np.abs(np.diff(positions)) <= 1).all()
