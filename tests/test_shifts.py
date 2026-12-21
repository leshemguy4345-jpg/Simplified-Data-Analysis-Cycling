import math

import pandas as pd

from src.shifts import add_gear_shift_columns, detect_stable_gear_states, gear_shift_events


def test_requires_persistent_gear_change_and_backdates_to_onset():
    df = pd.DataFrame(
        {
            "elapsed_time_s": [0, 1, 2, 3, 4, 5, 6],
            "cadence": [80, 81, 82, 83, 84, 85, 86],
            "matched_gear_label": ["50 x 19"] * 3 + ["50 x 17"] * 4,
            "matched_gear_ratio": [50 / 19] * 3 + [50 / 17] * 4,
        }
    )
    out = add_gear_shift_columns(df)
    assert out["gear_shift"].sum() == 1
    assert bool(out.loc[3, "gear_shift"])
    assert out.loc[3, "gear_from"] == "50 x 19"
    assert out.loc[3, "gear_to"] == "50 x 17"
    assert math.isclose(out.loc[3, "cadence_before_shift_rpm"], 82.0)
    assert math.isclose(out.loc[3, "shift_time_s"], 3.0)


def test_suppresses_one_sample_bounce():
    df = pd.DataFrame(
        {
            "elapsed_time_s": list(range(8)),
            "cadence": [85] * 8,
            "matched_gear_label": ["50 x 19"] * 3 + ["50 x 17"] + ["50 x 19"] * 4,
            "matched_gear_ratio": [50 / 19] * 3 + [50 / 17] + [50 / 19] * 4,
        }
    )
    out = add_gear_shift_columns(df)
    assert out["gear_shift"].sum() == 0
    assert bool(out.loc[3, "gear_state_transient_suppressed"])


def test_near_equivalent_ratios_do_not_create_shift():
    df = pd.DataFrame(
        {
            "elapsed_time_s": list(range(8)),
            "cadence": [90] * 8,
            "matched_gear_label": ["45 x 16"] * 4 + ["57 x 20"] * 4,
            "matched_gear_ratio": [45 / 16] * 4 + [57 / 20] * 4,
        }
    )
    out = add_gear_shift_columns(df)
    assert out["gear_shift"].sum() == 0
    assert out["gear_state_cluster"].nunique(dropna=True) == 1


def test_real_adjacent_ratio_step_is_detected():
    df = pd.DataFrame(
        {
            "elapsed_time_s": list(range(10)),
            "cadence": [90] * 10,
            "matched_gear_label": ["50 x 20"] * 5 + ["50 x 19"] * 5,
            "matched_gear_ratio": [2.5] * 5 + [50 / 19] * 5,
        }
    )
    out = add_gear_shift_columns(df)
    assert out["gear_shift"].sum() == 1
    event = gear_shift_events(out).iloc[0]
    assert event["gear_shift_direction"] == "Harder"
    assert math.isclose(event["shift_time_s"], 5.0)


def test_does_not_claim_shift_across_missing_gap():
    df = pd.DataFrame(
        {
            "elapsed_time_s": [0, 1, 2, 3, 4, 5, 6],
            "cadence": [80, 81, 82, 0, 84, 85, 86],
            "matched_gear_label": ["50 x 19", "50 x 19", "50 x 19", pd.NA, "50 x 17", "50 x 17", "50 x 17"],
            "matched_gear_ratio": [50 / 19, 50 / 19, 50 / 19, float("nan"), 50 / 17, 50 / 17, 50 / 17],
        }
    )
    out = add_gear_shift_columns(df)
    assert out["gear_shift"].sum() == 0


def test_pre_shift_mechanical_metrics_are_previous_sample_values():
    df = pd.DataFrame(
        {
            "elapsed_time_s": list(range(7)),
            "cadence": [80, 82, 84, 86, 88, 90, 92],
            "crank_torque_Nm": [20, 22, 24, 26, 28, 30, 32],
            "effective_tangential_force_N": [120, 130, 140, 150, 160, 170, 180],
            "torque_impulse_Nm_s": [15, 16.1, 17.1, 18, 19, 20, 21],
            "matched_gear_label": ["50 x 19"] * 3 + ["50 x 17"] * 4,
            "matched_gear_ratio": [50 / 19] * 3 + [50 / 17] * 4,
        }
    )
    out = add_gear_shift_columns(df)
    assert math.isclose(out.loc[3, "cadence_before_shift_rpm"], 84.0)
    assert math.isclose(out.loc[3, "crank_torque_before_shift_Nm"], 24.0)
    assert math.isclose(out.loc[3, "tangential_force_before_shift_N"], 140.0)
    assert math.isclose(out.loc[3, "torque_impulse_before_shift_Nm_s"], 17.1)


def test_pre_shift_summary_uses_shift_event_values_and_sample_sd():
    from src.shifts import pre_shift_metric_summary

    events = pd.DataFrame(
        {
            "cadence_before_shift_rpm": [80.0, 90.0, 100.0],
            "crank_torque_before_shift_Nm": [20.0, 25.0, 30.0],
            "tangential_force_before_shift_N": [100.0, 120.0, 140.0],
            "torque_impulse_before_shift_Nm_s": [15.0, 16.0, 17.0],
        }
    )
    summary = pre_shift_metric_summary(events).set_index("metric")
    assert math.isclose(summary.loc["Cadence", "mean"], 90.0)
    assert math.isclose(summary.loc["Cadence", "sd"], 10.0)
    assert math.isclose(summary.loc["Crank torque", "mean"], 25.0)
    assert math.isclose(summary.loc["Tangential force", "mean"], 120.0)
    assert math.isclose(summary.loc["Torque impulse / revolution", "mean"], 16.0)


def test_stable_labels_stay_local_when_near_equivalent_ratio_cluster_reappears():
    """A cluster used on another front ring must not relabel a later local state."""
    df = pd.DataFrame(
        {
            "elapsed_time_s": list(range(16)),
            "cadence": [85] * 16,
            # 28x18 and 41x26 are within the 1.5% equivalence tolerance, but
            # they occur in separate parts of the ride.  The later shift should
            # remain a medium-ring rear-cog shift, not look like 28 -> 41.
            "matched_gear_label": (
                ["28 × 18"] * 4
                + ["41 × 28"] * 4
                + ["41 × 26"] * 4
                + ["41 × 27"] * 4
            ),
            "matched_gear_ratio": (
                [28 / 18] * 4
                + [41 / 28] * 4
                + [41 / 26] * 4
                + [41 / 27] * 4
            ),
        }
    )
    out = add_gear_shift_columns(df)
    assert bool(out.loc[12, "gear_shift"])
    assert out.loc[12, "gear_from"] == "41 × 26"
    assert out.loc[12, "gear_to"] == "41 × 27"
