import math

WHEEL_MM_FOR_0_3303_RADIUS = 2 * math.pi * 330.3  # circumference whose radius is exactly 0.3303 m

import numpy as np
import pandas as pd

from src.calculations import add_derived_variables


def test_known_90_rpm_example():
    df = pd.DataFrame(
        {
            "cadence": [90.0],
            "power": [250.0],
            "speed": [10.0],
        }
    )

    out = add_derived_variables(df, crank_length_mm=172.5, wheel_circumference_mm=WHEEL_MM_FOR_0_3303_RADIUS)
    row = out.iloc[0]

    f = 1.5
    omega = 2 * math.pi * f
    torque = 250 / omega
    pedal_v = omega * 0.1725
    cyclic_v = pedal_v * f
    force = torque / 0.1725
    gear_ratio = (60 * 10) / (2 * math.pi * 0.3303 * 90)

    assert math.isclose(row["speed_kmh"], 36.0, rel_tol=1e-9)
    assert math.isclose(row["pedaling_frequency_hz"], f, rel_tol=1e-9)
    assert math.isclose(row["crank_angular_velocity_rad_s"], omega, rel_tol=1e-9)
    assert math.isclose(row["crank_torque_Nm"], torque, rel_tol=1e-9)
    assert math.isclose(row["effective_tangential_force_N"], force, rel_tol=1e-9)
    assert math.isclose(row["pedal_path_velocity_m_s"], pedal_v, rel_tol=1e-9)
    assert math.isclose(row["cyclic_velocity_m_s2"], cyclic_v, rel_tol=1e-9)
    assert math.isclose(row["estimated_gear_ratio"], gear_ratio, rel_tol=1e-9)


def test_zero_cadence_avoids_infinity():
    df = pd.DataFrame({"cadence": [0], "power": [0], "speed": [8.0]})
    out = add_derived_variables(df, 172.5, 2105)

    assert np.isnan(out.loc[0, "crank_torque_Nm"])
    assert np.isnan(out.loc[0, "effective_tangential_force_N"])
    assert np.isnan(out.loc[0, "estimated_gear_ratio"])
    assert out.loc[0, "pedal_path_velocity_m_s"] == 0
    assert out.loc[0, "cyclic_velocity_m_s2"] == 0


def test_enhanced_speed_is_preferred():
    df = pd.DataFrame(
        {
            "cadence": [60],
            "power": [100],
            "speed": [5.0],
            "enhanced_speed": [6.0],
        }
    )
    out = add_derived_variables(df, 170, 2100)
    assert out.loc[0, "speed_m_s"] == 6.0
    assert out.loc[0, "speed_kmh"] == 21.6


def test_calculated_ratio_is_snapped_to_nearest_available_gear():
    # Construct speed so the raw speed/cadence ratio is exactly 2.66.
    cadence_rpm = 90.0
    wheel_radius_m = 0.3303
    raw_ratio = 2.66
    speed_m_s = raw_ratio * 2 * math.pi * wheel_radius_m * (cadence_rpm / 60.0)
    df = pd.DataFrame({"cadence": [cadence_rpm], "power": [250.0], "speed": [speed_m_s]})

    out = add_derived_variables(
        df,
        crank_length_mm=172.5,
        wheel_circumference_mm=WHEEL_MM_FOR_0_3303_RADIUS,
        chainring_teeth=[50],
        cassette_teeth=[19, 21],
    )

    assert math.isclose(out.loc[0, "calculated_gear_ratio"], 2.66, rel_tol=1e-9)
    assert math.isclose(out.loc[0, "matched_gear_ratio"], 50 / 19, rel_tol=1e-9)
    assert math.isclose(out.loc[0, "estimated_gear_ratio"], 50 / 19, rel_tol=1e-9)
    assert out.loc[0, "matched_chainring_teeth"] == 50
    assert out.loc[0, "matched_cassette_teeth"] == 19
    assert out.loc[0, "matched_gear_label"] == "50 × 19"


def test_matching_chooses_closest_ratio_across_multiple_chainrings():
    cadence_rpm = 60.0
    wheel_radius_m = 0.3303
    raw_ratio = 3.22
    speed_m_s = raw_ratio * 2 * math.pi * wheel_radius_m * (cadence_rpm / 60.0)
    df = pd.DataFrame({"cadence": [cadence_rpm], "power": [200.0], "speed": [speed_m_s]})

    out = add_derived_variables(
        df,
        crank_length_mm=170.0,
        wheel_circumference_mm=2100,
        chainring_teeth=[52, 36],
        cassette_teeth=[11, 16, 28],
    )

    # 52/16 = 3.25 is closer to 3.22 than any other entered combination.
    assert math.isclose(out.loc[0, "matched_gear_ratio"], 3.25, rel_tol=1e-9)
    assert out.loc[0, "matched_chainring_teeth"] == 52
    assert out.loc[0, "matched_cassette_teeth"] == 16


def test_zero_cadence_does_not_assign_a_matched_gear():
    df = pd.DataFrame({"cadence": [0.0], "power": [0.0], "speed": [10.0]})
    out = add_derived_variables(
        df,
        172.5,
        2105,
        chainring_teeth=[50, 34],
        cassette_teeth=[11, 15, 19, 28],
    )
    assert np.isnan(out.loc[0, "calculated_gear_ratio"])
    assert np.isnan(out.loc[0, "matched_gear_ratio"])
    assert pd.isna(out.loc[0, "matched_gear_label"])


def test_gear_ratio_wheel_radius_is_derived_from_entered_circumference():
    speed_m_s = 10.0
    cadence_rpm = 90.0
    df = pd.DataFrame({"cadence": [cadence_rpm], "power": [250.0], "speed": [speed_m_s]})

    for circumference_mm in (2075.0, 2105.0, 2200.0):
        radius = circumference_mm / 1000.0 / (2.0 * math.pi)
        expected = (60.0 * speed_m_s) / (2.0 * math.pi * radius * cadence_rpm)
        out = add_derived_variables(df, 172.5, circumference_mm)
        assert math.isclose(out.loc[0, "calculated_gear_ratio"], expected, rel_tol=1e-12)
        assert math.isclose(out.loc[0, "gear_ratio_wheel_radius_m"], radius, rel_tol=1e-12)


def test_lab_wheel_2075mm_matches_the_previous_fixed_radius_within_rounding():
    # The old fixed 0.3303 m radius corresponds to a 2075.3 mm circumference, so results for the
    # lab wheel (2075 mm) are essentially unchanged by deriving the radius from the field.
    df = pd.DataFrame({"cadence": [90.0], "power": [250.0], "speed": [10.0]})
    new = add_derived_variables(df, 172.5, 2075.0).loc[0, "calculated_gear_ratio"]
    old = (60.0 * 10.0) / (2.0 * math.pi * 0.3303 * 90.0)
    assert abs(new / old - 1.0) < 2e-4


def test_explicit_wheel_radius_override_still_works():
    df = pd.DataFrame({"cadence": [90.0], "power": [250.0], "speed": [10.0]})
    out = add_derived_variables(df, 172.5, 2105.0, gear_ratio_wheel_radius_m=0.3303)
    expected = (60.0 * 10.0) / (2.0 * math.pi * 0.3303 * 90.0)
    assert math.isclose(out.loc[0, "calculated_gear_ratio"], expected, rel_tol=1e-12)


def test_torque_impulse_is_torque_divided_by_pedaling_frequency():
    df = pd.DataFrame({"cadence": [90.0], "power": [250.0], "speed": [10.0]})
    out = add_derived_variables(df, 172.5, 2105)
    expected_torque = 250.0 / (2.0 * math.pi * 1.5)
    expected_impulse = expected_torque / 1.5
    assert math.isclose(out.loc[0, "torque_impulse_Nm_s"], expected_impulse, rel_tol=1e-12)


def test_zero_cadence_torque_impulse_is_nan():
    df = pd.DataFrame({"cadence": [0.0], "power": [0.0], "speed": [0.0]})
    out = add_derived_variables(df, 172.5, 2105)
    assert np.isnan(out.loc[0, "torque_impulse_Nm_s"])
