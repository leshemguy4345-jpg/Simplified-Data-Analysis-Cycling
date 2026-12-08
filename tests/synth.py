"""Synthetic FIT-like record generator for the 13 x 60 s, 0->6->0% protocol."""
from __future__ import annotations
import numpy as np
import pandas as pd

CHAINRINGS = [36, 52]
CASSETTE = list(range(28, 15, -1))  # 28..16, gear 1 = 28T
WHEEL_R = 0.3303


def make_ride(stage_s=60, extra_tail_s=6, seed=0, peak=6, step=1):
    rng = np.random.default_rng(seed)
    grades = list(range(0, peak + 1, step)) + list(range(peak - step, -1, -step))
    n = stage_s * len(grades) + extra_tail_s
    t = np.arange(n)
    stage_idx = np.minimum(t // stage_s, len(grades) - 1)
    grade = np.array(grades, float)[stage_idx]
    # gear ratio steps down as grade rises (cassette fixed on 36T ring)
    rear = np.clip(20 + (grade * 1.2).round().astype(int), 16, 28)
    ratio = 36 / rear
    cadence = 90 + rng.normal(0, 0.6, n)
    speed = ratio * 2 * np.pi * WHEEL_R * cadence / 60
    power = 180 + 12 * grade + rng.normal(0, 3, n)
    ts = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(t, unit="s")
    return pd.DataFrame({
        "timestamp": ts, "power": power, "cadence": cadence.round(),
        "speed": speed, "grade": grade + rng.normal(0, 0.05, n),
    })


JITTER_S = [-4, 3, 6, -2, 5, -5, 2, 4, -3, 6, -1, 3]  # hand-timed changes: early (-) / late (+)


def make_ride_human(pre_roll_s=1, jitter=JITTER_S, tail_s=5, seed=1, peak=6, step=1, lag_s=0, grade_noise=0.08):
    """Ride where each grade change happens `jitter` seconds off the nominal 60 s clock.

    Returns (df, true_stage) where true_stage is the real protocol stage (1..13) of every
    sample, or 0 before the protocol starts / after it ends.
    """
    rng = np.random.default_rng(seed)
    grades = list(range(0, peak + 1, step)) + list(range(peak - step, -1, -step))
    n_st = len(grades)
    starts = np.array([pre_roll_s] + [pre_roll_s + 60 * k + jitter[k - 1] for k in range(1, n_st)], float)
    end = pre_roll_s + 60 * n_st + jitter[-1]
    n = int(end + tail_s)
    t = np.arange(n, dtype=float)
    stage = np.searchsorted(starts, t, side="right")  # 0 before start
    stage = np.where(t >= end, 0, stage)
    grade = np.where(stage > 0, np.array([0] + grades, float)[stage], 0.0)
    shifted = np.where(np.arange(n) - lag_s >= 0, grade[np.maximum(np.arange(n) - lag_s, 0)], 0.0)
    cad = 90 + rng.normal(0, 0.6, n)
    rear = np.clip(20 + (grade * 1.2).round().astype(int), 16, 28)
    speed = (36 / rear) * 2 * np.pi * WHEEL_R * cad / 60
    df = pd.DataFrame({
        "timestamp": pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(t, unit="s"),
        "power": 180 + 12 * grade + rng.normal(0, 3, n), "cadence": cad.round(), "speed": speed,
        "grade": shifted * 0.92 + rng.normal(0, grade_noise, n),
    })
    return df, stage


def make_free_rider(preferred_cadence=90.0, band=0.07, seed=0, crank_ratio_noise=0.0, power_w=175.0):
    """Constant-power rider who shifts freely using a hidden rule: shift when cadence leaves
    +/- ``band`` around ``preferred_cadence`` (so the TRUE trigger is a relative cadence error).
    Grade follows 0->6->0% in 60 s stages. Gears: CHAINRINGS x CASSETTE ratios."""
    rng = np.random.default_rng(seed)
    grades = list(range(0, 7)) + list(range(5, -1, -1))
    n = 60 * len(grades)
    t = np.arange(n, dtype=float)
    grade = np.array(grades, float)[np.minimum(t // 60, len(grades) - 1).astype(int)]
    ratios = sorted({a / b for a in CHAINRINGS for b in CASSETTE})
    g = int(np.argmin([abs(r - 1.9) for r in ratios]))
    speed_target = 5.9 * (1 - 0.06 * grade)
    speed = pd.Series(speed_target).rolling(8, min_periods=1).mean().to_numpy() * (1 + rng.normal(0, 0.01, n))
    cad = np.zeros(n); rr = np.zeros(n); last_shift = -99.0
    for i in range(n):
        cad[i] = speed[i] / (2 * np.pi * WHEEL_R * ratios[g]) * 60
        if i - last_shift > 8:
            if cad[i] < preferred_cadence * (1 - band) and g > 0:
                g -= 1; last_shift = i
            elif cad[i] > preferred_cadence * (1 + band) and g < len(ratios) - 1:
                g += 1; last_shift = i
        rr[i] = ratios[g]
    cad = (speed / (2 * np.pi * WHEEL_R * rr) * 60) + rng.normal(0, 0.4, n)
    speed = rr * 2 * np.pi * WHEEL_R * cad / 60
    df = pd.DataFrame({
        "timestamp": pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(t, unit="s"),
        "power": power_w + rng.normal(0, 4, n), "cadence": cad.round(), "speed": speed,
        "grade": grade * 0.95 + rng.normal(0, 0.05, n),
    })
    return df
