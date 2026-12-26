"""Tests for the curve and bootstrap helpers."""

import numpy as np
import pandas as pd
import pytest

from ufc_peak_age.analysis.curves import (
    peak_from_curve,
    percentile_interval,
    resample_fighters,
)


def _toy_frame() -> pd.DataFrame:
    counts = {"a": 1, "b": 2, "c": 3, "d": 5}
    rows = [{"fighter_id": fid, "x": i} for fid, n in counts.items() for i in range(n)]
    return pd.DataFrame(rows)


def test_peak_from_curve_finds_quadratic_peak() -> None:
    ages = np.arange(20, 40.05, 0.1)
    values = -((ages - 29.3) ** 2)
    assert abs(peak_from_curve(ages, values) - 29.3) < 0.05


def test_resample_keeps_fighters_whole() -> None:
    df = _toy_frame()
    original = df.groupby("fighter_id").size()
    for seed in range(20):
        counts = resample_fighters(df, np.random.default_rng(seed)).groupby("fighter_id").size()
        draws = counts / original[counts.index]
        assert (draws == draws.round()).all()
        assert draws.sum() == len(original)


def test_percentile_interval() -> None:
    low, high = percentile_interval(np.arange(1, 101), level=0.9)
    assert low == pytest.approx(5.95)
    assert high == pytest.approx(95.05)
