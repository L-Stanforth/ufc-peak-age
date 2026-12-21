"""Tests for the curve and bootstrap helpers."""

import numpy as np
import pandas as pd
import pytest

from ufc_peak_age.analysis.curves import (
    bootstrap_by_fighter,
    peak_from_curve,
    percentile_interval,
)


def _toy_frame() -> pd.DataFrame:
    counts = {"a": 1, "b": 2, "c": 3, "d": 5}
    rows = [{"fighter_id": fid, "x": i} for fid, n in counts.items() for i in range(n)]
    return pd.DataFrame(rows)


def test_peak_from_curve_finds_quadratic_peak() -> None:
    ages = np.arange(20, 40.05, 0.1)
    values = -((ages - 29.3) ** 2)
    assert abs(peak_from_curve(ages, values) - 29.3) < 0.05


def test_bootstrap_keeps_fighters_whole() -> None:
    df = _toy_frame()
    original = df.groupby("fighter_id").size()
    seen: list[pd.Series] = []

    def fit_peak(sample: pd.DataFrame) -> float:
        seen.append(sample.groupby("fighter_id").size())
        return 0.0

    bootstrap_by_fighter(df, fit_peak, n_boot=20, seed=1)
    assert len(seen) == 20
    for counts in seen:
        for fid, n in counts.items():
            assert n % original[fid] == 0


def test_bootstrap_is_reproducible() -> None:
    df = _toy_frame()

    def fit_peak(sample: pd.DataFrame) -> float:
        return float(sample["x"].mean())

    first = bootstrap_by_fighter(df, fit_peak, n_boot=30, seed=7)
    second = bootstrap_by_fighter(df, fit_peak, n_boot=30, seed=7)
    np.testing.assert_array_equal(first, second)


def test_percentile_interval() -> None:
    low, high = percentile_interval(np.arange(1, 101), level=0.9)
    assert low == pytest.approx(5.95)
    assert high == pytest.approx(95.05)
