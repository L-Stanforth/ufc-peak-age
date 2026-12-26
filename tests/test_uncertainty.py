"""Tests for the likelihood-based uncertainty of the age curves."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from test_models import PERF_PEAK, WIN_PEAK, _simulate

from ufc_peak_age.analysis.models import fit_performance_model, fit_win_model
from ufc_peak_age.analysis.uncertainty import (
    draw_curves,
    peak_ages,
    plausible_sigmas,
    prime_end_ages,
    sigma_scores,
)

AGES = np.round(np.arange(21.0, 40.01, 0.1), 1)
MODELS = [("win", fit_win_model), ("perf", fit_performance_model)]


@pytest.mark.parametrize(("kind", "fit_fn"), MODELS)
def test_likelihood_and_cv_both_find_the_true_sigma(kind: str, fit_fn: Callable) -> None:
    # The simulation has ability SD 1 (and noise SD 1 for strikes), and none of the cuts or
    # matchmaking that split the two methods.
    df = _simulate(kind, seed=0, n_fighters=1000)
    scores = sigma_scores(df, grid=[0.5, 0.7, 1.0, 1.4, 2.0], fit_fn=fit_fn)
    assert plausible_sigmas(scores) == (1.0,)


def test_plausible_sigmas_spans_both_picks_in_either_order() -> None:
    scores = pd.DataFrame({"sigma": [0.5, 1.0, 1.5, 2.0], "mean_score": [0.9, 0.8, 0.7, 0.8]})
    scores["log_marginal_likelihood"] = [1.0, 0.0, -1.0, -2.0]
    assert plausible_sigmas(scores) == (0.5, 1.0, 1.5)
    scores["log_marginal_likelihood"] = [-2.0, -1.0, 0.0, 1.0]
    assert plausible_sigmas(scores) == (1.5, 2.0)


def _peak_interval(n_fighters: int, seed: int) -> tuple[float, float]:
    df = _simulate("win", seed=seed, n_fighters=n_fighters)
    low, high = np.percentile(
        peak_ages(draw_curves(df, AGES, sigmas=(1.0,), n_draws=1000), AGES), [2.5, 97.5]
    )
    return low, high


def test_interval_holds_the_true_peak_and_narrows_with_more_data() -> None:
    # A 95% interval should miss now and then, so check many datasets, not one.
    # Over seeds 0-59 it held the peak 59 times in 60 at this size (checked 26/12/2026).
    large = [_peak_interval(1000, seed) for seed in range(20)]
    assert sum(low <= WIN_PEAK <= high for low, high in large) >= 17
    small = [_peak_interval(300, seed) for seed in range(5)]
    assert np.median([hi - lo for lo, hi in small]) > np.median([hi - lo for lo, hi in large])


def test_strike_model_interval_holds_the_true_peak() -> None:
    held = 0
    for seed in range(20):
        df = _simulate("perf", seed=seed, n_fighters=300)
        curves = draw_curves(df, AGES, (1.0,), fit_performance_model, n_draws=1000)
        low, high = np.percentile(peak_ages(curves, AGES), [2.5, 97.5])
        held += low <= PERF_PEAK <= high
    assert held >= 17


def test_curves_are_relative_to_age_30_and_pool_every_sigma() -> None:
    df = _simulate("win", seed=2, n_fighters=150)
    curves = draw_curves(df, np.array([25.0, 30.0]), sigmas=(0.7, 1.4), n_draws=50)
    assert curves.shape == (100, 2)
    np.testing.assert_allclose(curves[:, 1], 0, atol=1e-9)


def test_prime_ends_at_the_last_age_near_the_maximum() -> None:
    ages = np.array([25.0, 26.0, 27.0, 28.0])
    curves = np.array([[0.0, 0.5, 0.45, 0.1], [0.5, 0.3, 0.2, 0.41]])
    np.testing.assert_array_equal(peak_ages(curves, ages), [26.0, 25.0])
    np.testing.assert_array_equal(prime_end_ages(curves, ages), [27.0, 28.0])
