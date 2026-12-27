"""Tests for the likelihood-based uncertainty of the age curves."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from test_models import PERF_PEAK, WIN_PEAK, _simulate

from ufc_peak_age.analysis.curves import percentile_interval
from ufc_peak_age.analysis.models import _design, fit_performance_model, fit_win_model
from ufc_peak_age.analysis.uncertainty import (
    draw_curves,
    laplace_fit,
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
    # matchmaking that split the two methods. Steps of about sqrt(2), so a penalty that counts
    # fights twice lands on 0.7, not 1.
    df = _simulate(kind, seed=0, n_fighters=1000)
    scores = sigma_scores(df, grid=[0.5, 0.7, 1.0, 1.4, 2.0], fit_fn=fit_fn)
    assert plausible_sigmas(scores) == (1.0,)


def test_plausible_sigmas_spans_both_picks_in_either_order() -> None:
    scores = pd.DataFrame({"sigma": [0.5, 1.0, 1.5, 2.0], "mean_score": [0.9, 0.8, 0.7, 0.8]})
    scores["log_marginal_likelihood"] = [1.0, 0.0, -1.0, -2.0]
    assert plausible_sigmas(scores) == (0.5, 1.0, 1.5)
    scores["log_marginal_likelihood"] = [-2.0, -1.0, 0.0, 1.0]
    assert plausible_sigmas(scores) == (1.5, 2.0)


def _peak_interval(
    n_fighters: int, seed: int, kind: str = "win", fit_fn: Callable = fit_win_model
) -> tuple[float, float]:
    df = _simulate(kind, seed=seed, n_fighters=n_fighters)
    return percentile_interval(peak_ages(draw_curves(df, AGES, (1.0,), fit_fn, 1000), AGES))


def test_interval_holds_the_true_peak_and_narrows_with_more_data() -> None:
    # A 95% interval should miss now and then, so check many datasets, not one.
    # Over seeds 0-59 it held the peak 56 times in 60 at this size (checked 27/12/2026).
    large = [_peak_interval(1000, seed) for seed in range(20)]
    assert sum(low <= WIN_PEAK <= high for low, high in large) >= 17
    small = [_peak_interval(300, seed) for seed in range(5)]
    assert np.median([hi - lo for lo, hi in small]) > np.median([hi - lo for lo, hi in large])


def test_strike_model_interval_holds_the_true_peak() -> None:
    intervals = [_peak_interval(300, seed, "perf", fit_performance_model) for seed in range(20)]
    assert sum(low <= PERF_PEAK <= high for low, high in intervals) >= 17


@pytest.mark.parametrize("options", [{}, {"with_experience": True}])
def test_draws_pool_every_sigma_and_pass_options_to_the_fit(options: dict) -> None:
    df = _simulate("win", seed=2, n_fighters=150)
    ages, sigmas = np.array([25.0, 30.0]), (0.1, 3.0)
    curves = draw_curves(df, ages, sigmas, **options)
    for sigma, draws in zip(sigmas, np.split(curves, len(sigmas)), strict=True):
        expected = laplace_fit(df, sigma, **options).model.age_curve(ages)
        np.testing.assert_allclose(draws.mean(axis=0), expected, atol=0.03)


@pytest.mark.parametrize(("kind", "fit_fn"), MODELS)
def test_curve_and_covariance_match_a_direct_solve(kind: str, fit_fn: Callable) -> None:
    # Integrates the abilities out by generalised least squares, a different route from
    # laplace_fit. Fails if fights count twice, abilities are held fixed or a strike rate
    # from a short fight counts as much as one from a full fight.
    sigma = 0.8
    df = _simulate(kind, seed=2, n_fighters=150)
    df["fight_seconds"] = 300.0 * (1 + df.groupby("fight_id").ngroup() % 3)
    best_fit, fit = fit_fn(df, sigma), laplace_fit(df, sigma, fit_fn)
    fights = df[df["fighter_id"] < df["opponent_id"]]
    z_mat, n_fixed, _ = _design(fights, False, best_fit.knots, best_fit.bounds)
    x, a = z_mat[:, :n_fixed].toarray(), z_mat[:, n_fixed:]
    if kind == "win":
        linear = best_fit.predict_linear(fights)
        prob = 1 / (1 + np.exp(-linear))
        weight = prob * (1 - prob)
        outcome = linear + ((fights["result"] == "W") - prob) / weight
    else:
        weight = fights["fight_seconds"] / 900
        outcome = fights["sig_str_diff_per_min"] / best_fit.info["y_sd"]
    v_inv = np.linalg.inv((sigma**2 * a @ a.T).toarray() + np.diag(1 / weight))
    cov = np.linalg.inv(x.T @ v_inv @ x)
    beta = cov @ x.T @ v_inv @ outcome
    if kind == "perf":
        resid = outcome - x @ beta
        cov *= resid @ v_inv @ resid / (len(fights) - n_fixed)
    np.testing.assert_allclose(best_fit.beta, beta, atol=1e-3)  # the win fit is iterative
    np.testing.assert_allclose(fit.beta_cov, cov, rtol=1e-6)


def test_win_curve_is_not_too_flat() -> None:
    # The likeliest curve averages 90% of the true decline here, and the posterior mean 98%.
    # Forty datasets, because one is far too noisy to tell them apart (checked 27/12/2026).
    ages, scale = np.array([38.0]), 0.02
    declines = [
        laplace_fit(_simulate("win", seed, 300, scale), sigma=1.0).model.age_curve(ages)[0]
        for seed in range(40)
    ]
    true_decline = scale * ((30.0 - WIN_PEAK) ** 2 - (38.0 - WIN_PEAK) ** 2)
    assert np.mean(declines) / true_decline == pytest.approx(1, abs=0.05)


def test_prime_ends_at_the_last_age_near_the_maximum() -> None:
    ages = np.array([25.0, 26.0, 27.0, 28.0])
    curves = np.array([[0.0, 0.5, 0.45, 0.1], [0.5, 0.3, 0.2, 0.41]])
    np.testing.assert_array_equal(peak_ages(curves, ages), [26.0, 25.0])
    np.testing.assert_array_equal(prime_end_ages(curves, ages), [27.0, 28.0])
