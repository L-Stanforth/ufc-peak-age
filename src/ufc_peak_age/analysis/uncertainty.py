"""Uncertainty of a model's age curve, including the choice of sigma.

A fighter bootstrap is too narrow for these models: in simulations its 95% interval held
the true peak well under 95% of the time (notebook 07). Here curves are drawn from a normal
approximation to the posterior, and pooled over every plausible sigma. Both its centre and its
spread allow for the abilities being uncertain.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

from ufc_peak_age.analysis.cv import cv_sigma
from ufc_peak_age.analysis.models import (
    HEADLINE_SIGMAS_WIN,
    REF_AGE,
    ROW_WEIGHT,
    AgeModel,
    _design,
    age_basis,
    fit_win_model,
)

SIGMA_GRID: tuple[float, ...] = (0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.0, 2.8)
# A curve within this many log-odds of its maximum counts as "in the prime": at most a
# 52.5% chance for the peak age against an equal fighter.
PRIME_TOLERANCE = 0.1


@dataclass
class LaplaceFit:
    """A fitted model with the covariance of its age coefficients.

    ``noise_var`` is the strike model's residual variance for a fight of 15 minutes or more, in
    units of the standardised outcome. It is 1 for the win model, which has no such parameter.
    """

    model: AgeModel
    beta_cov: np.ndarray
    log_marginal_likelihood: float
    noise_var: float = 1.0


def laplace_fit(
    df: pd.DataFrame,
    sigma: float,
    fit_fn: Callable[..., AgeModel] = fit_win_model,
    **fit_kwargs: object,
) -> LaplaceFit:
    """Fit a model and approximate its posterior by a normal.

    ``fit_fn`` is ``fit_win_model`` or ``fit_performance_model``. For the strike model the
    normal is exact, and the noise variance is set to its REML estimate. For the win model,
    ``beta`` is moved from the best fit to the posterior mean. The abilities stay at the best
    fit, so use ``fit_win_model`` for predictions.
    ``log_marginal_likelihood`` is up to a constant that does not depend on ``sigma``.
    """
    is_win = fit_fn is fit_win_model
    df = df[df["result"].isin(["W", "L"]) if is_win else df["sig_str_diff_per_min"].notna()]
    model = fit_fn(df, sigma=sigma, **fit_kwargs)
    z_mat, n_fixed, ids = _design(df, model.exp_beta is not None, model.knots, model.bounds)
    n_age = len(model.beta)
    if is_win:
        prob = 1.0 / (1.0 + np.exp(-model.predict_linear(df)))
        weights = prob * (1.0 - prob)
    else:
        weights = np.minimum(df["fight_seconds"].to_numpy(float) / 60.0, 15.0) / 15.0
    hessian = (z_mat.T @ sp.diags(ROW_WEIGHT * weights) @ z_mat).toarray()
    ability = np.arange(n_fixed, len(hessian))
    hessian[ability, ability] += 1.0 / sigma**2
    chol = cho_factor(hessian, lower=True)
    log_ml = -len(ids) * np.log(sigma) - np.log(np.diag(chol[0])).sum()
    noise_var = 1.0
    if is_win:
        log_ml -= model.info["loss"]
    else:
        dof = ROW_WEIGHT * len(df) - n_fixed
        noise_var = 2 * model.info["loss"] / dof
        log_ml -= 0.5 * dof * np.log(noise_var)
    inverse = cho_solve(chol, np.eye(len(hessian)))
    beta_cov = noise_var * inverse[:n_age, :n_age]
    if is_win:
        # A win/loss likelihood is skewed, so its best fit is not its mean: used as the centre, it
        # makes the curve about 10% too flat. This is the first-order step from one to the other.
        logit_var = np.asarray(z_mat.multiply(z_mat @ inverse).sum(axis=1)).ravel()
        skew = ROW_WEIGHT * weights * (1 - 2 * prob) * logit_var
        model = replace(model, beta=model.beta - 0.5 * inverse[:n_age] @ (z_mat.T @ skew))
    return LaplaceFit(model, beta_cov, log_ml, noise_var)


def sigma_scores(
    df: pd.DataFrame,
    grid: Sequence[float] = SIGMA_GRID,
    fit_fn: Callable[..., AgeModel] = fit_win_model,
) -> pd.DataFrame:
    """Score each sigma by marginal likelihood (higher is better) and 5-fold CV (lower is)."""
    out = cv_sigma(df, fit_fn, grid, kind="win" if fit_fn is fit_win_model else "perf")
    out["log_marginal_likelihood"] = [
        laplace_fit(df, s, fit_fn).log_marginal_likelihood for s in grid
    ]
    return out


def plausible_sigmas(scores: pd.DataFrame) -> tuple[float, ...]:
    """Return every grid sigma between the likelihood's pick and cross-validation's pick."""
    picks = [
        scores.loc[scores["log_marginal_likelihood"].idxmax(), "sigma"],
        scores.loc[scores["mean_score"].idxmin(), "sigma"],
    ]
    return tuple(float(s) for s in scores["sigma"] if min(picks) <= s <= max(picks))


def draw_curves(
    df: pd.DataFrame,
    ages: np.ndarray,
    sigmas: Sequence[float] = HEADLINE_SIGMAS_WIN,
    fit_fn: Callable[..., AgeModel] = fit_win_model,
    n_draws: int = 4000,
    seed: int = 42,
    **fit_kwargs: object,
) -> np.ndarray:
    """Draw plausible age curves, relative to age 30, in equal numbers for each sigma.

    ``fit_kwargs`` go to ``fit_fn``. Returns an array of shape
    ``(n_draws * len(sigmas), len(ages))``.
    """
    rng = np.random.default_rng(seed)
    curves = []
    for sigma in sigmas:
        fit = laplace_fit(df, sigma, fit_fn, **fit_kwargs)
        knots, bounds = fit.model.knots, fit.model.bounds
        basis = age_basis(ages, knots, bounds) - age_basis(np.array([REF_AGE]), knots, bounds)
        curves.append(rng.multivariate_normal(fit.model.beta, fit.beta_cov, n_draws) @ basis.T)
    return np.vstack(curves)


def peak_ages(curves: np.ndarray, ages: np.ndarray) -> np.ndarray:
    """Return the age at which each curve (row) is highest."""
    return ages[curves.argmax(axis=1)]


def prime_end_ages(curves: np.ndarray, ages: np.ndarray) -> np.ndarray:
    """Return the last age at which each curve is within ``PRIME_TOLERANCE`` of its maximum."""
    in_prime = curves >= curves.max(axis=1, keepdims=True) - PRIME_TOLERANCE
    return ages[len(ages) - 1 - in_prime[:, ::-1].argmax(axis=1)]
