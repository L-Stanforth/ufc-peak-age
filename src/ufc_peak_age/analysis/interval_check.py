"""Check the method on simulated UFC histories where the true peak is known (notebook 07)."""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial

import numpy as np
import pandas as pd

from ufc_peak_age.analysis.curves import percentile_interval, resample_fighters
from ufc_peak_age.analysis.cv import temporal_holdout
from ufc_peak_age.analysis.models import (
    HEADLINE_SIGMA_PERF,
    HEADLINE_SIGMA_WIN,
    PEAK_GRID,
    AgeModel,
    fit_performance_model,
    fit_win_model,
)
from ufc_peak_age.analysis.simulate import simulate_history
from ufc_peak_age.analysis.uncertainty import (
    SIGMA_GRID,
    draw_curves,
    laplace_fit,
    peak_ages,
    plausible_sigmas,
    sigma_scores,
)


@dataclass(frozen=True)
class Truth:
    """What a simulated history is built from. ``peak_shift`` moves the fitted curve in years."""

    ability_sd: float
    peak_shift: float = 0.0
    cut_and_match: bool = True


def _bootstrap_peaks(
    df: pd.DataFrame, fit_fn: Callable[..., AgeModel], n_boot: int, seed: int
) -> np.ndarray:
    """Peaks from refitting at the default sigma on resampled fighters (the old method)."""
    rng = np.random.default_rng(seed)
    return np.array([fit_fn(resample_fighters(df, rng)).peak() for _ in range(n_boot)])


def _headline_peaks(
    df: pd.DataFrame, fit_fn: Callable[..., AgeModel], scores: pd.DataFrame, seed: int
) -> np.ndarray:
    sigmas = plausible_sigmas(scores)
    return peak_ages(draw_curves(df, PEAK_GRID, sigmas, fit_fn, n_draws=1000, seed=seed), PEAK_GRID)


def _with_interval(out: dict, peaks: np.ndarray) -> dict:
    low, high = percentile_interval(peaks)
    return out | {"low": low, "high": high, "covered": low <= out["true_peak"] <= high}


def _check_once(df: pd.DataFrame, n_boot: int, case: tuple[Truth, int]) -> dict:
    truth, seed = case
    fitted = laplace_fit(df, HEADLINE_SIGMA_WIN).model
    ages = np.arange(18.0, 52.01, 0.1)
    curve = fitted.age_curve(ages)
    sim = simulate_history(
        df,
        lambda age: np.interp(age - truth.peak_shift, ages, curve),
        truth.ability_sd,
        seed,
        truth.cut_and_match,
    )
    out = asdict(truth) | {"seed": seed, "true_peak": fitted.peak() + truth.peak_shift}
    if n_boot:
        return _with_interval(out, _bootstrap_peaks(sim, fit_win_model, n_boot, seed))
    scores = sigma_scores(sim)
    holdout = temporal_holdout(sim, fit_win_model, SIGMA_GRID)
    out["likelihood_sigma"] = scores.loc[scores["log_marginal_likelihood"].idxmax(), "sigma"]
    out["cv_sigma"] = scores.loc[scores["mean_score"].idxmin(), "sigma"]
    out["holdout_sigma"] = holdout.loc[holdout["mean_score"].idxmin(), "sigma"]
    return _with_interval(out, _headline_peaks(sim, fit_win_model, scores, seed))


def simulate_strikes(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, float]:
    """Redraw every strike differential from the fitted strike model; return it and its peak.

    Fights, ages and fight lengths stay as they were, so this has no cuts or matchmaking
    that respond to the simulated results.
    """
    rng = np.random.default_rng(seed)
    df = df[df["sig_str_diff_per_min"].notna()].sort_values("fight_id")
    truth = laplace_fit(df, HEADLINE_SIGMA_PERF, fit_performance_model)
    curve, noise_sd = truth.model.age_curve, np.sqrt(truth.noise_var)
    ids = truth.model.fighter_ids
    ability = pd.Series(rng.normal(0, HEADLINE_SIGMA_PERF * noise_sd, len(ids)), ids)

    fights = df.drop_duplicates("fight_id").set_index("fight_id")
    share_of_15_min = np.minimum(fights["fight_seconds"].to_numpy(float) / 60.0, 15.0) / 15.0
    outcome = (
        curve(fights["age_at_fight"].to_numpy(float))
        - curve(fights["opponent_age_at_fight"].to_numpy(float))
        + fights["fighter_id"].map(ability)
        - fights["opponent_id"].map(ability)
        + rng.normal(size=len(fights)) * noise_sd / np.sqrt(share_of_15_min)
    )
    sign = np.where(df["fighter_id"] == df["fight_id"].map(fights["fighter_id"]), 1.0, -1.0)
    sim = df.assign(sig_str_diff_per_min=sign * df["fight_id"].map(outcome))
    return sim, truth.model.peak()


def _check_strikes_once(df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    sim, true_peak = simulate_strikes(df, seed)
    out = {"seed": seed, "true_peak": true_peak}
    if n_boot:
        return _with_interval(out, _bootstrap_peaks(sim, fit_performance_model, n_boot, seed))
    scores = sigma_scores(sim, fit_fn=fit_performance_model)
    return _with_interval(out, _headline_peaks(sim, fit_performance_model, scores, seed))


def _run(check: Callable[..., dict], cases: Sequence) -> pd.DataFrame:
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 1) - 2)) as pool:
        return pd.DataFrame(pool.map(check, cases))


def check_intervals(
    df: pd.DataFrame, truths: Sequence[Truth], n_reps: int, n_boot: int = 0
) -> pd.DataFrame:
    """Simulate ``n_reps`` histories per truth and record whether the interval held the peak.

    Uses the headline method, or with ``n_boot`` > 0 the fighter bootstrap at a single sigma.
    """
    cases = [(truth, seed) for seed in range(n_reps) for truth in truths]
    return _run(partial(_check_once, df, n_boot), cases)


def check_strike_intervals(df: pd.DataFrame, n_reps: int, n_boot: int = 0) -> pd.DataFrame:
    """Do the same for the strike model, on ``n_reps`` redraws of the real fights."""
    return _run(partial(_check_strikes_once, df, n_boot), range(n_reps))
