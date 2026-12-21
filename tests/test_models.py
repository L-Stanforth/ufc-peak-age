"""Tests for the peak-age models, on simulated data with a known age curve."""

import numpy as np
import pandas as pd

from ufc_peak_age.analysis.models import (
    age_basis,
    fit_performance_model,
    fit_win_model,
)

WIN_PEAK = 29.0
PERF_PEAK = 31.0
# The plan says 8 years, but then nobody is observed past ~36, so the spline column for the
# 37-52 range is unidentified (and unpenalised). 12 years keeps every column identified.
CAREER_YEARS = 12


def _simulate(
    kind: str, seed: int = 0, n_fighters: int = 600, age_scale: float = 0.01
) -> pd.DataFrame:
    """Simulate fighter-fight rows (both perspectives) with a known quadratic age effect.

    Ability is drawn independently of birth date, as the model assumes.
    """
    rng = np.random.default_rng(seed)
    dob = rng.uniform(1975, 2000, n_fighters)  # decimal years
    ability = rng.normal(0, 1, n_fighters)
    start = dob + rng.uniform(20, 28, n_fighters)
    end = start + CAREER_YEARS
    peak = WIN_PEAK if kind == "win" else PERF_PEAK
    scale = age_scale if kind == "win" else 2 * age_scale

    def f(a: np.ndarray | float) -> np.ndarray | float:
        return -scale * (a - peak) ** 2

    rows: list[dict] = []
    fight_no = 0
    for i in range(n_fighters):
        for t in np.sort(rng.uniform(start[i], end[i], rng.integers(4, 16))):
            active = np.flatnonzero((start <= t) & (end >= t) & (np.arange(n_fighters) != i))
            if len(active) == 0:
                continue
            j = int(rng.choice(active))
            ai, aj = t - dob[i], t - dob[j]
            eta = f(ai) - f(aj) + ability[i] - ability[j]
            if kind == "win":
                win = rng.random() < 1 / (1 + np.exp(-eta))
                metric, secs = np.nan, 900.0
            else:
                win = eta > 0
                metric, secs = eta + rng.normal(0, 1.0), 900.0
            for own, opp, a_own, a_opp, sign in ((i, j, ai, aj, 1), (j, i, aj, ai, -1)):
                rows.append(
                    {
                        "fight_id": f"f{fight_no}",
                        "fighter_id": f"x{own}",
                        "opponent_id": f"x{opp}",
                        "age_at_fight": a_own,
                        "opponent_age_at_fight": a_opp,
                        "result": "W" if (win if sign == 1 else not win) else "L",
                        "sig_str_diff_per_min": sign * metric,
                        "fight_seconds": secs,
                        "event_date": t,
                    }
                )
            fight_no += 1
    df = pd.DataFrame(rows).sort_values(["fighter_id", "event_date"])
    df["prior_ufc_fights"] = df.groupby("fighter_id").cumcount()
    prior = df.set_index(["fight_id", "fighter_id"])["prior_ufc_fights"]
    df["opponent_prior_ufc_fights"] = [
        prior[(fid, opp)] for fid, opp in zip(df["fight_id"], df["opponent_id"], strict=True)
    ]
    return df.reset_index(drop=True)


# The true curves are flat near the peak (as in the real data), so small simulations give
# noisy peaks. 3,000 fighters keeps the error under 0.6 years across seeds 0-9 for both
# models (checked 21/12/2026), leaving a wide margin under the 1.5-year tolerance.
RECOVERY_FIGHTERS = 3000


def test_win_model_recovers_peak() -> None:
    model = fit_win_model(_simulate("win", seed=0, n_fighters=RECOVERY_FIGHTERS))
    assert abs(model.peak() - WIN_PEAK) < 1.5
    assert model.n_fighters > 2500


def test_performance_model_recovers_peak() -> None:
    model = fit_performance_model(_simulate("perf", seed=0, n_fighters=RECOVERY_FIGHTERS))
    assert abs(model.peak() - PERF_PEAK) < 1.5


def test_age_basis_deterministic() -> None:
    single = age_basis(np.array([30.0]))
    inside = age_basis(np.array([22.0, 30.0, 45.0]))
    # 6 knots (4 inner + 2 boundary), first column dropped
    assert single.shape[1] == inside.shape[1] == 5
    np.testing.assert_allclose(single[0], inside[1])


def test_only_abilities_penalised() -> None:
    df = _simulate("win", seed=2, n_fighters=300, age_scale=0.03)
    model = fit_win_model(df, sigma=1e-6)
    assert np.abs(model.abilities).max() < 1e-3
    assert np.ptp(model.age_curve(np.arange(20.0, 40.0, 1.0))) > 0.5


def test_bootstrap_peak_and_curves_matches_bootstrap_peak() -> None:
    from ufc_peak_age.analysis.models import bootstrap_peak, bootstrap_peak_and_curves

    df = _simulate("win", seed=3, n_fighters=120)
    ages = np.arange(20.0, 41.0, 1.0)
    peaks, curves = bootstrap_peak_and_curves(df, fit_win_model, ages, n_boot=4, seed=7)
    np.testing.assert_allclose(peaks, bootstrap_peak(df, fit_win_model, n_boot=4, seed=7))
    assert curves.shape == (4, len(ages))
