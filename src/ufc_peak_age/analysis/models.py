"""Peak-age models: penalised Bradley-Terry (wins) and weighted least squares (strikes).

The specification lives in ``docs/method.md``. Both models share one design: a fixed
natural-cubic-spline age basis (differenced between the fighter and the opponent), an
optional experience block, and a sparse fighter-ability block. Only the abilities are
penalised, so the age curve is unpenalised.
"""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd
import scipy.sparse as sp
from patsy import dmatrix
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve

from ufc_peak_age.analysis.curves import peak_from_curve, resample_fighters

KNOTS: tuple[float, ...] = (25.0, 29.0, 33.0, 37.0)
BOUNDS: tuple[float, float] = (18.0, 52.0)
PEAK_GRID: np.ndarray = np.arange(21.0, 40.0001, 0.1)
REF_AGE = 30.0
# Ability SDs used by every headline fit. Chosen by cross-validation in notebook 06
# (see "Choosing sigma" in docs/method.md): lowest mean 5-fold CV score over fights.
HEADLINE_SIGMA_WIN = 1.4
HEADLINE_SIGMA_PERF = 1.0
# 200 resamples left the lower limit of the interval moving by over a year between seeds.
N_BOOT = 2000
# Each fight has two rows, one per fighter. Half weight counts it once, so sigma is the
# ability SD rather than SD / sqrt(2).
ROW_WEIGHT = 0.5


def age_basis(
    ages: np.ndarray,
    knots: Sequence[float] = KNOTS,
    bounds: tuple[float, float] = BOUNDS,
) -> np.ndarray:
    """Natural cubic spline basis with fixed knots, first column dropped.

    The unconstrained ``cr`` basis sums to one, so dropping a column removes the
    constant (which cancels in the difference between fighter and opponent anyway).
    Knots and bounds are explicit, so a given age always gives the same row.
    """
    x = np.asarray(ages, dtype=float)
    mat = dmatrix(
        "cr(x, knots=knots, lower_bound=lo, upper_bound=hi, constraints=None) - 1",
        {"x": x, "knots": list(knots), "lo": bounds[0], "hi": bounds[1]},
        return_type="matrix",
    )
    return np.asarray(mat)[:, 1:]


def _experience_basis(prior: np.ndarray) -> np.ndarray:
    """Experience terms g(log(1 + prior UFC fights)) as a linear + quadratic pair.

    A fixed polynomial (no data-dependent knots) keeps the basis identical across
    bootstrap resamples. No constant is needed since it cancels in the difference.
    """
    x = np.log1p(np.asarray(prior, dtype=float))
    return np.column_stack([x, x**2])


@dataclass
class AgeModel:
    """A fitted age curve plus bookkeeping.

    ``age_curve`` returns f(age) - f(30). For the win model the unit is log-odds; for
    the performance model it is standard deviations of the strike differential.
    """

    beta: np.ndarray
    knots: Sequence[float]
    bounds: tuple[float, float]
    n_fights: int
    n_fighters: int
    abilities: np.ndarray
    converged: bool = True
    n_iter: int = 0
    exp_beta: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    fighter_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))

    def _f(self, ages: np.ndarray) -> np.ndarray:
        return age_basis(ages, self.knots, self.bounds) @ self.beta

    def age_curve(self, ages: np.ndarray) -> np.ndarray:
        """Return f(ages) - f(30)."""
        ages = np.asarray(ages, dtype=float)
        return self._f(ages) - self._f(np.array([REF_AGE]))[0]

    def peak(self) -> float:
        """Age on ``PEAK_GRID`` where the fitted curve is highest."""
        return peak_from_curve(PEAK_GRID, self.age_curve(PEAK_GRID))

    def predict_linear(self, df: pd.DataFrame) -> np.ndarray:
        """Linear predictor for fighter-fight rows, possibly of unseen fighters.

        Equals (age basis difference) @ beta [+ experience difference @ exp_beta]
        + theta_own - theta_opp, with theta = 0 (the prior mean) for any fighter id that
        was not in the training data. For the win model this is the log-odds of the
        fighter winning; for the performance model it is the standardised strike
        differential.
        """
        own = df["age_at_fight"].to_numpy(float)
        opp = df["opponent_age_at_fight"].to_numpy(float)
        z = (age_basis(own, self.knots, self.bounds) - age_basis(opp, self.knots, self.bounds)) @ (
            self.beta
        )
        if self.exp_beta is not None:
            z = (
                z
                + (
                    _experience_basis(df["prior_ufc_fights"])
                    - _experience_basis(df["opponent_prior_ufc_fights"])
                )
                @ self.exp_beta
            )
        index = pd.Index(self.fighter_ids)
        theta = np.append(self.abilities, 0.0)  # last slot catches unseen ids (get_indexer -1)
        own_theta = theta[index.get_indexer(df["fighter_id"])]
        opp_theta = theta[index.get_indexer(df["opponent_id"])]
        return z + own_theta - opp_theta


def _design(
    df: pd.DataFrame, with_experience: bool, knots: Sequence[float], bounds: tuple[float, float]
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """Return (dense-ish fixed-effect block X, sparse ability block A, fighter ids)."""
    own = df["age_at_fight"].to_numpy(float)
    opp = df["opponent_age_at_fight"].to_numpy(float)
    x = age_basis(own, knots, bounds) - age_basis(opp, knots, bounds)
    if with_experience:
        x = np.hstack(
            [
                x,
                _experience_basis(df["prior_ufc_fights"])
                - _experience_basis(df["opponent_prior_ufc_fights"]),
            ]
        )
    ids = np.unique(np.concatenate([df["fighter_id"].to_numpy(), df["opponent_id"].to_numpy()]))
    pos = pd.Series(np.arange(len(ids)), index=ids)
    n = len(df)
    rows = np.arange(n)
    a = sp.csr_matrix(
        (
            np.concatenate([np.ones(n), -np.ones(n)]),
            (
                np.concatenate([rows, rows]),
                np.concatenate(
                    [pos[df["fighter_id"]].to_numpy(), pos[df["opponent_id"]].to_numpy()]
                ),
            ),
        ),
        shape=(n, len(ids)),
    )
    return sp.csr_matrix(x), a, ids


def _n_age_cols(knots: Sequence[float]) -> int:
    """Width of ``age_basis``: cr gives len(knots) + 2 columns, minus the dropped first one."""
    return len(knots) + 1


def fit_win_model(
    df: pd.DataFrame,
    sigma: float = HEADLINE_SIGMA_WIN,
    with_experience: bool = False,
    knots: Sequence[float] = KNOTS,
    bounds: tuple[float, float] = BOUNDS,
) -> AgeModel:
    """Fit the penalised Bradley-Terry win model by L-BFGS-B.

    Loss = 0.5 sum log(1 + exp(-s * z)) + sum(theta^2) / (2 sigma^2), where z = X beta +
    A theta and s = +1 for a win, -1 for a loss. No intercept; only theta penalised.
    The 0.5 counts each fight once, because it has two rows (see ``ROW_WEIGHT``).
    ``df`` must hold one row per fighter-fight with result W or L.
    """
    df = df[df["result"].isin(["W", "L"])]
    x, a, ids = _design(df, with_experience, knots, bounds)
    s = np.where(df["result"].to_numpy() == "W", 1.0, -1.0)
    z_mat = sp.hstack([x, a], format="csr")
    zt = z_mat.T.tocsr()
    p = x.shape[1]
    inv_var = 1.0 / sigma**2

    def loss_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = z_mat @ w
        m = -s * z
        nll = ROW_WEIGHT * np.logaddexp(0.0, m).sum()
        # d/dz log(1+exp(m)) = sigmoid(m) * (-s); sigmoid via logaddexp for stability
        sig = np.exp(m - np.logaddexp(0.0, m))
        g = zt @ (-ROW_WEIGHT * s * sig)
        theta = w[p:]
        g[p:] += theta * inv_var
        return nll + 0.5 * inv_var * theta @ theta, g

    res = minimize(
        loss_grad,
        np.zeros(z_mat.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "maxfun": 5000, "ftol": 1e-12, "gtol": 1e-7},
    )
    n_age = _n_age_cols(knots)
    return AgeModel(
        beta=res.x[:n_age],
        exp_beta=res.x[n_age:p] if with_experience else None,
        knots=knots,
        bounds=bounds,
        n_fights=len(df),
        n_fighters=len(ids),
        abilities=res.x[p:],
        converged=bool(res.success),
        n_iter=int(res.nit),
        info={"message": str(res.message), "loss": float(res.fun)},
        fighter_ids=ids,
    )


def fit_performance_model(
    df: pd.DataFrame,
    sigma: float = HEADLINE_SIGMA_PERF,
    with_experience: bool = False,
    knots: Sequence[float] = KNOTS,
    bounds: tuple[float, float] = BOUNDS,
) -> AgeModel:
    """Fit the strike-differential model by penalised weighted least squares.

    The outcome is ``sig_str_diff_per_min`` (non-null rows), divided by its SD. Rows are
    weighted by w = min(minutes, 15) / 15, times ``ROW_WEIGHT`` so each fight counts once.
    Loss = 0.5 sum w r^2 + sum(theta^2) / (2 sigma^2); only theta is penalised. The normal
    equations are solved with ``spsolve``.
    """
    df = df[df["sig_str_diff_per_min"].notna()]
    x, a, ids = _design(df, with_experience, knots, bounds)
    y = df["sig_str_diff_per_min"].to_numpy(float)
    y_sd = float(y.std())
    y = y / y_sd
    w = ROW_WEIGHT * np.minimum(df["fight_seconds"].to_numpy(float) / 60.0, 15.0) / 15.0
    z_mat = sp.hstack([x, a], format="csr")
    wz = sp.diags(w) @ z_mat
    lhs = (z_mat.T @ wz).tocsc()
    p = x.shape[1]
    pen = np.zeros(z_mat.shape[1])
    pen[p:] = 1.0 / sigma**2
    lhs = lhs + sp.diags(pen)
    sol = spsolve(lhs.tocsc(), z_mat.T @ (w * y))
    n_age = _n_age_cols(knots)
    return AgeModel(
        beta=sol[:n_age],
        exp_beta=sol[n_age:p] if with_experience else None,
        knots=knots,
        bounds=bounds,
        n_fights=len(df),
        n_fighters=len(ids),
        abilities=sol[p:],
        info={"y_sd": y_sd},
        fighter_ids=ids,
    )


def _fit_resample(
    df: pd.DataFrame,
    fit_fn: Callable[..., AgeModel],
    curve_ages: np.ndarray,
    fit_kwargs: dict,
    seed: np.random.SeedSequence,
) -> tuple[float, np.ndarray]:
    model = fit_fn(resample_fighters(df, np.random.default_rng(seed)), **fit_kwargs)
    return model.peak(), model.age_curve(curve_ages)


def bootstrap_peak_and_curves(
    df: pd.DataFrame,
    fit_fn: Callable[..., AgeModel],
    curve_ages: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 42,
    max_workers: int | None = None,
    **fit_kwargs: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Fighter-level bootstrap returning peaks and curves from the same resamples.

    Returns ``(peaks, curves)`` with shapes ``(n_boot,)`` and ``(n_boot, len(curve_ages))``.
    Runs in parallel, by default on all but two cores. Each resample has its own seed, so
    the result does not depend on the number of workers.
    """
    workers = min(max_workers or max(1, (os.cpu_count() or 1) - 2), n_boot)
    fit_one = partial(_fit_resample, df, fit_fn, curve_ages, fit_kwargs)
    seeds = np.random.SeedSequence(seed).spawn(n_boot)
    with ProcessPoolExecutor(workers) as pool:
        # The data is sent once per chunk, so use a few large chunks per worker.
        results = list(pool.map(fit_one, seeds, chunksize=max(1, n_boot // (4 * workers))))
    peaks, curves = zip(*results, strict=True)
    return np.array(peaks), np.vstack(curves)
