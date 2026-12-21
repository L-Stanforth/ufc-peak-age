"""Cross-validation of the ability-penalty sigma (see "Choosing sigma" in docs/method.md).

Folds are assigned per fight, so both rows of a fight are always in the same fold and a
fight never trains and tests the model at once. Fighters with no training fights get
theta = 0, the prior mean, through ``AgeModel.predict_linear``.
"""

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import pandas as pd

from ufc_peak_age.analysis.models import AgeModel

Kind = Literal["win", "perf"]
COLUMNS = ["sigma", "mean_score", "se_score", "n_test_fights"]


def fight_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Return a fold index (0 .. n_folds-1) per row, assigned per ``fight_id``."""
    fight_ids = df["fight_id"].unique()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(fight_ids)
    fold_of = pd.Series(np.arange(len(shuffled)) % n_folds, index=shuffled)
    return fold_of.loc[df["fight_id"]].to_numpy()


def _score(model: AgeModel, test: pd.DataFrame, kind: Kind) -> tuple[float, int]:
    """Held-out score on ``test`` and the number of fights scored.

    Win: mean log-loss per fight, from the row where fighter_id < opponent_id (each
    fight once). Perf: weighted mean squared error of the outcome divided by the
    *training* SD, with weights min(minutes, 15) / 15 (both rows of a fight give the
    same error and weight, so this is the per-fight weighted mean).
    """
    if kind == "win":
        rows = test[test["result"].isin(["W", "L"]) & (test["fighter_id"] < test["opponent_id"])]
        z = model.predict_linear(rows)
        s = np.where(rows["result"].to_numpy() == "W", 1.0, -1.0)
        return float(np.logaddexp(0.0, -s * z).mean()), int(rows["fight_id"].nunique())
    rows = test[test["sig_str_diff_per_min"].notna()]
    y = rows["sig_str_diff_per_min"].to_numpy(float) / model.info["y_sd"]
    w = np.minimum(rows["fight_seconds"].to_numpy(float) / 60.0, 15.0) / 15.0
    err = (y - model.predict_linear(rows)) ** 2
    return float((w * err).sum() / w.sum()), int(rows["fight_id"].nunique())


def cv_sigma(
    df: pd.DataFrame,
    fit_fn: Callable[..., AgeModel],
    sigmas: Sequence[float],
    n_folds: int = 5,
    seed: int = 42,
    kind: Kind = "win",
) -> pd.DataFrame:
    """K-fold cross-validation (over fights) of ``sigma``.

    Returns one row per sigma: the mean of the per-fold scores, the standard error of
    that mean across folds (sd / sqrt(n_folds)) and the total fights tested.
    """
    folds = fight_folds(df, n_folds, seed)
    out = []
    for sigma in sigmas:
        scores, n_test = [], 0
        for k in range(n_folds):
            model = fit_fn(df[folds != k], sigma=sigma)
            score, n = _score(model, df[folds == k], kind)
            scores.append(score)
            n_test += n
        arr = np.asarray(scores)
        out.append(
            {
                "sigma": sigma,
                "mean_score": arr.mean(),
                "se_score": arr.std(ddof=1) / np.sqrt(n_folds),
                "n_test_fights": n_test,
            }
        )
    return pd.DataFrame(out, columns=COLUMNS)


def temporal_holdout(
    df: pd.DataFrame,
    fit_fn: Callable[..., AgeModel],
    sigmas: Sequence[float],
    cutoff: str = "2023-01-01",
    kind: Kind = "win",
) -> pd.DataFrame:
    """Train on events before ``cutoff``, test on events from it onwards.

    Same scores as ``cv_sigma``; ``se_score`` is NaN because there is a single split.
    """
    dates = pd.to_datetime(df["event_date"])
    train, test = df[dates < pd.Timestamp(cutoff)], df[dates >= pd.Timestamp(cutoff)]
    out = []
    for sigma in sigmas:
        score, n = _score(fit_fn(train, sigma=sigma), test, kind)
        out.append({"sigma": sigma, "mean_score": score, "se_score": np.nan, "n_test_fights": n})
    return pd.DataFrame(out, columns=COLUMNS)
