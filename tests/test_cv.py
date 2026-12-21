"""Tests for cross-validated sigma selection and held-out prediction."""

import numpy as np
import pandas as pd
from test_models import _simulate

from ufc_peak_age.analysis.cv import cv_sigma, fight_folds, temporal_holdout
from ufc_peak_age.analysis.models import age_basis, fit_performance_model, fit_win_model

# True ability SD is 1. With 1,500 fighters the CV winner was 0.75 for every seed 0-7
# (checked 21/12/2026), so the {0.75, 1, 1.5} window is not a lucky seed.
SIM_FIGHTERS = 1500
GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]


def test_fight_folds_keep_fight_rows_together() -> None:
    df = _simulate("win", seed=1, n_fighters=150)
    folds = fight_folds(df, n_folds=5, seed=42)
    assert len(folds) == len(df)
    per_fight = pd.Series(folds).groupby(df["fight_id"].to_numpy()).nunique()
    assert (per_fight == 1).all()
    assert set(np.unique(folds)) == set(range(5))
    np.testing.assert_array_equal(folds, fight_folds(df, n_folds=5, seed=42))


def test_predict_linear_unseen_fighter_uses_zero_ability() -> None:
    df = _simulate("win", seed=2, n_fighters=150)
    model = fit_win_model(df, sigma=1.0)
    rows = df.iloc[:4].copy()
    # Unseen own and opponent ids: only the age part remains.
    unseen = rows.assign(fighter_id="new_a", opponent_id="new_b")
    expected = (
        age_basis(unseen["age_at_fight"].to_numpy(), model.knots, model.bounds)
        - age_basis(unseen["opponent_age_at_fight"].to_numpy(), model.knots, model.bounds)
    ) @ model.beta
    np.testing.assert_allclose(model.predict_linear(unseen), expected)
    # Seen fighters add their abilities.
    pos = {f: i for i, f in enumerate(model.fighter_ids)}
    seen = model.predict_linear(rows)
    theta = np.array(
        [
            model.abilities[pos[a]] - model.abilities[pos[b]]
            for a, b in zip(rows["fighter_id"], rows["opponent_id"], strict=True)
        ]
    )
    base = (
        age_basis(rows["age_at_fight"].to_numpy(), model.knots, model.bounds)
        - age_basis(rows["opponent_age_at_fight"].to_numpy(), model.knots, model.bounds)
    ) @ model.beta
    np.testing.assert_allclose(seen, base + theta)


def test_cv_output_shape_and_perf_scale() -> None:
    df = _simulate("perf", seed=3, n_fighters=200)
    out = cv_sigma(df, fit_performance_model, [0.5, 1.0], kind="perf")
    assert list(out.columns) == ["sigma", "mean_score", "se_score", "n_test_fights"]
    assert out["n_test_fights"].eq(df["fight_id"].nunique()).all()
    # Outcome is standardised, so a sensible model scores below the variance (~1).
    assert (out["mean_score"] < 1.0).all()


def test_temporal_holdout_splits_by_date() -> None:
    df = _simulate("win", seed=4, n_fighters=200)
    cut = float(df["event_date"].quantile(0.7))
    df["event_date"] = pd.to_datetime(
        (df["event_date"] - 1970.0) * 365.25 * 86400, unit="s", origin="unix"
    )
    cutoff = str((pd.Timestamp("1970-01-01") + pd.Timedelta(days=(cut - 1970.0) * 365.25)).date())
    out = temporal_holdout(df, fit_win_model, [0.5, 1.0], cutoff=cutoff, kind="win")
    n_test = df.loc[df["event_date"] >= cutoff, "fight_id"].nunique()
    assert out["n_test_fights"].eq(n_test).all()
    assert out["mean_score"].notna().all()


def test_cv_picks_sigma_near_truth() -> None:
    df = _simulate("win", seed=0, n_fighters=SIM_FIGHTERS)
    out = cv_sigma(df, fit_win_model, GRID, kind="win")
    best = float(out.loc[out["mean_score"].idxmin(), "sigma"])
    assert best in {0.75, 1.0, 1.5}
