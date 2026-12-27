"""Tests for cross-validated sigma selection and held-out prediction."""

import numpy as np
import pandas as pd
from test_models import _simulate

from ufc_peak_age.analysis.cv import cv_sigma, fight_folds, temporal_holdout
from ufc_peak_age.analysis.models import age_basis, fit_performance_model, fit_win_model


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
    rows = df.iloc[:4].assign(opponent_id="new")
    age_part = (
        age_basis(rows["age_at_fight"], model.knots, model.bounds)
        - age_basis(rows["opponent_age_at_fight"], model.knots, model.bounds)
    ) @ model.beta
    own_ability = pd.Series(model.abilities, model.fighter_ids)[rows["fighter_id"]]
    np.testing.assert_allclose(model.predict_linear(rows), age_part + own_ability)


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
