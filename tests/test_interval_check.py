"""Tests for the simulated strike data used to check the strike model's interval."""

import numpy as np
from test_models import _simulate

from ufc_peak_age.analysis.interval_check import simulate_strikes


def test_simulated_strikes_mirror_each_fight_and_keep_the_real_schedule() -> None:
    df = _simulate("perf", seed=0, n_fighters=150)
    sim, _ = simulate_strikes(df, seed=1)
    assert len(sim) == len(df)
    totals = sim.groupby("fight_id")["sig_str_diff_per_min"].sum()
    np.testing.assert_allclose(totals, 0, atol=1e-12)
    assert not np.allclose(
        sim["sig_str_diff_per_min"], df.loc[sim.index, "sig_str_diff_per_min"]
    )  # results are new
    kept = ["fight_id", "fighter_id", "age_at_fight", "fight_seconds"]
    assert sim[kept].equals(df.loc[sim.index, kept])
