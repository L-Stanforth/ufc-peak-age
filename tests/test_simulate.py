"""Tests for the simulated UFC histories."""

import pandas as pd
import pytest
from test_models import _simulate

from ufc_peak_age.analysis.simulate import exit_rates, simulate_history


@pytest.fixture(scope="module")
def roster() -> pd.DataFrame:
    df = _simulate("win", seed=0, n_fighters=400)
    # Monthly events, so each date holds a full card.
    df["event_date"] = pd.to_datetime(
        (df["event_date"] - 1970) * 365.25, unit="D"
    ).dt.normalize() + pd.offsets.MonthEnd(0)
    # Cut every fighter after a first loss, so exit rates have something to learn from.
    df = df.sort_values(["fighter_id", "event_date"])
    losses_before = df["result"].eq("L").groupby(df["fighter_id"]).cumsum() - df["result"].eq("L")
    return df[losses_before == 0]


def test_exit_rates_follow_the_current_losing_streak() -> None:
    rows = [("a", "L"), ("a", "L"), ("a", "W"), ("b", "W"), ("b", "L"), ("c", "L")]
    df = pd.DataFrame(rows, columns=["fighter_id", "result"])
    df["event_date"] = pd.to_datetime("2000-01-01") + pd.to_timedelta(range(6), unit="D")
    df["age_at_fight"] = 25.0
    much_later = df.iloc[[5]].assign(fighter_id="d", event_date=pd.Timestamp("2020-01-01"))
    rates = exit_rates(pd.concat([df, much_later], ignore_index=True))
    assert rates[(0, False)] == 0.5  # a's win was the last fight, b's was not
    assert rates[(1, False)] == pytest.approx(2 / 3)  # b and c left, a came back
    assert rates[(2, False)] == 0.0


def test_history_is_consistent(roster: pd.DataFrame) -> None:
    sim = simulate_history(roster, lambda age: 0.0, ability_sd=1.0, seed=1)
    fights = sim.groupby("fight_id")
    assert (fights.size() == 2).all()
    assert (fights["result"].apply(lambda r: set(r) == {"W", "L"})).all()
    assert not sim.duplicated(["fighter_id", "event_date"]).any()
    debut = roster.groupby("fighter_id")["event_date"].min()
    assert (sim["event_date"] >= sim["fighter_id"].map(debut)).all()
    pd.testing.assert_frame_equal(
        sim, simulate_history(roster, lambda age: 0.0, ability_sd=1.0, seed=1)
    )


def test_only_the_cut_version_gives_winners_longer_careers(roster: pd.DataFrame) -> None:
    def debut_win_advantage(cut_and_match: bool) -> float:
        sims = [
            simulate_history(roster, lambda age: 0.0, 1.0, seed, cut_and_match) for seed in range(4)
        ]
        careers = pd.concat(
            s.groupby("fighter_id").agg(debut=("result", "first"), n=("result", "size"))
            for s in sims
        )
        means = careers.groupby("debut")["n"].mean()
        return means["W"] - means["L"]

    assert debut_win_advantage(True) > 1.0
    assert abs(debut_win_advantage(False)) < 0.5
