"""Simulated UFC histories with a known age curve, to test the method against the truth.

Fighters keep their real birth date and never fight before their real debut date. Events
keep their real date and size. Results come from the win model with random abilities. Two
things the model itself ignores are built in: losers are cut (at the rates seen in the
data) and fighters meet opponents with a similar record.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25
MIN_REST = np.timedelta64(56, "D")
# Exit rates are measured on fights with at least this long to see whether a fighter returned.
FOLLOW_UP = pd.Timedelta(days=700)
OLD_AGE = 34.0
MAX_STREAK = 3
# Without cuts, fighters leave at a flat rate, set so careers average about 7 fights.
FLAT_EXIT_RATE = 0.075
MATCH_NOISE = 0.35


def exit_rates(df: pd.DataFrame) -> pd.Series:
    """Share of fights that were the fighter's last, by losing streak (3 is 3 or more) and age."""
    d = df.sort_values(["fighter_id", "event_date"])
    lost = d["result"].eq("L")
    # Consecutive losses up to and including this fight: restart the count at each win.
    streak = lost.astype(int).groupby([d["fighter_id"], (~lost).cumsum()]).cumsum()
    table = pd.DataFrame(
        {
            "streak": streak.clip(upper=MAX_STREAK),
            "old": d["age_at_fight"] > OLD_AGE,
            "last": ~d["fighter_id"].duplicated(keep="last"),
        }
    )
    followed_up = d["event_date"] < d["event_date"].max() - FOLLOW_UP
    return table[followed_up].groupby(["streak", "old"])["last"].mean()


def simulate_history(
    df: pd.DataFrame,
    curve: Callable[[float], float],
    ability_sd: float,
    seed: int,
    cut_and_match: bool = True,
) -> pd.DataFrame:
    """Simulate one UFC history on the calendar and roster of ``df``.

    ``curve`` maps age to log-odds. With ``cut_and_match=False`` fighters leave at random and
    opponents are paired at random. Returns one row per fighter per fight, like the mart.
    """
    rng = np.random.default_rng(seed)
    first = df.sort_values("event_date").groupby("fighter_id").first()
    ids = first.index.to_numpy()
    debut = first["event_date"].to_numpy()
    born = debut - pd.to_timedelta(first["age_at_fight"] * DAYS_PER_YEAR, unit="D").to_numpy()
    ability = rng.normal(0, ability_sd, len(ids))
    rates = exit_rates(df).to_dict()
    active = np.ones(len(ids), dtype=bool)
    last_fight = np.full(len(ids), np.datetime64("1900-01-01"))
    wins, fights = np.zeros(len(ids)), np.zeros(len(ids))
    streak = np.zeros(len(ids), dtype=int)
    rows: list[tuple] = []

    for date, n_fights in df.groupby("event_date")["fight_id"].nunique().items():
        today = np.datetime64(date)
        pool = np.flatnonzero(active & (debut <= today) & (today - last_fight > MIN_REST))
        n_fights = min(n_fights, len(pool) // 2)
        # Book from those who have waited longest.
        waiting_since = np.maximum(last_fight[pool], debut[pool])
        pool = pool[np.argsort(waiting_since)][: max(2 * n_fights, int(0.6 * len(pool)))]
        booked = rng.choice(pool, 2 * n_fights, replace=False)
        if cut_and_match:
            win_rate = (wins[booked] + 1) / (fights[booked] + 2)
            standing = win_rate * np.sqrt(fights[booked] + 1)
            booked = booked[np.argsort(standing + rng.normal(0, MATCH_NOISE, len(booked)))]
        for i, j in booked.reshape(-1, 2):
            age_i, age_j = ((today - born[[i, j]]) / np.timedelta64(1, "D")) / DAYS_PER_YEAR
            log_odds = curve(age_i) - curve(age_j) + ability[i] - ability[j]
            i_won = rng.random() < 1 / (1 + np.exp(-log_odds))
            fight_id = f"sim{len(rows) // 2}"
            rows.append((fight_id, ids[i], ids[j], age_i, age_j, "W" if i_won else "L", date))
            rows.append((fight_id, ids[j], ids[i], age_j, age_i, "L" if i_won else "W", date))
            for k, won, age in ((i, i_won, age_i), (j, not i_won, age_j)):
                fights[k] += 1
                wins[k] += won
                streak[k] = 0 if won else streak[k] + 1
                last_fight[k] = today
                rate = (
                    rates[(min(streak[k], MAX_STREAK), age > OLD_AGE)]
                    if cut_and_match
                    else FLAT_EXIT_RATE
                )
                active[k] = rng.random() >= rate
    columns = ["fight_id", "fighter_id", "opponent_id", "age_at_fight", "opponent_age_at_fight"]
    return pd.DataFrame(rows, columns=[*columns, "result", "event_date"])
