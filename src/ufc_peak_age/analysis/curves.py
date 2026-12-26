"""Curve helpers: peak location and fighter-level resampling."""

import numpy as np
import pandas as pd


def peak_from_curve(ages: np.ndarray, values: np.ndarray) -> float:
    """Return the age at which ``values`` peaks on a grid.

    Takes the grid argmax, then refines it with the vertex of a parabola through the
    max point and its two neighbours. At a grid edge (or if the three points are
    collinear or form a trough) the grid age itself is returned.
    """
    ages = np.asarray(ages, dtype=float)
    values = np.asarray(values, dtype=float)
    i = int(np.nanargmax(values))
    if i == 0 or i == len(ages) - 1:
        return float(ages[i])
    a, b, c = np.polyfit(ages[i - 1 : i + 2], values[i - 1 : i + 2], 2)
    if a >= 0:
        return float(ages[i])
    vertex = -b / (2 * a)
    # Guard against numerical oddities: the vertex must lie between the neighbours.
    if not ages[i - 1] <= vertex <= ages[i + 1]:
        return float(ages[i])
    return float(vertex)


def resample_fighters(
    df: pd.DataFrame, rng: np.random.Generator, id_col: str = "fighter_id"
) -> pd.DataFrame:
    """Draw as many fighters as ``df`` holds, with replacement, and stack all their rows.

    Fighters are resampled, not fights, because one fighter's fights are not independent.
    A fighter drawn twice contributes every row twice.
    """
    rows_of = df.groupby(id_col, sort=True).indices
    ids = np.array(list(rows_of))
    drawn = rng.choice(ids, size=len(ids), replace=True)
    return df.iloc[np.concatenate([rows_of[k] for k in drawn])].reset_index(drop=True)


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Return the central percentile interval of ``samples`` at ``level``."""
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)
