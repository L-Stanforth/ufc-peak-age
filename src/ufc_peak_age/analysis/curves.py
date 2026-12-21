"""Curve helpers: peak location and fighter-level bootstrap."""

from collections.abc import Callable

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


def bootstrap_by_fighter(
    df: pd.DataFrame,
    fit_peak: Callable[[pd.DataFrame], float],
    n_boot: int = 200,
    seed: int = 42,
    id_col: str = "fighter_id",
) -> np.ndarray:
    """Bootstrap a peak estimate by resampling fighters (not fights).

    Each replicate draws fighter ids with replacement and stacks all rows of each
    drawn id (a repeated id contributes its rows repeatedly), then calls ``fit_peak``.
    Returns the array of ``n_boot`` peaks.
    """
    rng = np.random.default_rng(seed)
    groups = {key: g for key, g in df.groupby(id_col, sort=True)}
    ids = np.array(list(groups))
    peaks = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.choice(ids, size=len(ids), replace=True)
        sample = pd.concat([groups[k] for k in drawn], ignore_index=True)
        peaks[b] = fit_peak(sample)
    return peaks


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Return the central percentile interval of ``samples`` at ``level``."""
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)
