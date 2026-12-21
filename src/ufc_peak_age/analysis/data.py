"""Data loading for the notebooks (reads the ``marts`` schema only)."""

import pandas as pd
from sqlalchemy.engine import Engine


def load_fighter_fights(engine: Engine) -> pd.DataFrame:
    """Return every row of ``marts.fact_fighter_fight``.

    ``event_date`` is parsed to datetime; numeric columns are plain floats/ints.
    """
    df = pd.read_sql("SELECT * FROM marts.fact_fighter_fight", engine)
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df
