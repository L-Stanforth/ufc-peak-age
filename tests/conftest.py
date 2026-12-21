"""Shared pytest fixtures."""

from collections.abc import Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from ufc_peak_age.config import get_engine


@pytest.fixture(scope="session")
def engine() -> Iterator[Engine]:
    """Yield a SQLAlchemy engine, skipping the test if Postgres is unreachable."""
    try:
        eng = get_engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Postgres not reachable; run docker compose up -d")
    yield eng
    eng.dispose()
