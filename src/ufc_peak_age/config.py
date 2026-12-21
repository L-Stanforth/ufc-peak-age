"""Database configuration read from environment variables (see .env.example)."""

import os
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

# Load .env once at import. get_db_url() only reads os.environ, so callers
# (and tests) control the values through the environment.
load_dotenv()

REQUIRED_VARS = (
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
)


def get_db_url() -> str:
    """Build a ``postgresql+psycopg://`` URL from the POSTGRES_* variables.

    Raises:
        RuntimeError: if any required variable is missing or empty (all are listed).
    """
    missing = [name for name in REQUIRED_VARS if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
    user = quote_plus(os.environ["POSTGRES_USER"])
    password = quote_plus(os.environ["POSTGRES_PASSWORD"])
    host = os.environ["POSTGRES_HOST"]
    port = os.environ["POSTGRES_PORT"]
    database = os.environ["POSTGRES_DB"]
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{database}"


def get_engine() -> Engine:
    """Return a SQLAlchemy engine for the project database."""
    return create_engine(get_db_url())
