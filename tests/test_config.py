"""Tests for database configuration."""

import pytest

from ufc_peak_age.config import get_db_url

ENV_VARS = [
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
]


def test_get_db_url_builds_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """The URL is built from the five POSTGRES_* variables."""
    for name, value in zip(ENV_VARS, ["u", "p", "db", "localhost", "5432"], strict=True):
        monkeypatch.setenv(name, value)
    assert get_db_url() == "postgresql+psycopg://u:p@localhost:5432/db"


def test_get_db_url_escapes_password(monkeypatch: pytest.MonkeyPatch) -> None:
    """Special characters in the password are URL-escaped."""
    for name, value in zip(ENV_VARS, ["u", "p@ss/w:rd", "db", "localhost", "5432"], strict=True):
        monkeypatch.setenv(name, value)
    assert get_db_url() == "postgresql+psycopg://u:p%40ss%2Fw%3Ard@localhost:5432/db"


def test_get_db_url_missing_vars_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing variables raise a RuntimeError that names them."""
    for name, value in zip(ENV_VARS, ["u", "p", "db", "localhost", "5432"], strict=True):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("POSTGRES_PASSWORD")
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        get_db_url()
