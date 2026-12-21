"""Tests for the bronze ingestion code."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from ufc_peak_age.ingest import (
    DEFAULT_DATA_REF,
    REPO_URL,
    download_csv,
    load_csv_to_raw,
    normalise_column,
    source_url,
    validate_header,
)


def test_normalise_column() -> None:
    assert normalise_column("SIG.STR. %") == "sig_str_pct"
    assert normalise_column("TIME FORMAT") == "time_format"
    assert normalise_column("SUB.ATT") == "sub_att"


def test_validate_header_rejects_changed_columns(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("EVENT,URL,DATE\na,b,c\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LOCATION"):
        validate_header(path, ["EVENT", "URL", "DATE", "LOCATION"])


def test_validate_header_rejects_extra_columns(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("EVENT,URL,NEW\na,b,c\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NEW"):
        validate_header(path, ["EVENT", "URL"])


def test_download_failure_leaves_no_csv(tmp_path: Path) -> None:
    response = MagicMock()
    response.status_code = 200
    response.iter_content.side_effect = ConnectionError("dropped")
    session = MagicMock()
    session.get.return_value = response
    with pytest.raises(ConnectionError):
        download_csv("ufc_event_details", tmp_path, session)
    assert not (tmp_path / "ufc_event_details.csv").exists()
    assert not list(tmp_path.glob("*.part"))


def test_download_success_renames_part(tmp_path: Path) -> None:
    response = MagicMock()
    response.status_code = 200
    response.iter_content.return_value = [b"A,B\n", b"1,2\n"]
    session = MagicMock()
    session.get.return_value = response
    path = download_csv("ufc_event_details", tmp_path, session)
    assert path == tmp_path / "ufc_event_details.csv"
    assert path.read_bytes() == b"A,B\n1,2\n"
    assert session.get.call_args.kwargs["timeout"] == 60


def test_download_non_200_raises(tmp_path: Path) -> None:
    response = MagicMock()
    response.status_code = 404
    response.raise_for_status.side_effect = RuntimeError("404")
    session = MagicMock()
    session.get.return_value = response
    with pytest.raises(RuntimeError):
        download_csv("ufc_event_details", tmp_path, session)
    assert not (tmp_path / "ufc_event_details.csv").exists()


@pytest.mark.integration
def test_load_is_idempotent(engine: Engine, tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_text("EVENT,SIG.STR. %\na,--\nb,50%\nc,\n", encoding="utf-8")
    table = "test_idempotent_load"
    try:
        assert load_csv_to_raw(engine, path, table) == 3
        assert load_csv_to_raw(engine, path, table) == 3
        with engine.connect() as conn:
            count = conn.execute(text(f"SELECT COUNT(*) FROM raw.{table}")).scalar_one()
            dash = conn.execute(
                text(f"SELECT sig_str_pct FROM raw.{table} WHERE event = 'a'")
            ).scalar_one()
        assert count == 3
        assert dash == "--"
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS raw.{table}"))


def test_source_url_defaults_to_pinned_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UFC_DATA_REF", raising=False)
    url = source_url("ufc_event_details")
    assert url == f"{REPO_URL}/{DEFAULT_DATA_REF}/ufc_event_details.csv"
    assert len(DEFAULT_DATA_REF) == 40


def test_source_url_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UFC_DATA_REF", "main")
    assert source_url("ufc_fight_stats") == f"{REPO_URL}/main/ufc_fight_stats.csv"


def test_source_url_rejects_unsafe_ref() -> None:
    with pytest.raises(ValueError, match="ref"):
        source_url("ufc_fight_stats", ref="main?x=1")
