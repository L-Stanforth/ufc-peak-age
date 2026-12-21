"""Bronze ingestion: download the source CSVs and truncate-and-load them into ``raw``.

Source: https://github.com/Greco1899/scrape_ufc_stats (CSV files only; ufcstats.com is
never contacted). Every column lands as TEXT so parsing decisions live in dbt (silver).
"""

import csv
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.types import DateTime, Text

from ufc_peak_age.config import get_engine

logger = logging.getLogger(__name__)

REPO_URL = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats"
# Pinned upstream commit (the 2026-12-13 data refresh) so every run sees the same data and
# the published results can be reproduced. Set UFC_DATA_REF=main for the latest refresh.
DEFAULT_DATA_REF = "32a944381ee622963a979cc40fa6a9c12d401f4e"
USER_AGENT = "ufc-peak-age-pipeline/0.1"
TIMEOUT_SECONDS = 60
# Resolved from the repo root (src/ufc_peak_age/ingest.py -> parents[2]), not the current folder.
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

SOURCE_FILES: dict[str, list[str]] = {
    "ufc_event_details": ["EVENT", "URL", "DATE", "LOCATION"],
    "ufc_fight_results": [
        "EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD", "ROUND", "TIME",
        "TIME FORMAT", "REFEREE", "DETAILS", "URL",
    ],
    "ufc_fight_stats": [
        "EVENT", "BOUT", "ROUND", "FIGHTER", "KD", "SIG.STR.", "SIG.STR. %",
        "TOTAL STR.", "TD", "TD %", "SUB.ATT", "REV.", "CTRL", "HEAD", "BODY",
        "LEG", "DISTANCE", "CLINCH", "GROUND",
    ],
    "ufc_fight_details": ["EVENT", "BOUT", "URL"],
    "ufc_fighter_details": ["FIRST", "LAST", "NICKNAME", "URL"],
    "ufc_fighter_tott": ["FIGHTER", "HEIGHT", "WEIGHT", "REACH", "STANCE", "DOB", "URL"],
}  # fmt: skip


def normalise_column(name: str) -> str:
    """Return a lowercase snake_case column name (``%`` becomes ``pct``)."""
    out = name.lower().replace("%", " pct ")
    out = re.sub(r"[^a-z0-9]+", "_", out)
    return out.strip("_")


def source_url(stem: str, ref: str | None = None) -> str:
    """Return the raw GitHub URL of ``<stem>.csv`` at ``ref``.

    ``ref`` defaults to the ``UFC_DATA_REF`` environment variable, then to the pinned
    ``DEFAULT_DATA_REF`` commit. Raises ``ValueError`` for a ref with unsafe characters.
    """
    ref = ref or os.environ.get("UFC_DATA_REF") or DEFAULT_DATA_REF
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", ref):
        raise ValueError(f"Unsafe data ref: {ref!r}")
    return f"{REPO_URL}/{ref}/{stem}.csv"


def download_csv(stem: str, dest_dir: Path, session: requests.Session) -> Path:
    """Download ``<stem>.csv`` atomically.

    Bytes go to ``<stem>.csv.part`` and are renamed only after the full body arrives,
    so a dropped connection never leaves a partial ``.csv`` that could be loaded.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / f"{stem}.csv"
    part = dest_dir / f"{stem}.csv.part"
    url = source_url(stem)
    logger.info("Downloading %s", url)
    try:
        response = session.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=TIMEOUT_SECONDS,
            stream=True,
        )
        try:
            if response.status_code != 200:
                raise RuntimeError(f"Unexpected status {response.status_code} for {url}")
            with part.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=65536):
                    handle.write(chunk)
        finally:
            response.close()
        part.replace(final)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return final


def validate_header(path: Path, expected: list[str]) -> None:
    """Raise ``ValueError`` if the CSV header differs from ``expected`` (order ignored)."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        actual = next(csv.reader(handle), [])
    missing = [c for c in expected if c not in actual]
    unexpected = [c for c in actual if c not in expected]
    if missing or unexpected:
        raise ValueError(
            f"{path.name}: header changed. Missing: {missing}. Unexpected: {unexpected}."
        )


def load_csv_to_raw(engine: Engine, path: Path, table: str) -> int:
    """Replace ``raw.<table>`` with the CSV contents (all TEXT) in one transaction.

    Truncate-and-load keeps reruns idempotent. Returns the number of rows loaded.
    """
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
        raise ValueError(f"Unsafe table name: {table!r}")
    # dtype=str and keep_default_na=False keep '--' and blanks as literal text.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame.columns = [normalise_column(c) for c in frame.columns]
    frame["_loaded_at"] = datetime.now(UTC)
    frame["_source_file"] = path.name
    dtypes = {col: Text() for col in frame.columns}
    dtypes["_loaded_at"] = DateTime(timezone=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS raw"))
        conn.execute(text(f"DROP TABLE IF EXISTS raw.{table}"))
        frame.to_sql(table, conn, schema="raw", if_exists="fail", index=False, dtype=dtypes)
    return len(frame)


def main() -> None:
    """Download, validate and load all source files, logging row counts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = get_engine()
    counts: dict[str, int] = {}
    with requests.Session() as session:
        paths = {stem: download_csv(stem, RAW_DIR, session) for stem in SOURCE_FILES}
    # Validate everything before touching the database.
    for stem, header in SOURCE_FILES.items():
        validate_header(paths[stem], header)
    for stem, path in paths.items():
        counts[stem] = load_csv_to_raw(engine, path, stem)
        logger.info("Loaded raw.%s: %d rows", stem, counts[stem])
    engine.dispose()


if __name__ == "__main__":
    main()
