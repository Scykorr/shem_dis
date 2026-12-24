from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sqlite_schema_sql() -> str:
    return (ROOT / "schema_sqlite.sql").read_text(encoding="utf-8")


def postgres_schema_sql() -> str:
    return (ROOT / "schema_postgres.sql").read_text(encoding="utf-8")


def postgres_region_partition_sql(region_id: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in region_id.lower())
    return (
        f"CREATE TABLE IF NOT EXISTS corpus_publications_{safe} "
        f"PARTITION OF corpus_publications FOR VALUES IN ('{region_id}') "
        f"PARTITION BY RANGE (published_month);"
    )


def postgres_month_partition_sql(region_id: str, month: str) -> str:
    safe_region = "".join(ch if ch.isalnum() else "_" for ch in region_id.lower())
    safe_month = month.replace("-", "_")[:7]
    start = f"{month[:7]}-01"
    year, mon = int(month[:4]), int(month[5:7])
    if mon == 12:
        end = f"{year + 1}-01-01"
    else:
        end = f"{year}-{mon + 1:02d}-01"
    return (
        f"CREATE TABLE IF NOT EXISTS corpus_publications_{safe_region}_{safe_month} "
        f"PARTITION OF corpus_publications_{safe_region} "
        f"FOR VALUES FROM ('{start}') TO ('{end}');"
    )


def postgres_slice_query() -> str:
    return (
        "SELECT publication_id, region_id, story_id, source, channel, published_at, "
        "title, cleaned_text, url, rubric_source, metadata "
        "FROM corpus_publications "
        "WHERE region_id = %s AND published_at >= %s AND published_at < %s "
        "ORDER BY published_at, publication_id"
    )
