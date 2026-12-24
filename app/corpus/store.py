from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Protocol

from app.corpus.ddl import postgres_schema_sql, sqlite_schema_sql
from app.ids import utcnow


class CorpusStore(Protocol):
    def init_schema(self) -> None: ...
    def upsert_region(self, region_id: str, name: str) -> None: ...
    def insert_publication(self, row: dict[str, Any]) -> bool: ...
    def list_publications(
        self,
        region_id: str,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]: ...
    def save_nlp_annotation(self, row: dict[str, Any]) -> None: ...
    def list_nlp_annotations(self, publication_ids: list[str], model_version: str) -> list[dict[str, Any]]: ...
    def save_a03_coding(self, row: dict[str, Any]) -> None: ...


class SqliteCorpusStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(sqlite_schema_sql())

    def upsert_region(self, region_id: str, name: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO corpus_regions(region_id, name, created_at) VALUES (?, ?, ?)",
                (region_id, name, utcnow()),
            )

    def insert_publication(self, row: dict[str, Any]) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO corpus_publications(
                    publication_id, region_id, story_id, source, channel, published_at, published_month,
                    title, raw_text, cleaned_text, url, rubric_source, dedupe_key, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["publication_id"],
                    row["region_id"],
                    row.get("story_id"),
                    row.get("source"),
                    row.get("channel"),
                    row.get("published_at"),
                    row.get("published_month"),
                    row.get("title"),
                    row.get("raw_text"),
                    row.get("cleaned_text"),
                    row.get("url"),
                    row.get("rubric_source"),
                    row["dedupe_key"],
                    json.dumps(row.get("metadata") or {}, ensure_ascii=False),
                    utcnow(),
                ),
            )
            return cur.rowcount > 0

    def list_publications(
        self,
        region_id: str,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM corpus_publications WHERE region_id = ?"
        params: list[Any] = [region_id]
        if date_from:
            sql += " AND published_at >= ?"
            params.append(date_from)
        if date_to:
            sql += " AND published_at < ?"
            params.append(date_to)
        sql += " ORDER BY published_at, publication_id"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            result.append(item)
        return result

    def save_nlp_annotation(self, row: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO corpus_nlp_annotations(
                    annotation_id, publication_id, model_version, rubric, rubric_confidence,
                    general_sentiment, sentiment_confidence, mentions_target, target_entities_json, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["annotation_id"],
                    row["publication_id"],
                    row["model_version"],
                    row.get("rubric"),
                    row.get("rubric_confidence"),
                    row.get("general_sentiment"),
                    row.get("sentiment_confidence"),
                    1 if row.get("mentions_target") else 0,
                    json.dumps(row.get("target_entities") or [], ensure_ascii=False),
                    row.get("processed_at") or utcnow(),
                ),
            )

    def list_nlp_annotations(self, publication_ids: list[str], model_version: str) -> list[dict[str, Any]]:
        if not publication_ids:
            return []
        placeholders = ",".join("?" for _ in publication_ids)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM corpus_nlp_annotations WHERE model_version = ? AND publication_id IN ({placeholders})",
                [model_version, *publication_ids],
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["mentions_target"] = bool(item["mentions_target"])
            item["target_entities"] = json.loads(item.pop("target_entities_json") or "[]")
            result.append(item)
        return result

    def save_a03_coding(self, row: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO corpus_a03_coding(
                    coding_id, publication_id, run_id, target_tone, theme, rationale,
                    story_representative_id, propagated_from_story, model_version, coded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["coding_id"],
                    row["publication_id"],
                    row.get("run_id"),
                    row.get("target_tone"),
                    row.get("theme"),
                    row.get("rationale"),
                    row.get("story_representative_id"),
                    1 if row.get("propagated_from_story") else 0,
                    row.get("model_version"),
                    row.get("coded_at") or utcnow(),
                ),
            )


class PostgresCorpusStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("Для PostgreSQL установите extra: pip install -e .[postgres]") from exc
        return psycopg.connect(self.dsn)

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(postgres_schema_sql())
            conn.commit()

    def upsert_region(self, region_id: str, name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO corpus_regions(region_id, name) VALUES (%s, %s) ON CONFLICT (region_id) DO NOTHING",
                (region_id, name),
            )
            conn.commit()

    def insert_publication(self, row: dict[str, Any]) -> bool:
        month = (row.get("published_month") or "1970-01")[:7] + "-01"
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO corpus_publications(
                    publication_id, region_id, story_id, source, channel, published_at, published_month,
                    title, raw_text, cleaned_text, url, rubric_source, dedupe_key, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (region_id, published_month, dedupe_key) DO NOTHING
                """,
                (
                    row["publication_id"],
                    row["region_id"],
                    row.get("story_id"),
                    row.get("source"),
                    row.get("channel"),
                    row.get("published_at"),
                    month,
                    row.get("title"),
                    row.get("raw_text"),
                    row.get("cleaned_text"),
                    row.get("url"),
                    row.get("rubric_source"),
                    row["dedupe_key"],
                    json.dumps(row.get("metadata") or {}, ensure_ascii=False),
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_publications(
        self,
        region_id: str,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM corpus_publications WHERE region_id = %s"
        params: list[Any] = [region_id]
        if date_from:
            sql += " AND published_at >= %s"
            params.append(date_from)
        if date_to:
            sql += " AND published_at < %s"
            params.append(date_to)
        sql += " ORDER BY published_at, publication_id"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            cols = [desc.name for desc in conn.execute(sql, params).description]
        # psycopg rows are tuples by default
        result = []
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            names = [item.name for item in cur.description]
            for row in cur.fetchall():
                item = dict(zip(names, row))
                if isinstance(item.get("metadata"), str):
                    item["metadata"] = json.loads(item["metadata"])
                result.append(item)
        return result

    def save_nlp_annotation(self, row: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO corpus_nlp_annotations(
                    annotation_id, publication_id, region_id, model_version, rubric, rubric_confidence,
                    general_sentiment, sentiment_confidence, mentions_target, target_entities, processed_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (publication_id, model_version) DO UPDATE SET
                    rubric = EXCLUDED.rubric,
                    general_sentiment = EXCLUDED.general_sentiment,
                    mentions_target = EXCLUDED.mentions_target,
                    processed_at = NOW()
                """,
                (
                    row["annotation_id"],
                    row["publication_id"],
                    row.get("region_id") or "",
                    row["model_version"],
                    row.get("rubric"),
                    row.get("rubric_confidence"),
                    row.get("general_sentiment"),
                    row.get("sentiment_confidence"),
                    bool(row.get("mentions_target")),
                    json.dumps(row.get("target_entities") or [], ensure_ascii=False),
                ),
            )
            conn.commit()

    def list_nlp_annotations(self, publication_ids: list[str], model_version: str) -> list[dict[str, Any]]:
        if not publication_ids:
            return []
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM corpus_nlp_annotations WHERE model_version = %s AND publication_id = ANY(%s)",
                (model_version, publication_ids),
            )
            names = [item.name for item in cur.description]
            result = []
            for row in cur.fetchall():
                item = dict(zip(names, row))
                item["target_entities"] = item.get("target_entities") or []
                result.append(item)
            return result

    def save_a03_coding(self, row: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO corpus_a03_coding(
                    coding_id, publication_id, region_id, run_id, target_tone, theme, rationale,
                    story_representative_id, propagated_from_story, model_version
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    row["coding_id"],
                    row["publication_id"],
                    row.get("region_id") or "",
                    row.get("run_id"),
                    row.get("target_tone"),
                    row.get("theme"),
                    row.get("rationale"),
                    row.get("story_representative_id"),
                    bool(row.get("propagated_from_story")),
                    row.get("model_version"),
                ),
            )
            conn.commit()


def open_corpus_store(*, sqlite_path: Path | None = None, database_url: str | None = None) -> SqliteCorpusStore | PostgresCorpusStore:
    dsn = database_url or os.environ.get("DATABASE_URL") or os.environ.get("MAHD_DATABASE_URL")
    if dsn and dsn.startswith("postgres"):
        store = PostgresCorpusStore(dsn)
        store.init_schema()
        return store
    path = sqlite_path or Path(os.environ.get("MAHD_CORPUS_SQLITE", "data/corpus.sqlite"))
    return SqliteCorpusStore(path)
