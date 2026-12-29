from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.corpus.store import CorpusStore
from app.data.excel import read_xlsx_with_hyperlinks
from app.data.locale import parse_date
from app.data.media import enrich_media_payload
from app.hashing import sha256_text
from app.ids import new_id

TITLE_KEYS = ("title", "Заголовок", "Заголовок публикации", "text", "Текст", "Текст публикации")
TEXT_KEYS = ("text", "Текст", "Текст публикации", "Полный текст", "content")
URL_KEYS = ("url", "Ссылка", "URL", "Гиперссылка")


def _cell(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return ""


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def dedupe_key(title: str, published_at: str) -> str:
    norm_title = _clean_text(title).lower()
    return sha256_text(f"{norm_title}|{published_at or ''}")


def iter_table_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        tables = read_xlsx_with_hyperlinks(path)
        rows: list[dict[str, Any]] = []
        for sheet_rows in tables.values():
            rows.extend(sheet_rows.to_dict(orient="records"))
        return rows
    if suffix == ".csv":
        import pandas as pd

        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig").to_dict(orient="records")
    raise ValueError(f"Формат {suffix} не поддерживается для корпуса")


def normalize_oko_row(raw: dict[str, Any], *, region_id: str, source_file: str) -> dict[str, Any] | None:
    payload = {str(k): v for k, v in raw.items()}
    enriched = enrich_media_payload(payload)
    text = _cell(payload, TEXT_KEYS) or _cell(payload, TITLE_KEYS)
    title = _cell(payload, TITLE_KEYS) or text[:180]
    if not title and not text:
        return None
    published = parse_date(enriched.get("date") or enriched.get("period") or "") or str(enriched.get("date") or "")
    month = (published or "1970-01")[:7]
    url = _cell(payload, URL_KEYS)
    return {
        "publication_id": new_id("PUB"),
        "region_id": region_id,
        "story_id": enriched.get("story_id") or enriched.get("origin_group"),
        "source": enriched.get("media_source"),
        "channel": enriched.get("channel"),
        "published_at": published or None,
        "published_month": month,
        "title": title,
        "raw_text": text,
        "cleaned_text": _clean_text(text),
        "url": url or None,
        "rubric_source": enriched.get("rubric"),
        "dedupe_key": dedupe_key(title, published or ""),
        "metadata": {
            "source_file": source_file,
            "source_tonality": enriched.get("source_tonality"),
            "event_type": enriched.get("event_type"),
            "duplicate_count": enriched.get("duplicate_count"),
        },
    }


def ingest_path(
    store: CorpusStore,
    path: Path,
    *,
    region_id: str,
    region_name: str | None = None,
) -> dict[str, int]:
    path = Path(path)
    files = sorted([path] if path.is_file() else [p for p in path.rglob("*") if p.suffix.lower() in {".xlsx", ".csv"}])
    store.upsert_region(region_id, region_name or region_id)
    inserted = 0
    duplicates = 0
    skipped = 0
    for file_path in files:
        for raw in iter_table_rows(file_path):
            row = normalize_oko_row(raw, region_id=region_id, source_file=file_path.name)
            if row is None:
                skipped += 1
                continue
            if store.insert_publication(row):
                inserted += 1
            else:
                duplicates += 1
    return {"files": len(files), "inserted": inserted, "duplicates": duplicates, "skipped": skipped}
