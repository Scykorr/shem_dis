from __future__ import annotations

from typing import Any

from app.corpus.store import CorpusStore
from app.ids import new_id, utcnow
from app.nlp.backends import NlpBackend, build_backend


def target_keywords_from_passport(passport: dict[str, Any] | None) -> list[str]:
    passport = passport or {}
    question = str(passport.get("question") or "")
    seeds = ["губернатор", "правительство", "администрац", "власт"]
    for token in question.replace(",", " ").split():
        cleaned = token.strip(" .;:").lower()
        if len(cleaned) >= 5:
            seeds.append(cleaned)
    # preserve order, drop duplicates
    seen: set[str] = set()
    out: list[str] = []
    for item in seeds:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def preprocess_region(
    store: CorpusStore,
    *,
    region_id: str,
    backend: NlpBackend | None = None,
    backend_kind: str = "rule",
    target_keywords: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    backend = backend or build_backend(backend_kind)
    keywords = target_keywords or ["губернатор", "правительство"]
    rows = store.list_publications(region_id, date_from=date_from, date_to=date_to)
    processed = 0
    for start in range(0, len(rows), batch_size):
        for row in rows[start : start + batch_size]:
            annotation = backend.annotate(row.get("cleaned_text") or row.get("title") or "", target_keywords=keywords)
            store.save_nlp_annotation(
                {
                    "annotation_id": new_id("NLP"),
                    "publication_id": row["publication_id"],
                    "region_id": region_id,
                    "model_version": annotation["model_version"],
                    "rubric": annotation.get("rubric") or row.get("rubric_source"),
                    "rubric_confidence": annotation.get("rubric_confidence"),
                    "general_sentiment": annotation.get("general_sentiment"),
                    "sentiment_confidence": annotation.get("sentiment_confidence"),
                    "mentions_target": annotation.get("mentions_target"),
                    "target_entities": annotation.get("target_entities") or [],
                    "processed_at": utcnow(),
                }
            )
            processed += 1
    return {
        "region_id": region_id,
        "processed": processed,
        "model_version": backend.model_version,
        "coverage_pct": 100.0 if rows else 0.0,
    }
