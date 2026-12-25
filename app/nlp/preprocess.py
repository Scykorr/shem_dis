from __future__ import annotations

from typing import Any

from app.corpus.store import CorpusStore
from app.ids import new_id, utcnow
from app.nlp.backends import NlpBackend, build_backend
from app.nlp.rubrics import EMPTY_RUBRIC


def target_keywords_from_passport(passport: dict[str, Any] | None) -> list[str]:
    passport = passport or {}
    question = str(passport.get("question") or "")
    seeds = ["губернатор", "правительство", "администрац", "власт"]
    for token in question.replace(",", " ").split():
        cleaned = token.strip(" .;:").lower()
        if len(cleaned) >= 5:
            seeds.append(cleaned)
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
    force: bool = False,
) -> dict[str, Any]:
    backend = backend or build_backend(backend_kind)
    keywords = target_keywords or ["губернатор", "правительство"]
    rows = store.list_publications(region_id, date_from=date_from, date_to=date_to)
    existing = {
        item["publication_id"]
        for item in store.list_nlp_annotations([row["publication_id"] for row in rows], backend.model_version)
    }
    pending = rows if force else [row for row in rows if row["publication_id"] not in existing]
    processed = 0
    skipped = len(rows) - len(pending)
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        texts = [row.get("cleaned_text") or row.get("title") or "" for row in batch]
        titles = [row.get("title") or "" for row in batch]
        if hasattr(backend, "predict_batch"):
            annotations = backend.predict_batch(texts, target_keywords=keywords, titles=titles)
        else:
            annotations = [
                backend.annotate(text, target_keywords=keywords, title=title)
                for text, title in zip(texts, titles)
            ]
        payload = []
        for row, annotation in zip(batch, annotations):
            rubric = annotation.get("rubric") or EMPTY_RUBRIC
            payload.append(
                {
                    "annotation_id": new_id("NLP"),
                    "publication_id": row["publication_id"],
                    "region_id": region_id,
                    "model_version": annotation["model_version"],
                    "rubric": rubric,
                    "rubric_confidence": annotation.get("rubric_confidence"),
                    "general_sentiment": annotation.get("general_sentiment"),
                    "sentiment_confidence": annotation.get("sentiment_confidence"),
                    "mentions_target": annotation.get("mentions_target"),
                    "target_entities": annotation.get("target_entities") or [],
                    "processed_at": utcnow(),
                }
            )
        if hasattr(store, "save_nlp_annotations_batch"):
            processed += store.save_nlp_annotations_batch(payload)
        else:
            for item in payload:
                store.save_nlp_annotation(item)
                processed += 1
    return {
        "region_id": region_id,
        "processed": processed,
        "skipped": skipped,
        "force": force,
        "model_version": backend.model_version,
        "coverage_pct": 100.0 if rows else 0.0,
        "source_rubric_preserved": True,
    }
