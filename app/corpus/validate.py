from __future__ import annotations

from collections import Counter
from typing import Any

from app.corpus.store import CorpusStore
from app.stats.validation import classification_metrics, stratified_sample


def period_prefix(value: Any) -> str:
    if value is None or value == "":
        return ""
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:7]
    return str(value)[:7]


def resolve_model_version(
    store: CorpusStore,
    publication_ids: list[str],
    requested: str | None = None,
) -> str | None:
    if requested:
        return requested
    if not publication_ids or not hasattr(store, "list_latest_nlp_annotations"):
        return None
    latest = store.list_latest_nlp_annotations(publication_ids)
    counts = Counter(str(item.get("model_version") or "") for item in latest if item.get("model_version"))
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def build_validation_sample(
    store: CorpusStore,
    *,
    region_id: str,
    sample_size: int = 400,
    model_version: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> dict[str, Any]:
    rows = store.list_publications(region_id, date_from=date_from, date_to=date_to)
    publication_ids = [row["publication_id"] for row in rows]
    resolved = resolve_model_version(store, publication_ids, model_version)
    if resolved:
        annotations = {
            item["publication_id"]: item
            for item in store.list_nlp_annotations(publication_ids, resolved)
        }
    elif hasattr(store, "list_latest_nlp_annotations"):
        annotations = {
            item["publication_id"]: item
            for item in store.list_latest_nlp_annotations(publication_ids)
        }
        resolved = resolve_model_version(store, publication_ids, None)
    else:
        annotations = {}
    prepared = []
    for row in rows:
        ann = annotations.get(row["publication_id"]) or {}
        prepared.append(
            {
                "publication_id": row["publication_id"],
                "evidence_id": row["publication_id"],
                "period": period_prefix(row.get("published_at")),
                "rubric": ann.get("rubric") or row.get("rubric_source") or "Не указана",
                "title": row.get("title") or "",
                "text": row.get("cleaned_text") or row.get("title") or "",
                "general_sentiment": ann.get("general_sentiment"),
                "model_version": ann.get("model_version") or resolved,
            }
        )
    sample = stratified_sample(prepared, sample_size=sample_size)
    return {
        "region_id": region_id,
        "model_version": resolved,
        "publications": len(rows),
        "annotated": len(annotations),
        "sample_size": len(sample),
        "sample": sample,
    }


def compare_stage_labels(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [str(item.get("stage1") or "") for item in pairs]
    y_pred = [str(item.get("stage2") or "") for item in pairs]
    metrics = classification_metrics(y_true, y_pred) if pairs else {
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "weighted_f1": 0.0,
        "cohens_kappa": 0.0,
        "n": 0,
    }
    return metrics
