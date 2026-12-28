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


def _metrics_for(pairs: list[dict[str, Any]], true_key: str, pred_key: str) -> dict[str, Any]:
    usable = [
        item
        for item in pairs
        if str(item.get(true_key) or "").strip() and str(item.get(pred_key) or "").strip()
    ]
    y_true = [str(item.get(true_key) or "") for item in usable]
    y_pred = [str(item.get(pred_key) or "") for item in usable]
    if not usable:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "cohens_kappa": 0.0,
            "confusion_matrix": {},
            "n": 0,
        }
    return classification_metrics(y_true, y_pred)


def compare_stage_labels(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    tone_pairs = []
    rubric_pairs = []
    legacy = []
    for item in pairs:
        if item.get("stage1") is not None or item.get("stage2") is not None:
            legacy.append(item)
        tone_pairs.append(
            {
                "truth": item.get("a03_tone") or item.get("stage2_tone") or item.get("tone"),
                "pred": item.get("stage1_tone") or item.get("general_sentiment") or item.get("stage1"),
            }
        )
        rubric_pairs.append(
            {
                "truth": item.get("a03_rubric") or item.get("rubric") or item.get("stage2_rubric"),
                "pred": item.get("stage1_rubric") or item.get("stage1_rubric_name"),
            }
        )
    tone = _metrics_for(tone_pairs, "truth", "pred")
    rubric = _metrics_for(rubric_pairs, "truth", "pred")
    payload: dict[str, Any] = {
        "tone": tone,
        "rubric": rubric,
        "n": max(tone["n"], rubric["n"], len(pairs)),
    }
    if legacy and tone["n"] == 0 and rubric["n"] == 0:
        y_true = [str(item.get("stage1") or "") for item in legacy]
        y_pred = [str(item.get("stage2") or "") for item in legacy]
        payload.update(classification_metrics(y_true, y_pred) if legacy else {"n": 0})
    elif tone["n"]:
        payload.update({key: tone[key] for key in ("accuracy", "macro_f1", "weighted_f1", "cohens_kappa")})
    return payload


def pair_validation_rows(
    sample: list[dict[str, Any]],
    coding: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(item.get("publication_id") or item.get("evidence_id") or ""): item for item in sample}
    pairs = []
    for row in coding:
        evidence_id = str(row.get("evidence_id") or "")
        locator = str(row.get("locator") or "")
        stage1 = by_id.get(locator) or by_id.get(evidence_id) or {}
        pairs.append(
            {
                "evidence_id": evidence_id,
                "stage1_tone": stage1.get("general_sentiment"),
                "a03_tone": row.get("tone"),
                "stage1_rubric": stage1.get("rubric"),
                "a03_rubric": row.get("rubric"),
                "theme": row.get("theme"),
            }
        )
    return pairs
