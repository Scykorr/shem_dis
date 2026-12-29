from __future__ import annotations

from collections import Counter
from typing import Any

from app.corpus.store import CorpusStore
from app.nlp.rubrics import RUBRIC_NAMES, canonical_rubric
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


def _normalize_rubric_label(value: Any) -> str:
    name = canonical_rubric(value)
    if name:
        return name
    return str(value or "").strip()


def compare_stage_labels(
    pairs: list[dict[str, Any]],
    *,
    reference_kind: str = "llm_reference",
    allow_cross_construct_tone: bool = False,
) -> dict[str, Any]:
    """Compare same-construct labels only (C44).

    Stage 1 `general_sentiment` and A03 `target_tone` are different constructs.
    Cross-construct κ/F1 is never reported as a primary comparable metric.
    """
    tone_same: list[dict[str, Any]] = []
    tone_cross: list[dict[str, Any]] = []
    rubric_pairs: list[dict[str, Any]] = []
    legacy: list[dict[str, Any]] = []

    for item in pairs:
        construct_a = str(item.get("construct_a") or item.get("truth_construct") or "").strip()
        construct_b = str(item.get("construct_b") or item.get("pred_construct") or "").strip()
        has_explicit = bool(construct_a or construct_b)

        a03_tone = item.get("a03_tone") or item.get("stage2_tone") or item.get("target_tone") or item.get("tone")
        general = item.get("stage1_tone") or item.get("general_sentiment")
        legacy_stage1 = item.get("stage1")
        legacy_stage2 = item.get("stage2")

        if has_explicit:
            same = construct_a == construct_b and construct_a != ""
            row = {"truth": item.get("truth") or a03_tone, "pred": item.get("pred") or general}
            if same:
                tone_same.append(row)
            else:
                tone_cross.append(row)
        elif a03_tone is not None or general is not None:
            # Default pairing from corpus-validate is cross-construct diagnostic only.
            tone_cross.append({"truth": a03_tone, "pred": general})
        elif legacy_stage1 is not None or legacy_stage2 is not None:
            legacy.append(item)

        rubric_pairs.append(
            {
                "truth": _normalize_rubric_label(
                    item.get("a03_rubric") or item.get("rubric") or item.get("stage2_rubric")
                ),
                "pred": _normalize_rubric_label(
                    item.get("stage1_rubric") or item.get("stage1_rubric_name")
                ),
            }
        )

    rubric = _metrics_for(rubric_pairs, "truth", "pred")
    # Restrict rubric metrics labels to the canonical 14 names when present.
    if rubric.get("per_label"):
        rubric["labels"] = [name for name in RUBRIC_NAMES if name in (rubric.get("per_label") or {})]

    payload: dict[str, Any] = {
        "reference_kind": reference_kind,
        "reference_kind_note": (
            "llm_reference: A03 LLM coding is not an independent human expert"
            if reference_kind == "llm_reference"
            else "independent_expert"
        ),
        "rubric": rubric,
        "n": max(rubric["n"], len(pairs)),
        "construct_mismatch": False,
    }

    if tone_same:
        tone = _metrics_for(tone_same, "truth", "pred")
        payload["tone"] = tone
        payload["n"] = max(payload["n"], tone["n"])
        payload.update({key: tone[key] for key in ("accuracy", "macro_f1", "weighted_f1", "cohens_kappa") if key in tone})
    else:
        payload["tone"] = {
            "status": "NOT_COMPARABLE_CONSTRUCT",
            "construct_mismatch": True,
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
            "cohens_kappa": None,
            "confusion_matrix": {},
            "n": 0,
            "note": "general_sentiment (Stage 1) и target_tone (A03) — разные конструкты (C44).",
        }
        payload["construct_mismatch"] = True

    if tone_cross:
        diagnostic = _metrics_for(tone_cross, "truth", "pred")
        diagnostic["status"] = "NOT_COMPARABLE_CONSTRUCT"
        diagnostic["construct_mismatch"] = True
        diagnostic["note"] = (
            "Диагностическое пересечение general_sentiment vs target_tone; "
            "не использовать как κ/F1 одного конструкта (C44)."
        )
        payload["tone_cross_construct_diagnostic"] = diagnostic
        if allow_cross_construct_tone and not tone_same:
            # Optional explicit opt-in for callers that want the numbers labeled as mismatch.
            payload["tone_diagnostic_metrics"] = diagnostic

    if legacy and not tone_same and not tone_cross:
        # Legacy stage1/stage2 pairs without construct tags: treat as same-construct only if caller
        # already used identical semantics; otherwise mark mismatch and still return metrics under diagnostic.
        y_true = [str(item.get("stage2") or item.get("stage1") or "") for item in legacy]
        y_pred = [str(item.get("stage1") or item.get("stage2") or "") for item in legacy]
        # Preserve previous behavior for pure legacy tests that compared identical label spaces,
        # but flag that construct identity was not asserted.
        metrics = classification_metrics(
            [str(item.get("stage1") or "") for item in legacy],
            [str(item.get("stage2") or "") for item in legacy],
        ) if legacy else {"n": 0}
        payload["legacy_stage_pair"] = metrics
        payload["legacy_stage_pair"]["construct_assumed"] = "unspecified"
        payload.update({key: metrics[key] for key in ("accuracy", "macro_f1", "weighted_f1", "cohens_kappa") if key in metrics})
        payload["n"] = max(payload["n"], metrics.get("n") or 0)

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
                "a03_tone": row.get("tone") or row.get("target_tone"),
                "general_sentiment": stage1.get("general_sentiment"),
                "target_tone": row.get("tone") or row.get("target_tone"),
                "stage1_rubric": stage1.get("rubric"),
                "a03_rubric": row.get("rubric") or row.get("primary_rubric"),
                "theme": row.get("theme"),
                "truth_construct": "target_tone",
                "pred_construct": "general_sentiment",
                "construct_a": "target_tone",
                "construct_b": "general_sentiment",
                "reference_kind": "llm_reference",
            }
        )
    return pairs
