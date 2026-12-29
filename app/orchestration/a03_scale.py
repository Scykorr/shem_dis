from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher
from typing import Any

from app.stats.validation import stratified_sample

# Relative length/content threshold for story reprint equivalence (FR-25 / C43).
STORY_EQUIVALENCE_THRESHOLD = 0.82


def story_key(item: dict[str, Any]) -> str:
    story = str(item.get("origin_group") or item.get("story_id") or "").strip()
    if story:
        return story
    return f"standalone:{item.get('evidence_id')}"


def choose_representative(items: list[dict[str, Any]]) -> dict[str, Any]:
    def sort_key(item: dict[str, Any]) -> tuple:
        text = str(item.get("excerpt_or_value") or "")
        return (-len(text), str(item.get("period") or ""), str(item.get("evidence_id") or ""))

    return sorted(items, key=sort_key)[0]


def dedupe_stories(evidence: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in evidence:
        groups.setdefault(story_key(item), []).append(item)
    representatives = []
    members: dict[str, list[str]] = {}
    for key, items in groups.items():
        chosen = choose_representative(items)
        representatives.append(chosen)
        members[chosen["evidence_id"]] = [item["evidence_id"] for item in items]
    representatives.sort(key=lambda item: str(item.get("evidence_id")))
    return representatives, members


def select_targeted_evidence(
    evidence: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    *,
    peak_periods: set[str] | None = None,
    sample_size: int = 400,
) -> list[dict[str, Any]]:
    peak_periods = peak_periods or set()
    selected: dict[str, dict[str, Any]] = {}
    remainder = []
    for item in evidence:
        ann = annotations.get(item["evidence_id"]) or {}
        period = str(item.get("period") or "")
        if ann.get("mentions_target") or period in peak_periods:
            selected[item["evidence_id"]] = item
        else:
            remainder.append(
                {
                    **item,
                    "rubric": ann.get("rubric") or "Не указана",
                    "period": period,
                }
            )
    for item in stratified_sample(remainder, sample_size=sample_size):
        selected[item["evidence_id"]] = item
    return [selected[key] for key in sorted(selected)]


def _normalize_text(value: Any) -> str:
    text = str(value or "").lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\sа-яa-z0-9]+", " ", text, flags=re.IGNORECASE)
    return text.strip()


def texts_equivalent(
    left: Any,
    right: Any,
    *,
    threshold: float = STORY_EQUIVALENCE_THRESHOLD,
) -> bool:
    a = _normalize_text(left)
    b = _normalize_text(right)
    if not a and not b:
        return True
    if not a or not b:
        return False
    if a == b:
        return True
    # Cheap containment guard for truncated reprints of the same story.
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= 40 and shorter in longer:
        return True
    return SequenceMatcher(None, a, b).ratio() >= threshold


def make_propagation_audit_id(canonical_publication_id: str, evidence_id: str) -> str:
    digest = hashlib.sha1(f"{canonical_publication_id}|{evidence_id}".encode("utf-8")).hexdigest()[:12]
    return f"AUD-{digest}"


def propagate_story_coding(
    coding: list[dict[str, Any]],
    members: dict[str, list[str]],
    evidence_by_id: dict[str, dict[str, Any]],
    *,
    equivalence_threshold: float = STORY_EQUIVALENCE_THRESHOLD,
) -> list[dict[str, Any]]:
    by_id = {row.get("evidence_id"): dict(row) for row in coding if row.get("evidence_id")}
    out = []
    seen = set()
    deferred_direct: list[dict[str, Any]] = []
    for representative_id, member_ids in members.items():
        source = by_id.get(representative_id)
        if not source:
            continue
        representative = evidence_by_id.get(representative_id) or {}
        rep_text = representative.get("excerpt_or_value") or source.get("excerpt_or_value")
        for evidence_id in member_ids:
            member = evidence_by_id.get(evidence_id) or {}
            is_member = evidence_id != representative_id
            if is_member and not texts_equivalent(
                rep_text,
                member.get("excerpt_or_value"),
                threshold=equivalence_threshold,
            ):
                deferred_direct.append(
                    {
                        "evidence_id": evidence_id,
                        "origin_group": member.get("origin_group") or source.get("origin_group"),
                        "theme": source.get("theme") or "требует прямого кодирования",
                        "rubric": source.get("rubric"),
                        "primary_rubric": source.get("primary_rubric"),
                        "target": source.get("target") or "не указан",
                        "tone": "NOT_CODED",
                        "locator": member.get("locator") or source.get("locator"),
                        "rationale": (
                            "Текст существенно отличается от представителя сюжета "
                            f"{representative_id}; слепое распространение coding запрещено (C43)."
                        ),
                        "propagated_from_story": False,
                        "canonical_publication_id": representative_id,
                        "audit_id": make_propagation_audit_id(representative_id, evidence_id),
                        "requires_direct_coding": True,
                        "propagation_skipped_reason": "text_not_equivalent",
                    }
                )
                seen.add(evidence_id)
                continue

            item = dict(source)
            item["evidence_id"] = evidence_id
            item["origin_group"] = member.get("origin_group") or source.get("origin_group")
            # Each duplicate publication keeps its own locator; semantics come from the representative.
            if member.get("locator") is not None and str(member.get("locator")).strip() != "":
                item["locator"] = member.get("locator")
            item["canonical_publication_id"] = representative_id
            item["audit_id"] = make_propagation_audit_id(representative_id, evidence_id)
            item["propagated_from_story"] = is_member
            item["story_representative_id"] = representative_id
            if is_member:
                item["rationale"] = (
                    str(source.get("rationale") or "")
                    + " Кодирование перенесено с представителя сюжета "
                    + representative_id
                    + "."
                ).strip()
            out.append(item)
            seen.add(evidence_id)
    for evidence_id, row in by_id.items():
        if evidence_id not in seen:
            item = dict(row)
            item.setdefault("canonical_publication_id", evidence_id)
            item.setdefault("audit_id", make_propagation_audit_id(evidence_id, evidence_id))
            item.setdefault("propagated_from_story", False)
            out.append(item)
    out.extend(deferred_direct)
    return out
