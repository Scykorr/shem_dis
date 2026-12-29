from __future__ import annotations

from typing import Any

from app.stats.validation import stratified_sample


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


def propagate_story_coding(
    coding: list[dict[str, Any]],
    members: dict[str, list[str]],
    evidence_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {row.get("evidence_id"): dict(row) for row in coding if row.get("evidence_id")}
    out = []
    seen = set()
    for representative_id, member_ids in members.items():
        source = by_id.get(representative_id)
        if not source:
            continue
        for evidence_id in member_ids:
            item = dict(source)
            member = evidence_by_id.get(evidence_id) or {}
            item["evidence_id"] = evidence_id
            item["origin_group"] = member.get("origin_group") or source.get("origin_group")
            # Each duplicate publication keeps its own locator; semantics come from the representative.
            if member.get("locator") is not None and str(member.get("locator")).strip() != "":
                item["locator"] = member.get("locator")
            item["story_representative_id"] = representative_id
            item["propagated_from_story"] = evidence_id != representative_id
            if evidence_id != representative_id:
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
            out.append(row)
    return out
