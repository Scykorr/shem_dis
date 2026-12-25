from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from app.agents.contracts import ContractLibrary
from app.providers.base import ModelProfile
from app.providers.gateway import build_prompt_messages, dumps_prompt_json

SAFETY_TOKENS = 768
MESSAGE_FRAMING_TOKENS = 8
CODING_OUTPUT_TOKENS_PER_ITEM = 160
OUTPUT_RESERVE_TOKENS = 768


def estimate_tokens(text: str) -> int:
    """ASCII JSON is denser than Cyrillic; count them separately and add light framing."""
    text = text or ""
    ascii_chars = 0
    other_chars = 0
    for char in text:
        if ord(char) < 128:
            ascii_chars += 1
        else:
            other_chars += 1
    tokens = (ascii_chars / 3.8) + (other_chars / 2.1)
    return max(1, int(tokens + 0.999) + MESSAGE_FRAMING_TOKENS)


def prompt_overhead_tokens(library: ContractLibrary, profile: ModelProfile, envelope: dict[str, Any]) -> int:
    shell = deepcopy(envelope)
    shell["evidence"] = []
    messages = build_prompt_messages(library, shell, profile)
    # Schema travels in response_format when supports_json_schema=True, not as prompt text.
    total = sum(estimate_tokens(message["content"]) for message in messages)
    if not profile.supports_json_schema:
        compiled = library.compile_prompt("A03", profile.prompt_profile)
        total += estimate_tokens(dumps_prompt_json(compiled["response_schema"]))
    return total


def input_budget(profile: ModelProfile) -> int:
    return max(256, int(profile.context_limit) - int(profile.max_output_tokens) - SAFETY_TOKENS)


def output_item_budget(profile: ModelProfile) -> int:
    """Keep full-batch coding JSON inside max_output_tokens without dropping articles."""
    usable = max(1, int(profile.max_output_tokens) - OUTPUT_RESERVE_TOKENS)
    return max(1, usable // CODING_OUTPUT_TOKENS_PER_ITEM)


def plan_a03_batches(
    envelope: dict[str, Any],
    profile: ModelProfile,
    library: ContractLibrary,
) -> list[list[dict[str, Any]]]:
    evidence = list(envelope.get("evidence") or [])
    if not evidence:
        return [evidence]
    overhead = prompt_overhead_tokens(library, profile, envelope)
    budget = input_budget(profile)
    max_items = output_item_budget(profile)
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_tokens = overhead
    for item in evidence:
        item_tokens = estimate_tokens(dumps_prompt_json(item))
        overflow = current and (current_tokens + item_tokens > budget or len(current) >= max_items)
        if overflow:
            batches.append(current)
            current = [item]
            current_tokens = overhead + item_tokens
        else:
            current.append(item)
            current_tokens += item_tokens
    if current:
        batches.append(current)
    return batches or [evidence]


def split_batch(batch: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if len(batch) <= 1:
        return [batch]
    mid = max(1, len(batch) // 2)
    return [batch[:mid], batch[mid:]]


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def merge_a03_outputs(parts: list[dict[str, Any]], envelope: dict[str, Any]) -> dict[str, Any]:
    observations: list[dict[str, Any]] = []
    coding: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    corpus_limits: list[str] = []
    limitations: list[str] = []
    actions: list[str] = []
    seen_obs: set[str] = set()
    seen_code: set[str] = set()
    seen_req: set[str] = set()
    statuses = [part.get("status") for part in parts]
    for index, part in enumerate(parts, start=1):
        output = part.get("output") or {}
        for obs in output.get("observations") or []:
            item = dict(obs)
            oid = item.get("observation_id") or f"OBS-batch-{index}"
            if oid in seen_obs:
                oid = f"{oid}-b{index}"
                item["observation_id"] = oid
            seen_obs.add(oid)
            observations.append(item)
        for row in output.get("coding") or []:
            key = row.get("evidence_id")
            if key in seen_code:
                continue
            seen_code.add(key)
            coding.append(row)
        for req in output.get("calculation_requests") or []:
            key = req.get("request_id") or json.dumps(req, ensure_ascii=False, sort_keys=True)
            if key in seen_req:
                continue
            seen_req.add(key)
            requests.append(req)
        corpus_limits.extend(output.get("corpus_limits") or [])
        limitations.extend(part.get("limitations") or [])
        actions.extend(part.get("required_actions") or [])
    if statuses and all(status == "BLOCKED" for status in statuses):
        status = "BLOCKED"
        output = None
    else:
        status = "OK" if statuses and all(status == "OK" for status in statuses) else "PARTIAL"
        output = {
            "observations": observations,
            "coding": coding,
            "calculation_requests": requests,
            "corpus_limits": _unique(corpus_limits) or ["Корпус обработан пакетами без отбрасывания публикаций."],
        }
    if not limitations:
        limitations = ["Результат A03 объединён из пакетных ответов."]
    if not actions:
        actions = ["Проверить объединённое кодирование корпуса."]
    return {
        "schema_version": envelope["schema_version"],
        "agent_id": "A03",
        "run_id": envelope["run_id"],
        "task_id": envelope["task_id"],
        "status": status,
        "output": output,
        "limitations": _unique(limitations),
        "required_actions": _unique(actions),
    }
