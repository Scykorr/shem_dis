from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from app.agents.contracts import ContractLibrary
from app.providers.base import ModelProfile
from app.providers.gateway import dumps_prompt_json

SAFETY_TOKENS = 512


def estimate_tokens(text: str) -> int:
    # Консервативная оценка для смешанного русского текста: не меньше 1 токена на 2 символа.
    return max(1, (len(text or "") + 1) // 2)


def prompt_overhead_tokens(library: ContractLibrary, profile: ModelProfile, envelope: dict[str, Any]) -> int:
    compiled = library.compile_prompt("A03", profile.prompt_profile)
    shell = deepcopy(envelope)
    shell["evidence"] = []
    parts = [
        compiled["system_instruction"],
        dumps_prompt_json(compiled["response_schema"]),
        dumps_prompt_json(shell),
    ]
    return sum(estimate_tokens(part) for part in parts) + SAFETY_TOKENS


def input_budget(profile: ModelProfile) -> int:
    return max(256, int(profile.context_limit) - int(profile.max_output_tokens) - SAFETY_TOKENS)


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
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_tokens = overhead
    for item in evidence:
        item_tokens = estimate_tokens(dumps_prompt_json(item))
        if current and current_tokens + item_tokens > budget:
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
