from __future__ import annotations

import json
from typing import Any

from app.agents.contracts import ContractLibrary
from app.providers.base import GenerationRequest, GenerationResponse, ModelProfile, ProviderError
from app.providers.external import ExternalAdapter
from app.providers.local import LocalAdapter
from app.providers.mock import MockAdapter
from app.providers.redact import redact_secrets, redact_text


class BudgetExceeded(ProviderError):
    def __init__(self, message: str = "Достигнут бюджет запуска"):
        super().__init__(message, "BUDGET")


def dumps_prompt_json(payload: Any) -> str:
    """Lossless compact JSON for LLM messages: same fields, no pretty-print whitespace."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def available_calc_ids(envelope: dict[str, Any]) -> dict[str, list[str]]:
    succeeded: list[str] = []
    other: list[str] = []
    for item in envelope.get("calculations") or []:
        calc_id = item.get("calc_id")
        if not calc_id:
            continue
        if item.get("status") == "SUCCEEDED":
            succeeded.append(calc_id)
        else:
            other.append(calc_id)
    return {"succeeded": succeeded, "other": other}


def calc_id_note(envelope: dict[str, Any]) -> str:
    groups = available_calc_ids(envelope)
    allowed = groups["succeeded"] + groups["other"]
    if not allowed:
        return (
            "available_calc_ids: [] (расчётов пока нет). "
            "В calc_ids указывай только []. Если утверждение опирается на evidence_ids без расчёта, calc_ids тоже []. "
            "Не выдумывай calc_id и не переноси идентификаторы запросов, гипотез или отчётов в calc_ids. "
            "Идентификаторы расчётов пиши только в calc_ids, никогда в evidence_ids."
        )
    return (
        "available_calc_ids SUCCEEDED: "
        + dumps_prompt_json(groups["succeeded"])
        + "; прочие статусы: "
        + dumps_prompt_json(groups["other"])
        + ". Цитируй только точные ID из available_calc_ids. "
        "Если утверждение опирается на evidence_ids без расчёта, calc_ids: []. "
        "Не выдумывай calc_id. Идентификаторы расчётов пиши только в calc_ids, никогда в evidence_ids."
    )


def evidence_id_note(envelope: dict[str, Any]) -> str:
    from app.agents.validator import collect_ids

    ids = collect_ids(envelope)
    sample = sorted(ids["evidence_ids"])[:20]
    artifacts = sorted(ids["artifact_ids"])[:20]
    return (
        "available_evidence_ids (sample): "
        + (dumps_prompt_json(sample) if sample else "[]")
        + ". available_artifact_ids: "
        + (dumps_prompt_json(artifacts) if artifacts else "[]")
        + ". В evidence_ids, evidence_for и evidence_against указывай только точные ID из пакета или артефактов, "
        "никогда прозаическое описание и никогда CALC-идентификатор."
    )


def claim_id_note(envelope: dict[str, Any]) -> str:
    from app.agents.validator import _claim_ids_from_envelope

    claims = sorted(_claim_ids_from_envelope(envelope))
    return (
        "available_claim_ids: "
        + (dumps_prompt_json(claims) if claims else "[]")
        + ". В claim_id и claim_ids указывай только точные ID из available_claim_ids. "
        "Не подставляй туда CALC-, E- или ART- идентификаторы."
    )


def build_prompt_messages(
    library: ContractLibrary,
    envelope: dict[str, Any],
    profile: ModelProfile,
    retry_feedback: str | None = None,
) -> list[dict[str, str]]:
    compiled = library.compile_prompt(envelope["agent_id"], profile.prompt_profile)
    system = (
        compiled["system_instruction"]
        + "\n"
        + calc_id_note(envelope)
        + "\n"
        + evidence_id_note(envelope)
        + ("\n" + claim_id_note(envelope) if envelope.get("agent_id") == "A10" else "")
        + "\nstatus BLOCKED допустим только вместе с output: null, если выполнить роль нельзя. Если возвращаешь critiques или verification с severity BLOCK, ставь status PARTIAL или OK и сохраняй output."
    )
    if retry_feedback:
        system += "\nИсправление предыдущего ответа: " + retry_feedback
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": dumps_prompt_json(envelope)},
    ]


class ModelGateway:
    def __init__(self, library: ContractLibrary | None = None):
        self.library = library or ContractLibrary()

    def build_provider(self, profile: ModelProfile, *, allow_external: bool, mock_script: dict | None = None):
        if profile.mode == "MOCK":
            return MockAdapter(profile, script=mock_script)
        if profile.mode == "LOCAL":
            return LocalAdapter(profile)
        if profile.mode == "EXTERNAL_API":
            return ExternalAdapter(profile, allow_network=allow_external)
        raise ProviderError(f"Неизвестный режим {profile.mode}", "CONFIG")

    def generate_structured(
        self,
        *,
        profile: ModelProfile,
        envelope: dict[str, Any],
        budget: dict[str, Any],
        allow_external: bool = False,
        classification: str | None = None,
        transfer_confirmed: bool = False,
        mock_script: dict | None = None,
        retry_feedback: str | None = None,
    ) -> tuple[GenerationResponse, dict[str, Any]]:
        self._assert_budget(budget)
        compiled = self.library.compile_prompt(envelope["agent_id"], profile.prompt_profile)
        schema = compiled["response_schema"] if profile.prompt_profile in {"full", "compact"} else None
        messages = build_prompt_messages(self.library, envelope, profile, retry_feedback)
        request = GenerationRequest(
            run_id=envelope["run_id"],
            task_id=envelope["task_id"],
            agent_id=envelope["agent_id"],
            model_id=profile.model_id,
            messages=messages,
            json_schema=schema if profile.supports_json_schema or profile.mode == "MOCK" else schema,
            max_output_tokens=profile.max_output_tokens,
            timeout_s=profile.timeout_s,
            temperature=profile.temperature,
            top_p=profile.top_p,
            seed=profile.seed,
            extra={
                "envelope": envelope,
                "classification": classification,
                "transfer_confirmed": transfer_confirmed,
            },
        )
        provider = self.build_provider(profile, allow_external=allow_external, mock_script=mock_script)
        # Повторы владеет оркестратор: один вызов провайдера на попытку задания.
        try:
            response = provider.generate(request)
            self._account(budget, response)
            parsed = response.parsed_json
            if parsed is None:
                raise ProviderError("Ответ не является JSON-объектом", "INVALID_JSON", retryable=True)
            return response, parsed
        except ProviderError as exc:
            budget.setdefault("attempts", []).append(
                {"status": exc.status, "message": redact_text(str(exc)), "retryable": exc.retryable}
            )
            raise

    def _assert_budget(self, budget: dict[str, Any]) -> None:
        limit = budget.get("output_tokens_limit")
        used = budget.get("output_tokens_used") or 0
        if limit is not None and used >= limit:
            raise BudgetExceeded()
        cost_limit = budget.get("cost_limit")
        cost_used = budget.get("cost_used")
        if cost_limit is not None and cost_used is not None and cost_used >= cost_limit:
            raise BudgetExceeded("Достигнут лимит стоимости")

    def _account(self, budget: dict[str, Any], response: GenerationResponse) -> None:
        usage = response.usage or {}
        if usage.get("output_tokens") is not None:
            budget["output_tokens_used"] = (budget.get("output_tokens_used") or 0) + int(usage["output_tokens"])
        if usage.get("input_tokens") is not None:
            budget["input_tokens_used"] = (budget.get("input_tokens_used") or 0) + int(usage["input_tokens"])
        if usage.get("cost") is not None:
            budget["cost_used"] = (budget.get("cost_used") or 0) + float(usage["cost"])
        elif usage:
            budget["cost_status"] = usage.get("cost_status") or "не определена"
        budget.setdefault("calls", 0)
        budget["calls"] += 1
        budget["last_usage"] = redact_secrets(usage)
