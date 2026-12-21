from __future__ import annotations

from typing import Any

from app.agents.contracts import ContractError, ContractLibrary
from app.domain.enums import ROLE_PHASES
from app.domain.fsm import can_open_holdout


class ApplicationValidationError(ValueError):
    def __init__(self, message: str, code: str = "VALIDATION"):
        super().__init__(message)
        self.code = code


def collect_ids(envelope: dict[str, Any]) -> dict[str, set[str]]:
    evidence_ids = {item["evidence_id"] for item in envelope.get("evidence") or []}
    source_ids = set(envelope.get("approved_source_ids") or [])
    source_ids.update(item["source_id"] for item in envelope.get("evidence") or [])
    calc_ids = {item["calc_id"] for item in envelope.get("calculations") or []}
    reserved = set(envelope.get("reserved_ids") or [])
    artifact_ids = {item["artifact_id"] for item in envelope.get("artifacts") or []}
    return {
        "evidence_ids": evidence_ids,
        "source_ids": source_ids,
        "calc_ids": calc_ids,
        "reserved_ids": reserved,
        "artifact_ids": artifact_ids,
    }


def _walk_refs(node: Any, found: dict[str, set[str]]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"evidence_id", "evidence_ids", "evidence_for", "evidence_against"}:
                if isinstance(value, str):
                    found["evidence"].add(value)
                elif isinstance(value, list):
                    found["evidence"].update(str(v) for v in value)
            elif key in {"calc_id", "calc_ids"}:
                if isinstance(value, str) and value:
                    found["calc"].add(value)
                elif isinstance(value, list):
                    found["calc"].update(str(v) for v in value if v)
            elif key in {"source_id", "source_ids"}:
                if isinstance(value, str):
                    found["source"].add(value)
                elif isinstance(value, list):
                    found["source"].update(str(v) for v in value)
            else:
                _walk_refs(value, found)
    elif isinstance(node, list):
        for item in node:
            _walk_refs(item, found)


def validate_input_access(envelope: dict[str, Any], run_phase: str) -> None:
    agent_id = envelope["agent_id"]
    phase = envelope["phase"]
    if phase not in ROLE_PHASES.get(agent_id, set()):
        raise ApplicationValidationError(
            f"Роль {agent_id} не допускается на фазе {phase}", "PHASE"
        )
    if not can_open_holdout(run_phase):
        leaked = [
            item["evidence_id"]
            for item in envelope.get("evidence") or []
            if item.get("partition") == "holdout"
        ]
        if leaked:
            raise ApplicationValidationError(
                "Контрольный массив holdout недоступен до PLAN_LOCKED: " + ", ".join(leaked),
                "HOLDOUT",
            )
    approved = set(envelope.get("approved_source_ids") or [])
    for item in envelope.get("evidence") or []:
        if item["source_id"] not in approved:
            raise ApplicationValidationError(
                f"Источник {item['source_id']} не входит в approved_source_ids",
                "SOURCE",
            )


def validate_output_application(
    library: ContractLibrary,
    envelope_in: dict[str, Any],
    envelope_out: dict[str, Any],
) -> None:
    agent_id = envelope_in["agent_id"]
    try:
        library.validate(agent_id, "output", envelope_out)
    except ContractError as exc:
        raise ApplicationValidationError(f"JSON Schema отклонила ответ: {exc}", "SCHEMA") from exc

    for field in ("schema_version", "agent_id", "run_id", "task_id"):
        if envelope_out.get(field) != envelope_in.get(field):
            raise ApplicationValidationError(
                f"Поле {field} ответа не совпадает с входным конвертом", "ID_MISMATCH"
            )

    if envelope_out["status"] == "BLOCKED":
        return

    ids = collect_ids(envelope_in)
    found = {"evidence": set(), "calc": set(), "source": set()}
    _walk_refs(envelope_out.get("output"), found)
    unknown_e = found["evidence"] - ids["evidence_ids"]
    unknown_c = found["calc"] - ids["calc_ids"]
    unknown_s = found["source"] - ids["source_ids"]
    if unknown_e:
        raise ApplicationValidationError(
            "Неизвестные evidence_id: " + ", ".join(sorted(unknown_e)), "EVIDENCE"
        )
    if unknown_c:
        raise ApplicationValidationError(
            "Неизвестные calc_id: " + ", ".join(sorted(unknown_c)), "CALC"
        )
    if unknown_s:
        raise ApplicationValidationError(
            "Неизвестные source_id: " + ", ".join(sorted(unknown_s)), "SOURCE"
        )

    output = envelope_out.get("output") or {}
    if agent_id == "A05":
        hyps = output.get("hypotheses") or []
        n_limit = int((envelope_in.get("passport") or {}).get("config", {}).get("N") or 12)
        if len(hyps) > n_limit:
            raise ApplicationValidationError(f"Число гипотез превышает N={n_limit}", "N_LIMIT")
        reserved = ids["reserved_ids"]
        for hyp in hyps:
            if reserved and hyp["hypothesis_id"] not in reserved:
                raise ApplicationValidationError(
                    f"hypothesis_id {hyp['hypothesis_id']} не входит в reserved_ids",
                    "RESERVED",
                )
            if hyp.get("state") not in {"PROPOSED", "REVISING"}:
                raise ApplicationValidationError("A05 может вернуть только PROPOSED/REVISING", "STATE")
    if agent_id in {"A01", "A02", "A03"}:
        for obs in output.get("observations") or []:
            if not obs.get("evidence_ids") and not obs.get("calc_ids"):
                raise ApplicationValidationError(
                    "Наблюдение без evidence_id/calc_id не допускается", "UNGROUNDED"
                )
