from __future__ import annotations

import re
from typing import Any

from app.agents.contracts import ContractError, ContractLibrary
from app.domain.enums import ROLE_PHASES
from app.domain.fsm import can_open_holdout


class ApplicationValidationError(ValueError):
    def __init__(self, message: str, code: str = "VALIDATION"):
        super().__init__(message)
        self.code = code


EVIDENCE_TOKEN = re.compile(r"E-[0-9a-f]{12}")


def _holdout_allowed(envelope: dict[str, Any]) -> bool:
    phase = envelope.get("phase") or ""
    ctx = envelope.get("dataset_context") or {}
    return bool(ctx.get("holdout_authorized")) or can_open_holdout(phase)


def _artifact_evidence_ids(node: Any, holdout_ok: bool, found: set[str], holdout_ids: set[str]) -> None:
    if isinstance(node, dict):
        partition = node.get("partition")
        ids: list[str] = []
        for key in ("evidence_id", "evidence_ids", "evidence_for", "evidence_against"):
            value = node.get(key)
            if isinstance(value, str):
                ids.append(value)
            elif isinstance(value, list):
                ids.extend(str(item) for item in value)
        for evidence_id in ids:
            if partition == "holdout" and not holdout_ok:
                holdout_ids.add(evidence_id)
            elif evidence_id not in holdout_ids:
                found.add(evidence_id)
        for value in node.values():
            _artifact_evidence_ids(value, holdout_ok, found, holdout_ids)
    elif isinstance(node, list):
        for item in node:
            _artifact_evidence_ids(item, holdout_ok, found, holdout_ids)


def collect_ids(envelope: dict[str, Any]) -> dict[str, set[str]]:
    holdout_ok = _holdout_allowed(envelope)
    evidence_ids = set()
    holdout_ids = set()
    for item in envelope.get("evidence") or []:
        if item.get("partition") == "holdout" and not holdout_ok:
            holdout_ids.add(item["evidence_id"])
            continue
        evidence_ids.add(item["evidence_id"])
    _artifact_evidence_ids(envelope.get("artifacts") or [], holdout_ok, evidence_ids, holdout_ids)
    evidence_ids -= holdout_ids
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


def _bare_evidence_ids(value: str, allowed: set[str]) -> list[str] | None:
    if value in allowed:
        return [value]
    tokens = []
    for token in EVIDENCE_TOKEN.findall(value):
        if token in allowed and token not in tokens:
            tokens.append(token)
    if tokens and all(token in allowed for token in tokens):
        # Reject the string if it also contains an evidence-like token that is not allowed.
        unknown = [token for token in EVIDENCE_TOKEN.findall(value) if token not in allowed]
        if unknown:
            return None
        return tokens
    return None


def pin_envelope_ids(envelope: dict[str, Any], parsed: dict[str, Any]) -> list[str]:
    """Echo fields are owned by the orchestrator; substantive output checks stay strict."""
    notes = []
    if not isinstance(parsed, dict):
        return notes
    for field in ("schema_version", "agent_id", "run_id", "task_id"):
        expected = envelope.get(field)
        if expected is None:
            continue
        if parsed.get(field) != expected:
            notes.append(f"{field}: {parsed.get(field)!r} -> {expected!r}")
            parsed[field] = expected
    return notes


def normalize_agent_output(envelope: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    if parsed.get("status") == "BLOCKED" and isinstance(parsed.get("output"), dict) and parsed.get("output"):
        parsed["status"] = "PARTIAL"
    allowed = collect_ids(envelope)["evidence_ids"]

    def rewrite(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in list(node.items()):
                if key in {"evidence_id"} and isinstance(value, str):
                    bare = _bare_evidence_ids(value, allowed)
                    if bare:
                        node[key] = bare[0]
                elif key in {"evidence_ids", "evidence_for", "evidence_against"} and isinstance(value, list):
                    rewritten: list[str] = []
                    for item in value:
                        if not isinstance(item, str):
                            rewritten.append(item)
                            continue
                        bare = _bare_evidence_ids(item, allowed)
                        if bare is None:
                            rewritten.append(item)
                        else:
                            for evidence_id in bare:
                                if evidence_id not in rewritten:
                                    rewritten.append(evidence_id)
                    node[key] = rewritten
                else:
                    rewrite(value)
        elif isinstance(node, list):
            for item in node:
                rewrite(item)

    if isinstance(parsed.get("output"), (dict, list)):
        rewrite(parsed["output"])
    if envelope.get("agent_id") == "A03":
        from app.nlp.rubrics import snap_a03_coding_rubrics

        snap_a03_coding_rubrics(parsed)
    return parsed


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


def _claim_ids_from_envelope(envelope: dict[str, Any]) -> set[str]:
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            claim_id = node.get("claim_id")
            if isinstance(claim_id, str) and claim_id:
                found.add(claim_id)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(envelope.get("artifacts") or [])
    return found


def _collect_claim_refs(node: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"claim_id", "from_claim_id", "to_claim_id"} and isinstance(value, str) and value:
                found.add(value)
            elif key == "claim_ids" and isinstance(value, list):
                found.update(str(item) for item in value if item)
            else:
                found.update(_collect_claim_refs(value))
    elif isinstance(node, list):
        for item in node:
            found.update(_collect_claim_refs(item))
    return found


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
    normalize_agent_output(envelope_in, envelope_out)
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
        sample = sorted(ids["evidence_ids"])[:20]
        artifacts = sorted(ids["artifact_ids"])[:20]
        raise ApplicationValidationError(
            "Неизвестные evidence_id: "
            + ", ".join(sorted(unknown_e))
            + ". В evidence_ids указывай только точные ID, без прозы и без CALC-идентификаторов. "
            + "Доступные evidence_id: "
            + (", ".join(sample) if sample else "[]")
            + ". Доступные artifact_id: "
            + (", ".join(artifacts) if artifacts else "[]")
            + ".",
            "EVIDENCE",
        )
    if unknown_c:
        allowed = sorted(ids["calc_ids"])
        allowed_text = ", ".join(allowed) if allowed else "[] (расчётов пока нет; calc_ids должен быть [])"
        raise ApplicationValidationError(
            "Неизвестные calc_id: "
            + ", ".join(sorted(unknown_c))
            + ". Доступные calc_id: "
            + allowed_text
            + ". Указывай только эти ID; если расчёта нет, calc_ids: [].",
            "CALC",
        )
    if unknown_s:
        raise ApplicationValidationError(
            "Неизвестные source_id: " + ", ".join(sorted(unknown_s)), "SOURCE"
        )

    if agent_id == "A10":
        allowed_claims = _claim_ids_from_envelope(envelope_in)
        found_claims = _collect_claim_refs(envelope_out.get("output"))
        unknown_claims = found_claims - allowed_claims
        if unknown_claims:
            sample = sorted(allowed_claims)[:20]
            raise ApplicationValidationError(
                "Неизвестные claim_id: "
                + ", ".join(sorted(unknown_claims))
                + ". В claim_id и claim_ids указывай только точные ID из available_claim_ids: "
                + (", ".join(sample) if sample else "[]")
                + ". Не подставляй CALC-, E- или ART- идентификаторы.",
                "CLAIM",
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
    if agent_id == "A03":
        expected = {item.get("evidence_id") for item in envelope_in.get("evidence") or [] if item.get("evidence_id")}
        coded = {item.get("evidence_id") for item in output.get("coding") or [] if item.get("evidence_id")}
        missing = sorted(expected - coded)
        if missing:
            sample = missing[:20]
            raise ApplicationValidationError(
                "A03 должен вернуть coding для каждой публикации пакета. Нет coding для: "
                + ", ".join(sample)
                + ("" if len(missing) <= 20 else f" и ещё {len(missing) - 20}")
                + ". tone (target_tone): POSITIVE, NEGATIVE, NEUTRAL, AMBIGUOUS, NO_TARGET, NO_EVALUATION, NOT_SELECTED или NOT_CODED.",
                "CODING",
            )
        from app.nlp.rubrics import RUBRIC_NAMES

        allowed_rubrics = set(RUBRIC_NAMES)
        bad_rubric = [
            str(item.get("evidence_id") or "")
            for item in output.get("coding") or []
            if item.get("rubric") not in allowed_rubrics
        ]
        if bad_rubric:
            raise ApplicationValidationError(
                "A03 должен вернуть rubric из 14 рубрик Указа № 1014. Некорректный rubric для: "
                + ", ".join(bad_rubric[:20]),
                "RUBRIC",
            )
