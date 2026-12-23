from __future__ import annotations

import pytest

from app.agents.contracts import ContractLibrary
from app.agents.validator import ApplicationValidationError, collect_ids, normalize_agent_output, validate_output_application


def _envelope(evidence_ids: list[str], *, phase: str = "GENERATION", artifacts=None, holdout=False) -> dict:
    evidence = []
    for evidence_id in evidence_ids:
        evidence.append(
            {
                "evidence_id": evidence_id,
                "source_id": "S1",
                "locator": "f:1",
                "excerpt_or_value": "текст",
                "unit": None,
                "region": "R",
                "period": "2024",
                "population": "agg",
                "evidence_status": "TEXT_CLAIM",
                "origin_group": "G1",
                "partition": "holdout" if holdout else "exploratory",
                "limitations": ["тест"],
                "measurement": None,
            }
        )
    return {
        "schema_version": "5.1-reg.1",
        "agent_id": "A05",
        "run_id": "r",
        "task_id": "t",
        "phase": phase,
        "passport": {
            "question": "q",
            "criterion": "c",
            "criterion_status": "approved",
            "scope": {
                "region": "R",
                "period": "2024",
                "population": "agg",
                "unit_of_analysis": "u",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
            "config": {"N": 12},
        },
        "evidence": evidence,
        "calculations": [],
        "artifacts": artifacts or [],
        "reserved_ids": ["H-aaaaaaaaaaaa"],
        "limits": {},
        "approved_source_ids": ["S1"],
        "dataset_context": {
            "dataset_id": "d",
            "dataset_hash": "h",
            "source_variant": "B",
            "media_availability": "PRESENT",
            "ant_availability": "NOT_AVAILABLE",
            "stage": "GENERAL",
            "block_ids": ["general"],
            "packet_id": "p",
            "manifest_hash": "m",
            "allowed_variable_ids": ["d:none"],
            "allowed_pair_ids": [],
            "allowed_family_ids": [],
            "holdout_authorized": False,
        },
    }


def _hypothesis(evidence_ids: list[str]) -> dict:
    return {
        "hypothesis_id": "H-aaaaaaaaaaaa",
        "version": 1,
        "run_id": "r",
        "parent_version": None,
        "type": "dynamic",
        "question": "q",
        "statement": "утверждение",
        "region": "R",
        "period": "2024",
        "unit_of_analysis": "u",
        "level": "aggregate",
        "variables": [{"name": "показатель", "role": "dependent", "measure": "значение"}],
        "mechanism": "механизм не установлен",
        "evidence_for": evidence_ids,
        "evidence_against": [],
        "alternatives": ["альтернатива"],
        "discriminating_implications": ["следствие"],
        "test_plan": "план",
        "falsification_condition": "условие",
        "inconclusive_condition": "мало данных",
        "data_requirements": ["ряд"],
        "limitations": ["ограничение"],
        "state": "PROPOSED",
        "duplicate_of": None,
        "created_by": "A05",
        "block_ids": ["general"],
        "pair_id": None,
        "joint_n": None,
        "family_id": None,
        "comparison_basis": None,
    }


def test_annotated_evidence_ids_are_normalized_but_fabricated_ids_rejected():
    envelope = _envelope(["E-02fc3c1bb2a1"])
    parsed = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A05",
        "run_id": "r",
        "task_id": "t",
        "status": "OK",
        "output": {"hypotheses": [_hypothesis(["E-02fc3c1bb2a1 (3.2% в 2024 г.)"])], "revision_responses": []},
        "limitations": ["ограничение"],
        "required_actions": ["проверить"],
    }
    validate_output_application(ContractLibrary(), envelope, parsed)
    assert parsed["output"]["hypotheses"][0]["evidence_for"] == ["E-02fc3c1bb2a1"]

    bad = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A05",
        "run_id": "r",
        "task_id": "t",
        "status": "OK",
        "output": {"hypotheses": [_hypothesis(["E-deadbeef0000"])], "revision_responses": []},
        "limitations": ["ограничение"],
        "required_actions": ["проверить"],
    }
    with pytest.raises(ApplicationValidationError) as exc:
        validate_output_application(ContractLibrary(), envelope, bad)
    assert "E-deadbeef0000" in str(exc.value)


def test_artifact_evidence_ids_are_allowed_and_holdout_stays_closed():
    envelope = _envelope(
        ["E-aaaaaaaaaaaa"],
        phase="GENERATION",
        artifacts=[
            {
                "kind": "observations",
                "artifact_id": "ART-1",
                "version": 1,
                "payload": {"observations": [{"evidence_ids": ["E-0f773f91d2a1"], "partition": "exploratory"}]},
            }
        ],
    )
    assert "E-0f773f91d2a1" in collect_ids(envelope)["evidence_ids"]

    holdout_envelope = _envelope(["E-bbbbbbbbbbbb"], phase="GENERATION", holdout=True)
    holdout_envelope["artifacts"] = [
        {
            "kind": "observations",
            "artifact_id": "ART-2",
            "version": 1,
            "payload": {"evidence_id": "E-cccccccccccc", "partition": "holdout"},
        }
    ]
    ids = collect_ids(holdout_envelope)["evidence_ids"]
    assert "E-bbbbbbbbbbbb" not in ids
    assert "E-cccccccccccc" not in ids


def test_blocked_with_findings_becomes_partial_but_null_output_stays_blocked():
    envelope = _envelope(["E-aaaaaaaaaaaa"], phase="FINAL_VERIFY")
    envelope["agent_id"] = "A08"
    envelope["phase"] = "FINAL_VERIFY"
    parsed = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A08",
        "run_id": "r",
        "task_id": "t",
        "status": "BLOCKED",
        "output": {
            "critiques": [],
            "verification": [
                {
                    "verification_id": "V-1",
                    "object_id": "claim",
                    "object_version": 1,
                    "check_type": "OTHER",
                    "outcome": "FAIL",
                    "severity": "BLOCK",
                    "evidence_ids": ["E-aaaaaaaaaaaa"],
                    "calc_ids": [],
                    "limitation": "единицы несопоставимы",
                    "required_action": "разделить ряды",
                    "explanation": "смешаны разные единицы",
                }
            ],
        },
        "limitations": ["есть блокирующее замечание"],
        "required_actions": ["исправить единицы"],
    }
    normalize_agent_output(envelope, parsed)
    assert parsed["status"] == "PARTIAL"
    validate_output_application(ContractLibrary(), envelope, parsed)

    blocked = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A04",
        "run_id": "r",
        "task_id": "t",
        "status": "BLOCKED",
        "output": None,
        "limitations": ["нет данных"],
        "required_actions": ["предоставить пакет"],
    }
    envelope["agent_id"] = "A04"
    normalize_agent_output(envelope, blocked)
    assert blocked["status"] == "BLOCKED"
    assert blocked["output"] is None
