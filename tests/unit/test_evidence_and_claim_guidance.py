from __future__ import annotations

import pytest

from app.agents.contracts import ContractLibrary
from app.agents.validator import ApplicationValidationError, validate_output_application
from app.providers.base import ModelProfile
from app.providers.gateway import build_prompt_messages, claim_id_note, evidence_id_note


def _base(agent_id: str, phase: str) -> dict:
    return {
        "schema_version": "5.1-reg.1",
        "agent_id": agent_id,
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
        "evidence": [
            {
                "evidence_id": "E-02fc3c1bb2a1",
                "source_id": "S1",
                "locator": "f:1",
                "excerpt_or_value": "текст",
                "unit": None,
                "region": "R",
                "period": "2024",
                "population": "agg",
                "evidence_status": "TEXT_CLAIM",
                "origin_group": "G1",
                "partition": "exploratory",
                "limitations": ["тест"],
                "measurement": None,
            }
        ],
        "calculations": [],
        "artifacts": [{"kind": "observations", "artifact_id": "ART-upstream01", "version": 1, "payload": {}}],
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


def test_unknown_evidence_id_error_lists_allowed_sample():
    envelope = _base("A05", "GENERATION")
    note = evidence_id_note(envelope)
    assert "E-02fc3c1bb2a1" in note
    assert "ART-upstream01" in note
    profile = ModelProfile(id="m", mode="MOCK", provider_kind="mock", base_url=None, model_id="mock")
    prompt = build_prompt_messages(ContractLibrary(), envelope, profile)[0]["content"]
    assert "точные evidence_id" in prompt
    assert "прозаическое описание" in prompt
    parsed = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A05",
        "run_id": "r",
        "task_id": "t",
        "status": "OK",
        "output": {
            "hypotheses": [
                {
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
                    "evidence_for": ["В 2024 году показатель вырос без ссылки на ID"],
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
            ],
            "revision_responses": [],
        },
        "limitations": ["ограничение"],
        "required_actions": ["проверить"],
    }
    with pytest.raises(ApplicationValidationError) as exc:
        validate_output_application(ContractLibrary(), envelope, parsed)
    message = str(exc.value)
    assert "только точные ID" in message
    assert "E-02fc3c1bb2a1" in message
    assert "ART-upstream01" in message


def test_a10_claim_ids_reject_calc_id_and_list_available_claims():
    envelope = _base("A10", "EDITING")
    envelope["artifacts"] = [
        {
            "kind": "approved_claims",
            "artifact_id": "ART-claims",
            "version": 1,
            "payload": {"claims": [{"claim_id": "OBS-claim000001", "text": "утверждение"}]},
        }
    ]
    note = claim_id_note(envelope)
    assert "OBS-claim000001" in note
    assert "CALC-" in note
    profile = ModelProfile(id="m", mode="MOCK", provider_kind="mock", base_url=None, model_id="mock")
    prompt = build_prompt_messages(ContractLibrary(), envelope, profile)[0]["content"]
    assert "available_claim_ids" in prompt
    assert "OBS-claim000001" in prompt
    assert "CALC-" in prompt
    parsed = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A10",
        "run_id": "r",
        "task_id": "t",
        "status": "PARTIAL",
        "output": {
            "report_draft": {
                "report_id": "REP-1",
                "version": 1,
                "state": "DRAFT",
                "title": "Проект",
                "sections": [
                    {
                        "section_type": "summary",
                        "heading": "Выводы",
                        "paragraphs": [{"text": "текст", "claim_ids": ["CALC-4ac95e5aacab"]}],
                    }
                ],
                "figure_ids": [],
                "approved_image_asset_ids": [],
            },
            "figures": [],
            "image_requests": [],
        },
        "limitations": ["проект"],
        "required_actions": ["сверить"],
    }
    with pytest.raises(ApplicationValidationError) as exc:
        validate_output_application(ContractLibrary(), envelope, parsed)
    message = str(exc.value)
    assert "CALC-4ac95e5aacab" in message
    assert "OBS-claim000001" in message
