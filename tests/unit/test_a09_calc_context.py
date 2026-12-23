from __future__ import annotations

import pytest

from app.agents.contracts import ContractLibrary
from app.agents.validator import ApplicationValidationError, validate_output_application
from app.providers.base import ModelProfile
from app.providers.gateway import ModelGateway, calc_id_note


def _a09_envelope(calculations: list[dict]) -> dict:
    return {
        "schema_version": "5.1-reg.1",
        "agent_id": "A09",
        "run_id": "r",
        "task_id": "t",
        "phase": "SYNTHESIS",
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
            "config": {},
        },
        "evidence": [
            {
                "evidence_id": "E-aaaaaaaaaaaa",
                "source_id": "S1",
                "locator": "f:1",
                "excerpt_or_value": 1,
                "unit": "ед.",
                "region": "R",
                "period": "2024",
                "population": "agg",
                "evidence_status": "statistical_measurement",
                "origin_group": "G1",
                "partition": "exploratory",
                "limitations": ["тест"],
                "measurement": None,
            }
        ],
        "calculations": calculations,
        "artifacts": [],
        "reserved_ids": ["C-1"],
        "limits": {},
        "approved_source_ids": ["S1"],
        "dataset_context": {
            "dataset_id": "d",
            "dataset_hash": "h",
            "source_variant": "A",
            "media_availability": "ABSENT",
            "ant_availability": "NOT_AVAILABLE",
            "stage": "GENERAL",
            "block_ids": ["general"],
            "packet_id": "p",
            "manifest_hash": "m",
            "allowed_variable_ids": ["d:none"],
            "allowed_pair_ids": [],
            "allowed_family_ids": [],
            "holdout_authorized": True,
        },
    }


def test_a09_prompt_lists_real_calc_ids_without_placeholder_bait():
    envelope = _a09_envelope(
        [
            {"calc_id": "CALC-realok0001", "status": "SUCCEEDED"},
            {"calc_id": "CALC-failed0002", "status": "FAILED"},
        ]
    )
    note = calc_id_note(envelope)
    assert "CALC-realok0001" in note
    assert "CALC-failed0002" in note
    assert "SUCCEEDED" in note
    assert "CALC-req" not in note
    assert "1234567890" not in note

    gateway = ModelGateway()
    profile = ModelProfile(id="m", mode="MOCK", provider_kind="mock", base_url=None, model_id="mock")
    captured = {}

    class Probe:
        def generate(self, request):
            captured["system"] = request.messages[0]["content"]
            from app.providers.base import GenerationResponse

            return GenerationResponse("{}", {"status": "BLOCKED"}, "mock", "stop", {}, 1, None, None, {}, True)

    gateway.build_provider = lambda *args, **kwargs: Probe()
    try:
        gateway.generate_structured(profile=profile, envelope=envelope, budget={})
    except Exception:
        pass
    assert "CALC-realok0001" in captured["system"]
    assert "CALC-req" not in captured["system"]
    assert "evidence_ids" in captured["system"]


def test_unknown_calc_id_error_lists_allowed_ids():
    envelope = _a09_envelope([{"calc_id": "CALC-realok0001", "status": "SUCCEEDED"}])
    parsed = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A09",
        "run_id": "r",
        "task_id": "t",
        "status": "PARTIAL",
        "output": {
            "brief": {
                "summary": ["сводка"],
                "situation": ["ситуация"],
                "analytical_findings": ["C-1"],
                "mechanisms": [],
                "alternatives": [],
                "research_gaps": [],
                "limits": ["ограничение"],
                "source_ids": ["S1"],
                "proposed_figures": [],
            },
            "claims": [
                {
                    "claim_id": "C-1",
                    "text": "утверждение",
                    "kind": "observation",
                    "scope": envelope["passport"]["scope"],
                    "source_ids": ["S1"],
                    "evidence_ids": ["E-aaaaaaaaaaaa"],
                    "calc_ids": ["CALC-req-1234567890"],
                    "hypothesis_versions": [],
                    "test_ids": [],
                    "status": "OBSERVED",
                    "limitations": ["ограничение"],
                }
            ],
            "relations": [],
        },
        "limitations": ["ограничение"],
        "required_actions": ["проверить"],
    }
    with pytest.raises(ApplicationValidationError) as exc:
        validate_output_application(ContractLibrary(), envelope, parsed)
    message = str(exc.value)
    assert "CALC-req-1234567890" in message
    assert "CALC-realok0001" in message
    assert "calc_ids: []" in message or "calc_ids должен быть []" in message or "Доступные calc_id" in message
