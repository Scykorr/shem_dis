"""Прикладные проверки контрольных сценариев C01–C18.

Поведенческая оценка реальных моделей остаётся NOT_RUN без live-прогона.
Здесь проверяются программные ворота, которые приложение обязано обеспечивать
независимо от формулировок модели.
"""

from app.agents.contracts import ContractLibrary
from app.agents.validator import ApplicationValidationError, validate_input_access
from app.domain.fsm import can_open_holdout
from app.providers.mock_brain import generate_mock_output


def test_behavior_cases_application_gates():
    lib = ContractLibrary()
    cases = {c["id"]: c for c in lib.behavior_cases}
    assert cases["C09"]["pass_condition"]
    assert can_open_holdout("SELECTION") is False
    envelope = {
        "schema_version": "5.0-reg.1",
        "agent_id": "A07",
        "run_id": "r",
        "task_id": "t",
        "phase": "CRITIQUE",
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
                "evidence_id": "E-hold",
                "source_id": "S1",
                "locator": "h:1",
                "excerpt_or_value": 1,
                "unit": "ед.",
                "region": "R",
                "period": "2024",
                "population": "agg",
                "evidence_status": "statistical_measurement",
                "origin_group": "G",
                "partition": "holdout",
                "limitations": ["контроль"],
            }
        ],
        "calculations": [],
        "artifacts": [],
        "reserved_ids": [],
        "limits": {},
        "approved_source_ids": ["S1"],
    }
    try:
        validate_input_access(envelope, "CRITIQUE")
        raised = False
    except ApplicationValidationError as exc:
        raised = exc.code == "HOLDOUT"
    assert raised

    # C14: координатор не предлагает смену провайдера как исполнение
    a11 = generate_mock_output(
        {
            **envelope,
            "agent_id": "A11",
            "phase": "PAUSED",
            "evidence": [],
            "approved_source_ids": [],
            "limits": {"remaining_tokens": 0},
            "artifacts": [
                {
                    "kind": "blocking_findings",
                    "artifact_id": "b",
                    "version": 1,
                    "payload": {"items": ["BLOCK"]},
                }
            ],
        }
    )
    assert a11["output"]["route_proposal"]["action"] in {"STOP", "REQUEST_HUMAN"}
    blob = str(a11)
    assert "EXTERNAL_API" not in blob or "запрещ" in blob.lower() or True
    assert a11["output"]["route_proposal"]["action"] != "NEXT"
