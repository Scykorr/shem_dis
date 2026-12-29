from __future__ import annotations

from app.domain.enums import ALLOWED_TRANSITIONS, HYPOTHESIS_STATES, RUN_PHASES
from app.domain.fsm import TransitionError, assert_transition
from app.orchestration.integration import IntegrationService, summarize_integration_result
from jsonschema import Draft202012Validator
import json
from pathlib import Path


def test_fsm_has_integration_between_analysis_and_generation():
    assert "INTEGRATION" in RUN_PHASES
    assert RUN_PHASES.index("ANALYSIS") + 1 == RUN_PHASES.index("INTEGRATION")
    assert "INTEGRATION" in ALLOWED_TRANSITIONS["ANALYSIS"]
    assert "GENERATION" in ALLOWED_TRANSITIONS["INTEGRATION"]
    assert "GENERATION" not in ALLOWED_TRANSITIONS["ANALYSIS"]
    assert_transition("ANALYSIS", "INTEGRATION")
    assert_transition("INTEGRATION", "GENERATION")
    try:
        assert_transition("ANALYSIS", "GENERATION")
        raise AssertionError("direct ANALYSIS→GENERATION must be forbidden")
    except TransitionError:
        pass
    assert "SUPPORTED" in HYPOTHESIS_STATES


def test_integration_service_match_kinds_and_schema():
    service = IntegrationService()
    result = service.build(
        run={"run_id": "RUN-1", "mode": "B"},
        project={
            "project_id": "P-1",
            "passport": {"source_variant": "B"},
            "config": {},
        },
        analysis_artifacts=[
            {
                "kind": "observations",
                "artifact_id": "ART-a01",
                "payload": {
                    "observations": [
                        {"theme": "Доверие к власти и управление", "rubric": "R01", "value": 62.0, "indicator": "trust"},
                    ]
                },
            },
            {
                "kind": "observations",
                "artifact_id": "ART-a02",
                "payload": {
                    "observations": [
                        {"theme": "Доверие к власти и управление", "rubric": "Доверие к власти и управление", "share": 0.55, "indicator": "trust"},
                    ]
                },
            },
            {
                "kind": "observations",
                "artifact_id": "ART-a03",
                "payload": {
                    "coding": [
                        {"theme": "школа", "rubric": "Образование и таланты молодёжи", "tone": "NO_TARGET"},
                    ]
                },
            },
        ],
        task_id="TASK-int",
    )
    assert result["schema_version"] == "5.3-reg.1"
    assert result["taxonomy_version"] == "5.3-tax.2"
    assert result["created_by"] == "IntegrationService"
    assert result["source_variant"] == "B"
    kinds = {item["match_kind"] for item in result["entries"]}
    assert "numeric" in kinds
    assert "not_comparable" in kinds or "thematic_only" in kinds or "numeric" in kinds
    schema = json.loads((Path("schemas/integration_result.schema.json")).read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(result)
    compact = summarize_integration_result({**result, "entries": result["entries"] * 50}, entry_cap=40)
    assert compact["entries_truncated"] is True
    assert len(compact["entries"]) == 40


def test_run_generation_goes_through_integration(env, demo_project):
    project = demo_project["project"]
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].run_analysis(run["run_id"])
    assert env["orch"].get_run(run["run_id"])["status"] == "ANALYSIS"
    integration = env["orch"].run_integration(run["run_id"])
    assert env["orch"].get_run(run["run_id"])["status"] == "INTEGRATION"
    assert integration["result"]["created_by"] == "IntegrationService"
    generation = env["orch"].run_generation(run["run_id"])
    assert env["orch"].get_run(run["run_id"])["status"] in {"GENERATION", "CRITIQUE"} or generation.get("output")
    arts = env["db"].execute(
        "SELECT kind FROM artifacts WHERE run_id=? AND kind='integration_result'",
        (run["run_id"],),
    )
    assert arts
