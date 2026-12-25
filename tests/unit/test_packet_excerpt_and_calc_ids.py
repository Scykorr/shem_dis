from __future__ import annotations

import json

from app.agents.validator import ApplicationValidationError, validate_output_application
from app.data.evidence import normalize_excerpt
from app.providers.gateway import ModelGateway
from app.providers.base import ModelProfile


def test_normalize_media_dict_excerpt_and_a03_packet(env, demo_project):
    project = demo_project["project"]
    env["db"].execute(
        """
        INSERT INTO sources(source_id, project_id, kind, title, provenance, source_hash, license_or_access, original_path, classification, created_at)
        VALUES ('S-media', ?, 'media', 'oko', 'test', 'hash', 'open', 'oko.xlsx', 'open_aggregated', '2026-01-01')
        """,
        (project["project_id"],),
    )
    payload = {"title": "Заголовок без поля text", "url": "https://example.invalid/1"}
    env["db"].execute(
        """
        INSERT INTO evidence(
            evidence_id, project_id, source_id, dataset_id, locator, excerpt_or_value,
            unit, region, period, population, evidence_status, origin_group, partition,
            limitations_json, kind
        ) VALUES (?, ?, 'S-media', NULL, 'oko:79', ?, NULL, ?, '2024-01', 'корпус', 'TEXT_CLAIM', 'G-79', 'exploratory', ?, 'media')
        """,
        (
            "E-media-79",
            project["project_id"],
            json.dumps(payload, ensure_ascii=False),
            project["passport"]["scope"]["region"],
            json.dumps(["обезличено"], ensure_ascii=False),
        ),
    )
    assert normalize_excerpt(payload) == "Заголовок без поля text"
    assert normalize_excerpt({}) is None
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    packet = env["orch"].packets.build(
        project=env["projects"].get(project["project_id"]),
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A03",
        phase="ANALYSIS",
        task_id="t-media",
    )
    item = next(row for row in packet["evidence"] if row["evidence_id"] == "E-media-79")
    assert item["excerpt_or_value"] == "Заголовок без поля text"
    assert isinstance(item["excerpt_or_value"], str)
    env["orch"].library.validate("A03", "input", packet)


def test_prompt_lists_available_calc_ids_and_rejects_foreign_ids(env, demo_project):
    project = demo_project["project"]
    run = env["orch"].create_run(project["project_id"])
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    packet = env["orch"].packets.build(
        project=env["projects"].get(project["project_id"]),
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A02",
        phase="ANALYSIS",
        task_id="t-calc",
    )
    gateway = ModelGateway(env["orch"].library)
    profile = ModelProfile(id="m", mode="MOCK", provider_kind="mock", base_url=None, model_id="mock")
    captured = {}

    class Probe:
        def generate(self, request):
            captured["system"] = request.messages[0]["content"]
            from app.providers.mock import MockAdapter

            return MockAdapter(profile).generate(request)

    gateway.build_provider = lambda *args, **kwargs: Probe()
    gateway.generate_structured(profile=profile, envelope=packet, budget={})
    assert "available_calc_ids: []" in captured["system"]
    assert "CALC-req-" not in captured["system"]
    assert "1234567890" not in captured["system"]

    bad = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A02",
        "run_id": packet["run_id"],
        "task_id": packet["task_id"],
        "status": "PARTIAL",
        "output": {
            "observations": [
                {
                    "observation_id": "OBS-1",
                    "agent_id": "A02",
                    "text": "наблюдение",
                    "evidence_ids": [packet["evidence"][0]["evidence_id"]] if packet["evidence"] else [],
                    "calc_ids": ["CALC-req-1718592401"],
                    "scope": packet["passport"]["scope"],
                    "limitations": ["нет расчёта"],
                }
            ],
            "measurement_checks": ["проверка"],
            "calculation_requests": [
                {
                    "request_id": "CALC-req-1718592401",
                    "method_id": "descriptive",
                    "variable_refs": ["value"],
                    "params": {},
                    "filters": {},
                    "assumptions": ["описание"],
                    "purpose": "описать ряд",
                    "block_ids": ["general"],
                    "pair_id": None,
                    "family_id": None,
                    "partition": "exploratory",
                    "comparison_basis": None,
                }
            ],
        },
        "limitations": ["нет готовых расчётов"],
        "required_actions": ["выполнить запрос"],
    }
    if not packet["evidence"]:
        bad["output"]["observations"][0]["evidence_ids"] = []
        bad["output"]["observations"][0]["calc_ids"] = ["H-320009333010"]
    try:
        validate_output_application(env["orch"].library, packet, bad)
        raised = False
    except ApplicationValidationError as exc:
        raised = True
        assert "calc_id" in str(exc)
        assert "CALC-req-1718592401" in str(exc) or "H-320009333010" in str(exc)
    assert raised

    ok = json.loads(json.dumps(bad))
    ok["output"]["observations"][0]["calc_ids"] = []
    if not ok["output"]["observations"][0]["evidence_ids"]:
        return
    validate_output_application(env["orch"].library, packet, ok)
