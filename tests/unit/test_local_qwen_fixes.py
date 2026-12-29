from __future__ import annotations

import json

import pytest

from app.agents.contracts import ContractLibrary
from app.orchestration.a03_batch import merge_a03_outputs, plan_a03_batches
from app.providers.base import GenerationRequest, ModelProfile, ProviderError
from app.providers.local import LocalAdapter
from tests.helpers_server import StubState, start_stub


def test_local_default_output_budget_and_think_strip(env, demo_project):
    orch = env["orch"]
    run = orch.create_run(
        demo_project["project"]["project_id"],
        provider_mode="LOCAL",
        profile={
            "id": "local-cli",
            "mode": "LOCAL",
            "provider_kind": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "model_id": "qwen3-14b-q5",
        },
    )
    profile = orch._profile(orch.get_run(run["run_id"]))
    assert profile.max_output_tokens >= 8192
    assert profile.supports_json_schema is True

    state = StubState()
    payload = {
        "schema_version": "5.3-reg.1",
        "agent_id": "A01",
        "run_id": "r",
        "task_id": "t",
        "status": "BLOCKED",
        "output": None,
        "limitations": ["stub"],
        "required_actions": ["stub"],
    }
    state.response_content = "<think>внутреннее рассуждение</think>\n" + json.dumps(payload, ensure_ascii=False)
    server, base = start_stub(state)
    try:
        adapter = LocalAdapter(
            ModelProfile(
                id="local",
                mode="LOCAL",
                provider_kind="openai_compatible",
                base_url=base,
                model_id="llama-local",
                max_output_tokens=8192,
                supports_json_schema=True,
            )
        )
        req = GenerationRequest(
            "r",
            "t",
            "A01",
            "llama-local",
            [{"role": "user", "content": "{}"}],
            ContractLibrary().compile_prompt("A01")["response_schema"],
            8192,
            5,
        )
        resp = adapter.generate(req)
        assert resp.parsed_json["status"] == "BLOCKED"
        assert state.last_body["max_tokens"] == 8192
        assert state.last_body["response_format"]["type"] == "json_schema"
    finally:
        server.shutdown()


def test_json_schema_fallback_but_not_on_context_overflow():
    state = StubState()
    state.reject_json_schema = True
    server, base = start_stub(state)
    try:
        adapter = LocalAdapter(
            ModelProfile(
                id="local",
                mode="LOCAL",
                provider_kind="openai_compatible",
                base_url=base,
                model_id="llama-local",
                supports_json_schema=True,
            )
        )
        schema = ContractLibrary().compile_prompt("A01")["response_schema"]
        req = GenerationRequest("r", "t", "A01", "llama-local", [{"role": "user", "content": "{}"}], schema, 100, 5)
        resp = adapter.generate(req)
        assert resp.parsed_json["status"] == "BLOCKED"
        assert [body["response_format"]["type"] for body in state.bodies] == ["json_schema", "json_object"]
    finally:
        server.shutdown()

    state = StubState()
    state.mode = "400"
    server, base = start_stub(state)
    try:
        adapter = LocalAdapter(
            ModelProfile(
                id="local",
                mode="LOCAL",
                provider_kind="openai_compatible",
                base_url=base,
                model_id="llama-local",
                supports_json_schema=True,
            )
        )
        schema = ContractLibrary().compile_prompt("A01")["response_schema"]
        req = GenerationRequest("r", "t", "A01", "llama-local", [{"role": "user", "content": "{}"}], schema, 100, 5)
        with pytest.raises(ProviderError) as exc:
            adapter.generate(req)
        assert exc.value.status == "CONTEXT"
        assert len(state.bodies) == 1
        assert state.bodies[0]["response_format"]["type"] == "json_schema"
    finally:
        server.shutdown()


def _media_envelope(n: int = 40) -> dict:
    evidence = []
    for i in range(n):
        evidence.append(
            {
                "evidence_id": f"E-{i:02d}",
                "source_id": "S-media",
                "locator": f"oko:{i}",
                "excerpt_or_value": ("статья " + str(i) + " ") * 80,
                "unit": None,
                "region": "Вологодская область",
                "period": "2024-01",
                "population": "корпус",
                "evidence_status": "TEXT_CLAIM",
                "origin_group": f"G-{i:02d}",
                "partition": "exploratory",
                "limitations": ["обезличено"],
                "measurement": None,
            }
        )
    return {
        "schema_version": "5.3-reg.1",
        "agent_id": "A03",
        "run_id": "r",
        "task_id": "t",
        "phase": "ANALYSIS",
        "passport": {
            "question": "q",
            "criterion": "c",
            "criterion_status": "draft",
            "scope": {
                "region": "Вологодская область",
                "period": "2024",
                "population": "корпус",
                "unit_of_analysis": "публикация",
                "level": "event",
            },
            "target_material": "справка",
            "mode": "M",
            "config": {"N": 12},
        },
        "evidence": evidence,
        "calculations": [],
        "artifacts": [],
        "reserved_ids": [f"OBS-{i}" for i in range(12)],
        "limits": {},
        "approved_source_ids": ["S-media"],
        "dataset_context": {
            "dataset_id": "d",
            "dataset_hash": "h",
            "source_variant": "B",
            "media_availability": "PRESENT",
            "ant_availability": "NOT_AVAILABLE",
            "stage": "INTRA_BLOCK",
            "block_ids": ["general"],
            "packet_id": "p",
            "manifest_hash": "m",
            "allowed_variable_ids": ["d:none"],
            "allowed_pair_ids": [],
            "allowed_family_ids": [],
            "holdout_authorized": False,
        },
    }


def test_a03_token_budget_packs_many_russian_articles():
    from app.orchestration.a03_batch import input_budget, plan_a03_batches, prompt_overhead_tokens, split_batch

    envelope = _media_envelope(40)
    for index, item in enumerate(envelope["evidence"]):
        item["excerpt_or_value"] = (
            f"Вологодская публикация {index}: https://example.invalid/news/{index} "
            + ("региональная повестка и социальный контекст. " * 12)
        )
        assert 400 <= len(item["excerpt_or_value"]) <= 900
    profile = ModelProfile(
        id="local",
        mode="LOCAL",
        provider_kind="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model_id="qwen3-14b-q5",
        max_output_tokens=8192,
        context_limit=24576,
        supports_json_schema=True,
        prompt_profile="full",
    )
    library = ContractLibrary()
    overhead = prompt_overhead_tokens(library, profile, envelope)
    budget = input_budget(profile)
    assert overhead < budget
    assert overhead < 8000
    batches = plan_a03_batches(envelope, profile, library)
    assert max(len(batch) for batch in batches) >= 15
    assert all(len(batch) > 1 for batch in batches)
    seen = [item["evidence_id"] for batch in batches for item in batch]
    assert seen == [item["evidence_id"] for item in envelope["evidence"]]
    halves = split_batch(batches[0])
    assert len(halves) == 2
    assert sum(len(part) for part in halves) == len(batches[0])


def test_a03_batches_keep_all_articles_and_merge_validates():
    envelope = _media_envelope(40)
    profile = ModelProfile(
        id="local",
        mode="LOCAL",
        provider_kind="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model_id="qwen",
        max_output_tokens=512,
        context_limit=2500,
        prompt_profile="full",
    )
    library = ContractLibrary()
    batches = plan_a03_batches(envelope, profile, library)
    seen = [item["evidence_id"] for batch in batches for item in batch]
    assert len(batches) > 1
    assert seen == [item["evidence_id"] for item in envelope["evidence"]]
    assert len(seen) == 40

    parts = []
    for index, batch in enumerate(batches, start=1):
        coding = []
        observations = []
        for item in batch:
            coding.append(
                {
                    "evidence_id": item["evidence_id"],
                    "origin_group": item["origin_group"],
                    "theme": "тема",
                    "rubric": "Погода, быт и прочие новости",
                    "target": "адресат",
                    "tone": "NEUTRAL",
                    "locator": item["locator"],
                    "rationale": "кодирование пакета",
                }
            )
            observations.append(
                {
                    "observation_id": f"OBS-{index}-{item['evidence_id']}",
                    "agent_id": "A03",
                    "text": "наблюдение пакета",
                    "evidence_ids": [item["evidence_id"]],
                    "calc_ids": [],
                    "scope": envelope["passport"]["scope"],
                    "limitations": ["пакет"],
                }
            )
        parts.append(
            {
                "schema_version": "5.3-reg.1",
                "agent_id": "A03",
                "run_id": "r",
                "task_id": "t",
                "status": "PARTIAL",
                "output": {
                    "observations": observations,
                    "coding": coding,
                    "calculation_requests": [],
                    "corpus_limits": ["пакетный разбор"],
                },
                "limitations": ["пакетный разбор"],
                "required_actions": ["сверить кодирование"],
            }
        )
    merged = merge_a03_outputs(parts, envelope)
    library.validate("A03", "output", merged)
    coded = {row["evidence_id"] for row in merged["output"]["coding"]}
    assert coded == {item["evidence_id"] for item in envelope["evidence"]}
    assert len(merged["output"]["coding"]) == 40
