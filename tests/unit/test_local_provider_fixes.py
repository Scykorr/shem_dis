from __future__ import annotations

import json

import pytest

from app.providers.base import GenerationRequest, ModelProfile, ProviderError
from app.providers.gateway import ModelGateway, dumps_prompt_json
from app.providers.local import LocalAdapter
from tests.helpers_server import StubState, start_stub


def test_local_http_400_includes_redacted_server_error():
    state = StubState()
    state.mode = "400"
    server, base = start_stub(state)
    try:
        profile = ModelProfile(
            id="local",
            mode="LOCAL",
            provider_kind="openai_compatible",
            base_url=base,
            model_id="llama-local",
            timeout_s=5,
        )
        adapter = LocalAdapter(profile)
        req = GenerationRequest("r", "t", "A01", "llama-local", [{"role": "user", "content": "{}"}], None, 50, 5)
        with pytest.raises(ProviderError) as exc:
            adapter.generate(req)
        message = str(exc.value)
        assert exc.value.status == "CONTEXT"
        assert "HTTP 400" in message
        assert "request (16460 tokens) exceeds the available context size (16384 tokens)" in message
        assert "sk-" not in message
    finally:
        server.shutdown()


def test_timeout_retries_are_not_multiplied(env, demo_project, monkeypatch):
    calls = {"n": 0}

    def boom(self, request):
        calls["n"] += 1
        raise ProviderError("Тайм-аут запроса к модели", "TIMEOUT", retryable=True)

    monkeypatch.setattr(LocalAdapter, "generate", boom)
    orch = env["orch"]
    project_id = demo_project["project"]["project_id"]
    run = orch.create_run(
        project_id,
        mode="M",
        provider_mode="LOCAL",
        profile={
            "id": "local",
            "mode": "LOCAL",
            "provider_kind": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "model_id": "my-qwen:latest",
            "timeout_s": 180,
            "max_retries": 2,
            "prompt_profile": "full",
            "supports_json_schema": False,
        },
    )
    orch.approve_data(run["run_id"])
    orch.transition(run["run_id"], "ANALYSIS")
    with pytest.raises(Exception):
        orch.execute_agent(run["run_id"], "A01", "ANALYSIS")
    # engine: 1 initial + 2 retries; gateway no longer multiplies TIMEOUT
    assert calls["n"] == 3
    profile = orch._profile(orch.get_run(run["run_id"]))
    assert profile.timeout_s == 180


def test_prompt_json_is_compact_and_lossless():
    packet = json.loads(
        open("contracts/tests/A01.example.input.json", encoding="utf-8").read()
    )
    pretty = json.dumps(packet, ensure_ascii=False, indent=2)
    compact = dumps_prompt_json(packet)
    assert json.loads(compact) == packet
    assert json.loads(compact) == json.loads(pretty)
    assert compact == json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
    assert len(compact) < len(pretty)
    gateway = ModelGateway()
    profile = ModelProfile(id="m", mode="MOCK", provider_kind="mock", base_url=None, model_id="mock")
    # envelope serialization used by the gateway must stay compact
    messages_content = dumps_prompt_json(packet)
    assert json.loads(messages_content)["evidence"][0]["evidence_id"] == "E-demo-1"
    assert gateway.library.compile_prompt("A01", profile.prompt_profile)["profile"] == "full"
