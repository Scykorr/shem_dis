from __future__ import annotations

import os

import pytest

from app.providers.base import GenerationRequest, ModelProfile, ProviderError
from app.providers.external import ExternalAdapter
from app.providers.local import LocalAdapter
from app.providers.mock import MockAdapter
from tests.helpers_server import StubState, start_stub


def test_mock_no_network():
    adapter = MockAdapter()
    assert adapter.check_connection()["network"] is False
    env = {
        "schema_version": "5.0-reg.1",
        "agent_id": "A01",
        "run_id": "r",
        "task_id": "t",
        "phase": "ANALYSIS",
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
                "evidence_id": "E1",
                "source_id": "S1",
                "locator": "f:2",
                "excerpt_or_value": 12,
                "unit": "ед.",
                "region": "R",
                "period": "2024",
                "population": "agg",
                "evidence_status": "statistical_measurement",
                "origin_group": "G1",
                "partition": "exploratory",
                "limitations": ["синтетика"],
            }
        ],
        "calculations": [],
        "artifacts": [],
        "reserved_ids": ["OBS-1"],
        "limits": {},
        "approved_source_ids": ["S1"],
    }
    req = GenerationRequest("r", "t", "A01", "mock", [{"role": "user", "content": "{}"}], None, 100, 5, extra={"envelope": env})
    resp = adapter.generate(req)
    assert resp.test_marker is True
    assert resp.parsed_json["status"] in {"OK", "PARTIAL"}


def test_local_adapter_against_stub():
    state = StubState()
    server, base = start_stub(state)
    try:
        profile = ModelProfile(
            id="local",
            mode="LOCAL",
            provider_kind="openai_compatible",
            base_url=base,
            model_id="llama-local",
            supports_json_schema=False,
        )
        adapter = LocalAdapter(profile)
        conn = adapter.check_connection()
        assert conn["ok"] is True
        req = GenerationRequest("r", "t", "A01", "llama-local", [{"role": "user", "content": "{}"}], None, 50, 5)
        resp = adapter.generate(req)
        assert resp.parsed_json["status"] == "BLOCKED"
        assert resp.usage["input_tokens"] == 11
    finally:
        server.shutdown()


def test_local_missing_model_no_fallback():
    state = StubState()
    state.models = ["other"]
    server, base = start_stub(state)
    try:
        profile = ModelProfile(id="local", mode="LOCAL", provider_kind="ollama", base_url=base, model_id="missing")
        adapter = LocalAdapter(profile)
        with pytest.raises(ProviderError) as exc:
            adapter.check_connection()
        assert exc.value.status == "MODEL_MISSING"
        assert "EXTERNAL" in str(exc.value)
    finally:
        server.shutdown()


def test_local_rejects_external_url():
    profile = ModelProfile(
        id="local",
        mode="LOCAL",
        provider_kind="openai_compatible",
        base_url="https://api.openai.com/v1",
        model_id="x",
    )
    with pytest.raises(ProviderError):
        LocalAdapter(profile)


def test_external_forbidden_packet_and_retries(monkeypatch):
    state = StubState()
    server, base = start_stub(state)
    try:
        monkeypatch.setenv("MAHD_EXTERNAL_API_KEY", "sk-test-secret-key-123")
        profile = ModelProfile(
            id="ext",
            mode="EXTERNAL_API",
            provider_kind="openai_chat",
            base_url="https://api.example.com/v1",
            model_id="gpt-test",
            secret_ref="MAHD_EXTERNAL_API_KEY",
            timeout_s=0.3,
            max_retries=2,
        )
        adapter = ExternalAdapter.__new__(ExternalAdapter)
        adapter.profile = profile
        from app.providers.http_client import HttpJsonClient

        adapter.client = HttpJsonClient(timeout_s=0.3, verify=True)
        # переназначаем URL на локальный stub только внутри теста обработки статусов
        adapter.profile.base_url = base.replace("/v1", "") + "/v1"
        req = GenerationRequest(
            "r",
            "t",
            "A01",
            "gpt-test",
            [{"role": "user", "content": "{}"}],
            None,
            20,
            0.3,
            extra={"classification": "personal", "transfer_confirmed": True},
        )
        with pytest.raises(ProviderError) as exc:
            adapter.generate(req)
        assert exc.value.status == "FORBIDDEN_PACKET"
        assert state.calls == 0

        state.mode = "401"
        req.extra = {"classification": "open_aggregated", "transfer_confirmed": True}
        with pytest.raises(ProviderError) as exc:
            adapter.generate(req)
        assert exc.value.status == "AUTH"

        state.mode = "429"
        with pytest.raises(ProviderError) as exc:
            adapter.generate(req)
        assert exc.value.retryable is True
    finally:
        server.shutdown()
        os.environ.pop("MAHD_EXTERNAL_API_KEY", None)
