from __future__ import annotations

import json
import time
from typing import Any

from app.providers.base import GenerationRequest, GenerationResponse, ModelProfile, ProviderError
from app.providers.mock_brain import generate_mock_output


class MockAdapter:
    """Детерминированный фиктивный адаптер без сети и ключей."""

    def __init__(self, profile: ModelProfile | None = None, script: dict[str, Any] | None = None):
        self.profile = profile or ModelProfile(
            id="mock",
            mode="MOCK",
            provider_kind="mock",
            base_url=None,
            model_id="mock-mahd-5.0",
            supports_json_schema=True,
            supports_seed=True,
        )
        self.script = script or {}
        self.calls: list[dict[str, Any]] = []

    def check_connection(self) -> dict[str, Any]:
        return {"ok": True, "mode": "MOCK", "network": False, "model_id": self.profile.model_id}

    def capabilities(self) -> dict[str, Any]:
        return {
            "json_schema": True,
            "seed": True,
            "usage": True,
            "network": False,
            "test_adapter": True,
        }

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        started = time.perf_counter()
        self.calls.append({"agent_id": request.agent_id, "task_id": request.task_id, "messages": request.messages})
        forced = self.script.get(request.task_id) or self.script.get(request.agent_id) or self.script.get("default")
        if isinstance(forced, dict) and forced.get("error"):
            err = forced["error"]
            raise ProviderError(err.get("message", "mock error"), err.get("status", "ERROR"), retryable=err.get("retryable", False), http_status=err.get("http_status"))
        envelope = request.extra.get("envelope")
        if envelope is None:
            # вход передаётся отдельным user-сообщением
            user = next((m["content"] for m in request.messages if m["role"] == "user"), "{}")
            envelope = json.loads(user)
        if isinstance(forced, dict) and "response" in forced:
            payload = forced["response"]
        elif isinstance(forced, str):
            payload = forced
        else:
            payload = generate_mock_output(envelope)
        if isinstance(payload, str):
            text = payload
            parsed = None
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                parsed = None
        else:
            parsed = payload
            text = json.dumps(payload, ensure_ascii=False)
        latency = int((time.perf_counter() - started) * 1000)
        usage = {"input_tokens": 100, "output_tokens": 80, "total_tokens": 180, "cost": None, "cost_status": "не определена"}
        return GenerationResponse(
            text=text,
            parsed_json=parsed if isinstance(parsed, dict) else None,
            model_id=self.profile.model_id,
            finish_reason="stop",
            usage=usage,
            latency_ms=latency,
            provider_request_id=f"mock-{request.task_id}",
            error_status=None,
            actual_config={
                "mode": "MOCK",
                "model_id": self.profile.model_id,
                "seed": request.seed,
                "temperature": request.temperature,
                "test_marker": True,
            },
            test_marker=True,
        )
