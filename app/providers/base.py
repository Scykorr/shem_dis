from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ModelProfile:
    id: str
    mode: str
    provider_kind: str
    base_url: str | None
    model_id: str
    secret_ref: str | None = None
    temperature: float | None = 0.0
    top_p: float | None = None
    max_output_tokens: int = 2000
    context_limit: int = 8192
    timeout_s: float = 180.0
    max_retries: int = 2
    supports_json_schema: bool = False
    supports_seed: bool = False
    pricing: dict[str, float] | None = None
    allowlisted_host: list[str] = field(default_factory=lambda: ["127.0.0.1", "localhost", "::1"])
    prompt_version: str = "5.0-reg.1"
    prompt_profile: str = "full"
    seed: int | None = None


@dataclass
class GenerationRequest:
    run_id: str
    task_id: str
    agent_id: str
    model_id: str
    messages: list[dict[str, str]]
    json_schema: dict[str, Any] | None
    max_output_tokens: int
    timeout_s: float
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResponse:
    text: str
    parsed_json: dict[str, Any] | None
    model_id: str
    finish_reason: str | None
    usage: dict[str, Any] | None
    latency_ms: int | None
    provider_request_id: str | None
    error_status: str | None
    actual_config: dict[str, Any]
    test_marker: bool = False


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: str, retryable: bool = False, http_status: int | None = None):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.http_status = http_status


class ModelProvider(Protocol):
    def check_connection(self) -> dict[str, Any]:
        ...

    def capabilities(self) -> dict[str, Any]:
        ...

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        ...
