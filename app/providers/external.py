from __future__ import annotations

import os
import time
from typing import Any
from urllib.parse import urljoin

from app.providers.base import GenerationRequest, GenerationResponse, ModelProfile, ProviderError
from app.providers.http_client import (
    HttpJsonClient,
    assert_external_url,
    extract_json_object,
    parse_chat_completion,
)
from app.providers.redact import redact_text

FORBIDDEN_CLASSES = {"personal", "confidential", "unknown", "restricted"}


class ExternalAdapter:
    def __init__(self, profile: ModelProfile, *, allow_network: bool):
        if profile.mode != "EXTERNAL_API":
            raise ProviderError("ExternalAdapter принимает только EXTERNAL_API", "CONFIG")
        if not allow_network:
            raise ProviderError("Внешние запросы запрещены конфигурацией", "NETWORK_DISABLED")
        if not profile.base_url:
            raise ProviderError("Не задан base_url внешнего API", "CONFIG")
        assert_external_url(profile.base_url)
        self.profile = profile
        self.client = HttpJsonClient(timeout_s=profile.timeout_s, verify=True)

    def _secret(self) -> str:
        ref = self.profile.secret_ref or "MAHD_EXTERNAL_API_KEY"
        value = os.environ.get(ref)
        if not value:
            raise ProviderError(f"Секрет {ref} не задан в переменных среды", "AUTH")
        return value

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._secret()}",
        }

    def check_connection(self) -> dict[str, Any]:
        url = urljoin(self.profile.base_url.rstrip("/") + "/", "models")
        response = self.client.request("GET", url, headers=self._headers())
        if response.status_code in {401, 403}:
            raise ProviderError("Внешний API отклонил ключ", "AUTH", http_status=response.status_code)
        if response.status_code >= 400:
            raise ProviderError(
                f"Проверка внешнего API не удалась: HTTP {response.status_code}",
                "HTTP",
                http_status=response.status_code,
            )
        payload = response.json()
        models = [item.get("id") for item in payload.get("data") or [] if item.get("id")]
        return {"ok": True, "mode": "EXTERNAL_API", "models_available": bool(models), "model_id": self.profile.model_id}

    def capabilities(self) -> dict[str, Any]:
        caps = {
            "json_schema": False,
            "seed": False,
            "usage": False,
            "network": "external",
            "checked": False,
        }
        try:
            probe = self.check_connection()
            caps["checked"] = True
            caps["connection"] = probe.get("ok")
            # Не имитируем неподтверждённые возможности: json_schema/seed остаются False,
            # пока отдельный тестовый вызов не подтвердит поддержку.
            caps["json_schema"] = bool(self.profile.supports_json_schema)
            caps["seed"] = bool(self.profile.supports_seed)
            caps["usage"] = True
        except ProviderError as exc:
            caps["error"] = redact_text(str(exc))
            caps["connection"] = False
        return caps

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        classification = (request.extra or {}).get("classification")
        confirmed = bool((request.extra or {}).get("transfer_confirmed"))
        if classification in FORBIDDEN_CLASSES or classification is None:
            raise ProviderError("Запрещённый или неклассифицированный пакет не отправляется", "FORBIDDEN_PACKET")
        if not confirmed:
            raise ProviderError("Передача внешнему API требует подтверждения пользователя", "CONFIRMATION")
        body: dict[str, Any] = {
            "model": request.model_id,
            "messages": request.messages,
            "max_tokens": request.max_output_tokens,
        }
        omitted = []
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if self.profile.supports_json_schema and request.json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "mahd_output", "schema": request.json_schema},
            }
        else:
            body["response_format"] = {"type": "json_object"}
            omitted.append("json_schema")
        if request.seed is not None and self.profile.supports_seed:
            body["seed"] = request.seed
        else:
            omitted.append("seed")
        url = urljoin(self.profile.base_url.rstrip("/") + "/", "chat/completions")
        started = time.perf_counter()
        response = self.client.request("POST", url, headers=self._headers(), json_body=body)
        latency = int((time.perf_counter() - started) * 1000)
        if response.status_code == 429:
            raise ProviderError("Внешний API вернул 429", "RATE_LIMIT", retryable=True, http_status=429)
        if response.status_code in {401, 403}:
            raise ProviderError("Ошибка доступа внешнего API", "AUTH", http_status=response.status_code)
        if response.status_code >= 500:
            raise ProviderError("Внешний API вернул 5xx", "SERVER", retryable=True, http_status=response.status_code)
        if response.status_code >= 400:
            raise ProviderError(f"Внешний запрос отклонён: HTTP {response.status_code}", "HTTP", http_status=response.status_code)
        payload = response.json()
        text, finish, usage, request_id = parse_chat_completion(payload)
        parsed = extract_json_object(text)
        usage_norm = None
        cost = None
        cost_status = "не определена"
        if isinstance(usage, dict):
            usage_norm = {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
            if self.profile.pricing and usage_norm["input_tokens"] is not None and usage_norm["output_tokens"] is not None:
                cost = (
                    usage_norm["input_tokens"] * self.profile.pricing.get("input_per_1k", 0) / 1000
                    + usage_norm["output_tokens"] * self.profile.pricing.get("output_per_1k", 0) / 1000
                )
                cost_status = "рассчитана"
            usage_norm["cost"] = cost
            usage_norm["cost_status"] = cost_status
        return GenerationResponse(
            text=text,
            parsed_json=parsed,
            model_id=payload.get("model") or request.model_id,
            finish_reason=finish,
            usage=usage_norm,
            latency_ms=latency,
            provider_request_id=request_id,
            error_status=None,
            actual_config={
                "mode": "EXTERNAL_API",
                "base_url": self.profile.base_url,
                "model_id": payload.get("model") or request.model_id,
                "omitted_unsupported": omitted,
                "seed": body.get("seed", "не предоставлено"),
            },
        )
