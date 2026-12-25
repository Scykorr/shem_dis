from __future__ import annotations

import time
from typing import Any
from urllib.parse import urljoin

from app.providers.base import GenerationRequest, GenerationResponse, ModelProfile, ProviderError
from app.providers.http_client import (
    HttpJsonClient,
    assert_local_url,
    extract_json_object,
    parse_chat_completion,
    strip_think_blocks,
)
from app.providers.redact import redact_text

ERROR_DETAIL_LIMIT = 400


def extract_server_error_detail(response) -> str:
    detail = ""
    try:
        payload = response.json()
    except Exception:
        payload = None
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            detail = str(err.get("message") or err.get("error") or "")
        elif isinstance(err, str):
            detail = err
        elif payload.get("message"):
            detail = str(payload.get("message"))
    if not detail:
        detail = getattr(response, "text", "") or ""
    detail = redact_text(str(detail)).strip().replace("\r", " ").replace("\n", " ")
    if len(detail) > ERROR_DETAIL_LIMIT:
        detail = detail[:ERROR_DETAIL_LIMIT].rstrip() + "…"
    return detail


def is_context_overflow(detail: str) -> bool:
    text = (detail or "").lower()
    return "exceed_context_size" in text or ("exceed" in text and "context" in text)


def is_json_schema_rejection(detail: str) -> bool:
    text = (detail or "").lower()
    if is_context_overflow(text):
        return False
    markers = ("json_schema", "response_format", "structured", "schema")
    return any(marker in text for marker in markers)


def with_server_detail(prefix: str, response) -> str:
    detail = extract_server_error_detail(response)
    if detail:
        return f"{prefix}: {detail}"
    return prefix


class LocalAdapter:
    """LOCAL: Ollama или OpenAI-совместимый локальный сервер. Без внешней сети и без fallback."""

    def __init__(self, profile: ModelProfile):
        if profile.mode != "LOCAL":
            raise ProviderError("LocalAdapter принимает только режим LOCAL", "CONFIG")
        if not profile.base_url:
            raise ProviderError("Не задан base_url локального сервера", "CONFIG")
        assert_local_url(profile.base_url, profile.allowlisted_host)
        self.profile = profile
        timeout = float(profile.timeout_s or 180.0)
        self.profile.timeout_s = timeout
        self.client = HttpJsonClient(timeout_s=timeout, verify=True)

    def _url(self, path: str) -> str:
        base = self.profile.base_url.rstrip("/") + "/"
        return urljoin(base, path.lstrip("/"))

    def check_connection(self) -> dict[str, Any]:
        models = self._list_models()
        installed = self.profile.model_id in models or any(self.profile.model_id in m for m in models)
        if not models:
            raise ProviderError("Локальный сервер недоступен или не вернул список моделей", "UNAVAILABLE")
        if not installed:
            raise ProviderError(
                f"Модель {self.profile.model_id} не установлена локально. Переключение на EXTERNAL_API запрещено.",
                "MODEL_MISSING",
            )
        cloudish = [m for m in models if "cloud" in m.lower()]
        if any(self.profile.model_id == m and "cloud" in m.lower() for m in models):
            raise ProviderError("Выбран облачный маршрут; LOCAL это запрещает", "CLOUD_ROUTE")
        return {
            "ok": True,
            "mode": "LOCAL",
            "models": models,
            "model_installed": installed,
            "cloud_markers": cloudish,
            "base_url": self.profile.base_url,
        }

    def capabilities(self) -> dict[str, Any]:
        caps = {
            "json_schema": bool(self.profile.supports_json_schema),
            "seed": bool(self.profile.supports_seed),
            "usage": True,
            "network": "local_only",
            "provider_kind": self.profile.provider_kind,
        }
        # capability-check: пробный список моделей, без имитации неподтверждённых полей
        try:
            self._list_models()
            caps["connection"] = True
        except ProviderError:
            caps["connection"] = False
        return caps

    def _list_models(self) -> list[str]:
        urls = [self._url("models")]
        if self.profile.provider_kind == "ollama":
            root = self.profile.base_url.replace("/v1", "").rstrip("/") + "/api/tags"
            urls.append(root)
        last_error = None
        for url in urls:
            try:
                response = self.client.request(
                    "GET",
                    url,
                    local_mode=True,
                    allowlisted=self.profile.allowlisted_host,
                )
            except ProviderError as exc:
                last_error = exc
                continue
            if response.status_code >= 400:
                last_error = ProviderError(
                    f"Локальный сервер вернул HTTP {response.status_code}",
                    "HTTP",
                    http_status=response.status_code,
                )
                continue
            payload = response.json()
            names: list[str] = []
            if "data" in payload:
                names.extend(item.get("id") or item.get("name") for item in payload.get("data") or [])
            if "models" in payload:
                names.extend(item.get("name") or item.get("model") for item in payload.get("models") or [])
            return [n for n in names if n]
        raise last_error or ProviderError("Не удалось получить список локальных моделей", "UNAVAILABLE")

    def _post_chat(self, body: dict[str, Any]):
        return self.client.request(
            "POST",
            self._url("chat/completions"),
            headers={"Content-Type": "application/json"},
            json_body=body,
            local_mode=True,
            allowlisted=self.profile.allowlisted_host,
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        body: dict[str, Any] = {
            "model": request.model_id,
            "messages": request.messages,
            "max_tokens": request.max_output_tokens,
        }
        omitted: list[str] = []
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        else:
            omitted.append("top_p")
        if request.seed is not None and self.profile.supports_seed:
            body["seed"] = request.seed
        elif request.seed is not None:
            omitted.append("seed")
        used_json_schema = bool(request.json_schema and self.profile.supports_json_schema)
        if used_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "mahd_output", "schema": request.json_schema, "strict": True},
            }
        else:
            body["response_format"] = {"type": "json_object"}
            omitted.append("json_schema")
        started = time.perf_counter()
        timeout = float(request.timeout_s or self.profile.timeout_s or 180.0)
        self.client.timeout_s = timeout
        response = self._post_chat(body)
        detail = extract_server_error_detail(response) if response.status_code >= 400 else ""
        if (
            used_json_schema
            and response.status_code in {400, 422}
            and is_json_schema_rejection(detail)
        ):
            body["response_format"] = {"type": "json_object"}
            omitted.append("json_schema_fallback")
            response = self._post_chat(body)
        latency = int((time.perf_counter() - started) * 1000)
        if response.status_code == 429:
            raise ProviderError(
                with_server_detail("Локальный сервер вернул 429", response),
                "RATE_LIMIT",
                retryable=True,
                http_status=429,
            )
        if response.status_code in {401, 403}:
            raise ProviderError(
                with_server_detail("Ошибка доступа к локальному серверу", response),
                "AUTH",
                http_status=response.status_code,
            )
        if response.status_code >= 500:
            raise ProviderError(
                with_server_detail("Локальный сервер вернул 5xx", response),
                "SERVER",
                retryable=True,
                http_status=response.status_code,
            )
        if response.status_code >= 400:
            detail = extract_server_error_detail(response)
            status = "CONTEXT" if is_context_overflow(detail) else "HTTP"
            raise ProviderError(
                with_server_detail(f"Локальный запрос отклонён: HTTP {response.status_code}", response),
                status,
                http_status=response.status_code,
            )
        payload = response.json()
        text, finish, usage, request_id = parse_chat_completion(payload)
        text = strip_think_blocks(text)
        parsed = extract_json_object(text)
        usage_norm = None
        if isinstance(usage, dict):
            usage_norm = {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
        model_id = payload.get("model") or request.model_id
        return GenerationResponse(
            text=text,
            parsed_json=parsed,
            model_id=model_id,
            finish_reason=finish,
            usage=usage_norm,
            latency_ms=latency,
            provider_request_id=request_id,
            error_status=None,
            actual_config={
                "mode": "LOCAL",
                "base_url": self.profile.base_url,
                "model_id": model_id,
                "omitted_unsupported": omitted,
                "seed": body.get("seed", "не предоставлено"),
            },
        )
