from __future__ import annotations

import ipaddress
import json
import socket
from typing import Any
from urllib.parse import urlparse

import httpx

from app.providers.base import ProviderError
from app.providers.redact import redact_text

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_private_or_loopback(host: str) -> bool:
    if host in LOCAL_HOSTS:
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_loopback or ip.is_private:
            return True
    return False


def assert_local_url(url: str, allowlisted: list[str]) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ProviderError("Локальный URL должен быть http/https", "CONFIG")
    host = parsed.hostname or ""
    allowed = set(allowlisted) | LOCAL_HOSTS
    if host not in allowed and not _is_private_or_loopback(host):
        raise ProviderError(
            f"LOCAL запрещает адрес {host}: разрешены только loopback и явно одобренные внутренние адреса",
            "CONFIG",
        )
    if host not in allowed:
        raise ProviderError(f"Адрес {host} не входит в allowlist LOCAL", "CONFIG")


def assert_external_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ProviderError("EXTERNAL_API требует HTTPS", "CONFIG")
    host = parsed.hostname or ""
    if host in LOCAL_HOSTS or _is_private_or_loopback(host):
        raise ProviderError("EXTERNAL_API не использует локальный/внутренний адрес как внешний", "CONFIG")


class HttpJsonClient:
    def __init__(self, *, timeout_s: float, verify: bool = True, follow_redirects: bool = False):
        self.timeout_s = timeout_s
        self.verify = verify
        self.follow_redirects = follow_redirects

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        local_mode: bool = False,
        allowlisted: list[str] | None = None,
    ) -> httpx.Response:
        try:
            with httpx.Client(
                timeout=self.timeout_s,
                verify=self.verify,
                follow_redirects=False,
            ) as client:
                response = client.request(method, url, headers=headers, json=json_body)
                if response.is_redirect:
                    location = response.headers.get("location", "")
                    if local_mode:
                        try:
                            assert_local_url(location, allowlisted or list(LOCAL_HOSTS))
                        except ProviderError as exc:
                            raise ProviderError(
                                "LOCAL отклонил перенаправление на внешний адрес",
                                "REDIRECT",
                            ) from exc
                    raise ProviderError("Перенаправления отключены", "REDIRECT")
                return response
        except httpx.TimeoutException as exc:
            raise ProviderError("Тайм-аут запроса к модели", "TIMEOUT", retryable=True) from exc
        except httpx.NetworkError as exc:
            raise ProviderError(f"Сетевая ошибка: {redact_text(str(exc))}", "NETWORK", retryable=True) from exc


def parse_chat_completion(payload: dict[str, Any]) -> tuple[str, str | None, dict[str, Any] | None, str | None]:
    choices = payload.get("choices") or []
    text = ""
    finish = None
    if choices:
        message = choices[0].get("message") or {}
        text = message.get("content") or ""
        finish = choices[0].get("finish_reason")
    usage = payload.get("usage")
    request_id = payload.get("id")
    return text, finish, usage, request_id


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None
