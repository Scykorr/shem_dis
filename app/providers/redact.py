from __future__ import annotations

import re
from typing import Any

SECRET_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "token",
    "secret",
    "password",
    "MAHD_EXTERNAL_API_KEY",
}
BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
KEY_RE = re.compile(r"(sk-[A-Za-z0-9]{8,})")


def redact_text(text: str) -> str:
    text = BEARER_RE.sub(r"\1***", text)
    text = KEY_RE.sub("sk-***", text)
    return text


def redact_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if str(key).lower() in {k.lower() for k in SECRET_KEYS} or "secret" in str(key).lower():
                out[key] = "***"
            else:
                out[key] = redact_secrets(item)
        return out
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value
