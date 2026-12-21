from __future__ import annotations

from datetime import datetime
from typing import Any


def parse_number(value: Any, decimal: str = ".") -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value != value:  # NaN
            return None
        return float(value)
    text = str(value).strip()
    if text == "" or text.lower() in {"na", "n/a", "null", "none", "-", "нд", "нет данных"}:
        return None
    if decimal == ",":
        text = text.replace(" ", "").replace(".", "").replace(",", ".")
    else:
        text = text.replace(" ", "").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def parse_date(value: Any, fmt: str | None = None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    candidates = [fmt] if fmt else []
    candidates += ["%Y-%m-%d", "%d.%m.%Y", "%Y/%m/%d", "%Y-%m", "%Y"]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return datetime.strptime(text, candidate).date().isoformat()
        except ValueError:
            continue
    return None
