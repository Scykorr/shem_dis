from __future__ import annotations

from datetime import date, datetime, time, timedelta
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


def _from_datetime(value: datetime | date) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    return value.isoformat()


def parse_date(value: Any, fmt: str | None = None) -> str | None:
    """Нормализует даты, включая Excel datetime и ISO со временем."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return _from_datetime(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return None
    # pandas.Timestamp / numpy datetime64
    if hasattr(value, "to_pydatetime"):
        try:
            return _from_datetime(value.to_pydatetime())
        except Exception:
            pass
    if hasattr(value, "item") and not isinstance(value, (str, bytes, int, float)):
        try:
            return parse_date(value.item(), fmt)
        except Exception:
            pass
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Excel serial date (days since 1899-12-30)
        if 20000 <= float(value) <= 80000:
            base = datetime(1899, 12, 30) + timedelta(days=float(value))
            return base.date().isoformat()
        return None

    text = str(value).strip()
    if not text or text.lower() in {"nat", "nan", "none", "null"}:
        return None

    candidates = [fmt] if fmt else []
    candidates += [
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S%z",
        "%d.%m.%Y",
        "%d.%m.%Y %H:%M:%S",
        "%Y/%m/%d",
        "%Y-%m",
        "%Y",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return datetime.strptime(text, candidate).date().isoformat()
        except ValueError:
            continue

    iso = text.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(iso).date().isoformat()
    except ValueError:
        pass
    # "2020-01-01 00:00:00+00:00" already handled; also drop timezone suffix manually
    if " " in text:
        head = text.split(" ", 1)[0]
        if head != text:
            return parse_date(head, fmt)
    if "T" in text:
        head = text.split("T", 1)[0]
        if head != text:
            return parse_date(head, fmt)
    return None


def month_bounds(period: str) -> tuple[str | None, str | None]:
    parsed = parse_date(period)
    if not parsed:
        return None, None
    start = datetime.strptime(parsed[:10], "%Y-%m-%d").date()
    if len(str(period).strip()) == 7 or str(period).strip().count("-") == 1:
        if start.month == 12:
            end = date(start.year, 12, 31)
        else:
            end = date(start.year, start.month + 1, 1) - timedelta(days=1)
        return date(start.year, start.month, 1).isoformat(), end.isoformat()
    return parsed, parsed
