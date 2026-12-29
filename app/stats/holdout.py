from __future__ import annotations

from typing import Any

import pandas as pd


class HoldoutFilterError(ValueError):
    pass


def _plan_filters(plan: dict[str, Any]) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    mapping = plan.get("variable_mapping") or {}
    params = plan.get("params") or {}
    for key in ("indicator_code", "variable", "kind", "unit", "region"):
        if mapping.get(key) not in (None, ""):
            filters[key] = mapping[key]
        elif params.get(key) not in (None, ""):
            filters[key] = params[key]
        elif plan.get(key) not in (None, ""):
            filters[key] = plan[key]
    extra = plan.get("filters") or {}
    if isinstance(extra, dict):
        filters.update({k: v for k, v in extra.items() if v not in (None, "")})
    return filters


def isolate_holdout_frame(records: list[dict[str, Any]], plan: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.DataFrame(records) if records else pd.DataFrame()
    filters = _plan_filters(plan)
    applied = {}
    if frame.empty:
        return frame, {"filters": filters, "reason": "пустой holdout"}

    data = frame.copy()
    for key, value in filters.items():
        column = key
        if column not in data.columns and key == "variable" and "indicator_code" in data.columns:
            column = "indicator_code"
        if column not in data.columns and key == "indicator_code" and "variable" in data.columns:
            column = "variable"
        if column in data.columns:
            data = data[data[column].astype(str) == str(value)]
            applied[column] = value

    unit_col = "unit" if "unit" in data.columns else None
    indicator_col = "indicator_code" if "indicator_code" in data.columns else ("variable" if "variable" in data.columns else None)
    units = sorted({str(u) for u in data[unit_col].dropna().unique() if str(u) not in {"", "None"}}) if unit_col else []
    indicators = (
        sorted({str(u) for u in data[indicator_col].dropna().unique() if str(u) not in {"", "None"}})
        if indicator_col
        else []
    )

    if len(units) > 1:
        raise HoldoutFilterError(
            "Holdout содержит разнородные единицы измерения "
            f"({', '.join(units)}). Укажите indicator_code/variable/unit в плане; смешивать ряды нельзя."
        )
    if len(indicators) > 1 and not applied:
        raise HoldoutFilterError(
            "Holdout содержит несколько показателей без фильтра плана. "
            "Задайте indicator_code или variable, иначе расчёт будет смешивать несоизмеримые ряды."
        )
    if data.empty:
        raise HoldoutFilterError("После фильтрации плана в holdout не осталось сопоставимых строк")
    return data, {"filters": applied, "units": units, "indicators": indicators, "n": int(len(data))}
