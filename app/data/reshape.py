from __future__ import annotations

from typing import Any

import pandas as pd

from app.data.locale import month_bounds, parse_date

ID_COLUMNS = {
    "period",
    "year",
    "month",
    "region",
    "record_id",
    "locator",
}


def resolve_mapping_value(spec: Any, raw: dict[str, Any]) -> Any:
    if isinstance(spec, dict) and "$const" in spec:
        return spec["$const"]
    if isinstance(spec, str) and spec.startswith("$const:"):
        return spec.split(":", 1)[1]
    if spec in (None, ""):
        return ""
    return raw.get(spec, "")


def mapping_sources(mapping: dict[str, Any]) -> set[str]:
    sources = set()
    for spec in mapping.values():
        if isinstance(spec, dict) and "$const" in spec:
            continue
        if isinstance(spec, str) and spec.startswith("$const:"):
            continue
        if isinstance(spec, str) and spec:
            sources.add(spec)
    return sources


def wide_to_long(
    df: pd.DataFrame,
    *,
    id_columns: list[str] | None = None,
    value_columns: list[str] | None = None,
) -> pd.DataFrame:
    columns = [str(c) for c in df.columns]
    ids = id_columns or [c for c in columns if c in ID_COLUMNS or c.startswith("source_")]
    values = value_columns or [c for c in columns if c not in ids]
    if not values:
        raise ValueError("Для wide_to_long не найдены столбцы показателей")
    work = df.copy()
    work.columns = columns
    long = work.melt(id_vars=ids, value_vars=values, var_name="indicator_code", value_name="value")
    long["indicator_name"] = long["indicator_code"]
    periods = []
    starts = []
    ends = []
    for _, row in long.iterrows():
        period = str(row.get("period") or "")
        if not period and row.get("year") and row.get("month"):
            period = f"{int(float(row['year'])):04d}-{int(float(row['month'])):02d}"
        start, end = month_bounds(period) if period else (None, None)
        if start is None and row.get("year"):
            year = str(row.get("year"))
            start, end = f"{year}-01-01", f"{year}-12-31"
            period = period or year
        periods.append(period)
        starts.append(start)
        ends.append(end)
    long["period"] = periods
    long["period_start"] = starts
    long["period_end"] = ends
    long["periodicity"] = "month"
    if "region" not in long.columns:
        long["region"] = ""
    long["unit"] = long.get("unit", "")
    long["version"] = "1"
    long["source"] = long["indicator_code"]
    long["locator"] = [
        f"wide:{period}:{code}" for period, code in zip(long["period"], long["indicator_code"])
    ]
    return long
