from __future__ import annotations

import json
from typing import Any

from app.db import Database
from app.ids import new_id

TEXT_KEYS = ("text", "title", "headline", "summary", "excerpt", "indicator_name", "name")
INDICATOR_KEYS = ("indicator_name", "indicator", "metric", "indicator_code", "name")


def format_tabular_excerpt(payload: dict[str, Any], value: Any) -> str | int | float:
    """Label a numeric table cell so two series cannot be confused in agent packets."""
    indicator = None
    for key in INDICATOR_KEYS:
        item = payload.get(key)
        if isinstance(item, str) and item.strip():
            indicator = item.strip()
            break
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            indicator = str(item)
            break
    unit = payload.get("unit")
    unit_text = str(unit).strip() if unit not in (None, "") else ""
    value_text = str(value).strip()
    if indicator and unit_text:
        return f"{indicator}: {value_text} {unit_text}"
    if indicator:
        return f"{indicator}: {value_text}"
    if unit_text:
        return f"{value_text} {unit_text}"
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else value_text


def normalize_excerpt(value: Any) -> str | int | float | None:
    """Keep packet excerpt_or_value within string | number | null without dropping the record."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in {"{", "["}:
            try:
                return normalize_excerpt(json.loads(stripped))
            except json.JSONDecodeError:
                return value
        return value
    if isinstance(value, dict):
        if not value:
            return None
        for key in TEXT_KEYS:
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                return item
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                return item
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, list):
        if not value:
            return None
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


class EvidenceStore:
    def __init__(self, db: Database):
        self.db = db

    def materialize_from_datasets(self, project_id: str, region_fallback: str, population: str) -> int:
        datasets = self.db.execute(
            "SELECT * FROM datasets WHERE project_id = ? AND status = 'approved'", (project_id,)
        )
        created = 0
        with self.db.transaction() as conn:
            for ds in datasets:
                rows = conn.execute(
                    "SELECT * FROM dataset_rows WHERE dataset_id = ?", (ds["dataset_id"],)
                ).fetchall()
                for row in rows:
                    payload = json.loads(row["payload_json"])
                    evidence_id = new_id("E")
                    value = payload.get("value")
                    if value is None:
                        excerpt = payload.get("text") or payload.get("indicator_name") or json.dumps(
                            payload, ensure_ascii=False
                        )
                    else:
                        excerpt = format_tabular_excerpt(payload, value)
                    period = str(
                        payload.get("period")
                        or payload.get("period_start")
                        or payload.get("date")
                        or payload.get("Дата публикации")
                        or "не указан"
                    )
                    conn.execute(
                        """
                        INSERT INTO evidence(
                            evidence_id, project_id, source_id, dataset_id, locator, excerpt_or_value,
                            unit, region, period, population, evidence_status, origin_group, partition,
                            limitations_json, kind
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            evidence_id,
                            project_id,
                            ds["source_id"],
                            ds["dataset_id"],
                            str(payload.get("_locator") or payload.get("locator") or row["row_id"]),
                            str(normalize_excerpt(excerpt)) if normalize_excerpt(excerpt) is not None else None,
                            payload.get("unit"),
                            str(payload.get("region") or region_fallback),
                            period,
                            payload.get("population") or population,
                            payload.get("evidence_status")
                            or ("statistical_measurement" if ds["kind"] == "statistics" else "TEXT_CLAIM"),
                            row["origin_group"],
                            row["partition"] or "exploratory",
                            json.dumps(["нормализованная запись"], ensure_ascii=False),
                            ds["kind"],
                        ),
                    )
                    created += 1
        return created

    def list_for_packet(
        self,
        project_id: str,
        *,
        kinds: list[str] | None = None,
        include_holdout: bool = False,
        limit: int = 40,
        stratified: bool = False,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM evidence WHERE project_id = ?"
        params: list[Any] = [project_id]
        if not include_holdout:
            sql += " AND partition != 'holdout'"
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(kinds)
        sql += " ORDER BY period, evidence_id"
        rows = self.db.execute(sql, tuple(params))
        if stratified and len(rows) > limit:
            step = max(1, len(rows) // limit)
            rows = rows[::step][:limit]
        else:
            rows = rows[:limit]
        result = []
        for row in rows:
            item = dict(row)
            raw = item["excerpt_or_value"]
            excerpt: Any = raw
            try:
                parsed = json.loads(raw) if raw is not None else None
                excerpt = parsed
            except (TypeError, json.JSONDecodeError):
                try:
                    excerpt = float(raw) if raw is not None and raw.replace(".", "", 1).isdigit() else raw
                except Exception:
                    excerpt = raw
            excerpt = normalize_excerpt(excerpt)
            value_status = "MISSING" if excerpt in (None, "") else "OBSERVED"
            measurement = None
            if item["kind"] in {"statistics", "sociology"}:
                measurement = {
                    "variable_id": item.get("variable_id") or f"{item['project_id']}:{item['evidence_id']}",
                    "block_id": item.get("block_id") or "general",
                    "period_kind": item.get("period_kind") or "unspecified",
                    "reference_start": item["period"] if item["period"] and item["period"] != "не указан" else None,
                    "reference_end": None,
                    "field_start": None,
                    "field_end": None,
                    "comparison_basis": None,
                    "scale": item["unit"] or "unspecified",
                    "denominator": None,
                    "source_version": "imported",
                    "lineage_id": item["origin_group"],
                    "n_base": None,
                    "n_analyzed": None,
                    "value_status": value_status,
                }
                if value_status == "MISSING":
                    excerpt = None
            result.append(
                {
                    "evidence_id": item["evidence_id"],
                    "source_id": item["source_id"],
                    "locator": item["locator"],
                    "excerpt_or_value": excerpt,
                    "unit": item["unit"],
                    "region": item["region"],
                    "period": item["period"],
                    "population": item["population"],
                    "evidence_status": item["evidence_status"],
                    "origin_group": item["origin_group"],
                    "partition": item["partition"],
                    "limitations": json.loads(item["limitations_json"]),
                    "measurement": measurement,
                }
            )
        return result

    def approved_source_ids(self, project_id: str) -> list[str]:
        rows = self.db.execute("SELECT source_id FROM sources WHERE project_id = ?", (project_id,))
        return [row["source_id"] for row in rows]
