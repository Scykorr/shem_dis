from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from app.data.classification import normalize_classification
from app.data.excel import read_xlsx_with_hyperlinks
from app.data.locale import parse_date, parse_number
from app.data.media import enrich_media_payload, load_block_dictionary
from app.data.pii import scan_rows
from app.data.reshape import mapping_sources, resolve_mapping_value, wide_to_long
from app.db import Database
from app.hashing import sha256_file, sha256_json
from app.ids import new_id, utcnow

STAT_REQUIRED = [
    "indicator_code",
    "indicator_name",
    "value",
    "unit",
    "region",
    "period_start",
    "period_end",
    "periodicity",
    "version",
    "source",
    "locator",
]

DATE_FIELDS = {
    "period_start",
    "period_end",
    "period",
    "date",
    "fieldwork_start",
    "fieldwork_end",
    "reference_start",
    "reference_end",
    "field_start",
    "field_end",
}


class ImportError_(ValueError):
    pass


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "isoformat"):
        try:
            parsed = parse_date(value)
            return parsed or str(value)
        except Exception:
            return str(value)
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            return str(value)
    return str(value)


def _stringify_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c) for c in out.columns]
    return out.where(pd.notna(out), "")


def read_table(path: Path) -> dict[str, pd.DataFrame]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return {"csv": pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")}
    if suffix == ".xlsx":
        tables = read_xlsx_with_hyperlinks(path)
        return {name: _stringify_frame(df) for name, df in tables.items()}
    if suffix == ".xls":
        book = pd.read_excel(path, sheet_name=None, dtype=str)
        return {name: df.fillna("") for name, df in book.items()}
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return {"json": pd.DataFrame(payload).astype(str)}
        if isinstance(payload, dict) and "records" in payload:
            return {"json": pd.DataFrame(payload["records"]).astype(str)}
        raise ImportError_("JSON должен быть массивом записей или объектом с полем records")
    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")
        return {"text": pd.DataFrame([{"text": text, "locator": path.name}])}
    raise ImportError_(f"Формат {suffix} не поддерживается для табличного импорта")


def preview_file(path: Path) -> dict[str, Any]:
    tables = read_table(path)
    sheets = []
    for name, df in tables.items():
        sample = df.head(8).astype(str).to_dict(orient="records")
        sheets.append(
            {
                "sheet": name,
                "columns": [str(c) for c in df.columns],
                "n_rows": int(len(df)),
                "sample": sample,
            }
        )
    return {"path": str(path), "sheets": sheets, "sha256": sha256_file(path)}


class DataManager:
    def __init__(self, db: Database, projects_dir: Path):
        self.db = db
        self.projects_dir = Path(projects_dir)

    def project_dir(self, project_id: str) -> Path:
        path = self.projects_dir / project_id
        path.mkdir(parents=True, exist_ok=True)
        (path / "originals").mkdir(exist_ok=True)
        (path / "normalized").mkdir(exist_ok=True)
        return path

    def import_source(
        self,
        *,
        project_id: str,
        file_path: Path,
        kind: str,
        title: str,
        mapping: dict[str, Any],
        locale: dict[str, str] | None = None,
        classification: str = "open_aggregated",
        provenance: str = "user_upload",
        license_or_access: str = "исследовательский доступ",
        sheet: str | None = None,
        wide_to_long_mode: bool = False,
        wide_id_columns: list[str] | None = None,
        wide_value_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        locale = locale or {"decimal": ".", "date_format": ""}
        classification = normalize_classification(classification)
        file_path = Path(file_path)
        original_hash = sha256_file(file_path)
        source_id = new_id("S")
        dest = self.project_dir(project_id) / "originals" / f"{source_id}{file_path.suffix.lower()}"
        shutil.copy2(file_path, dest)
        copied_hash = sha256_file(dest)
        if copied_hash != original_hash:
            raise ImportError_("Хеш копии исходника не совпал с оригиналом")

        tables = read_table(dest)
        sheet_name = sheet or next(iter(tables))
        if sheet_name not in tables:
            raise ImportError_(f"Лист {sheet_name} не найден")
        df = tables[sheet_name]
        if wide_to_long_mode:
            df = wide_to_long(df, id_columns=wide_id_columns, value_columns=wide_value_columns)
            df = _stringify_frame(df)
        preview_columns = [str(c) for c in df.columns]
        project_row = self.db.execute_one("SELECT passport_json, config_json FROM projects WHERE project_id = ?", (project_id,))
        project_ctx = None
        if project_row:
            project_ctx = {
                "passport": json.loads(project_row["passport_json"]),
                "config": json.loads(project_row["config_json"]),
            }
        block_dictionary = load_block_dictionary(project_ctx) if kind == "media" else {}

        normalized_rows: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        issues: list[str] = []
        seen_hashes: set[str] = set()
        duplicates = 0
        missing = 0
        mapped_rows_for_pii: list[dict[str, Any]] = []

        for idx, raw in enumerate(df.to_dict(orient="records"), start=2):
            mapped: dict[str, Any] = {}
            for target, source_col in mapping.items():
                mapped[target] = resolve_mapping_value(source_col, raw)
            # сохранить гиперссылки/исходные поля, если они не попали в маппинг
            for key, value in raw.items():
                mapped.setdefault(f"raw_{key}", value)
            row_issues: list[str] = []
            date_fmt = locale.get("date_format") or None
            for field in DATE_FIELDS:
                if field in mapped and mapped.get(field) not in (None, ""):
                    parsed = parse_date(mapped.get(field), date_fmt)
                    if parsed is None and field in {"period_start", "period_end", "fieldwork_start", "fieldwork_end"}:
                        row_issues.append(f"некорректная дата {field}")
                    elif parsed is not None:
                        mapped[field] = parsed
            if kind == "statistics":
                for field in STAT_REQUIRED:
                    if field not in mapping:
                        row_issues.append(f"нет маппинга поля {field}")
                value = parse_number(mapped.get("value"), locale.get("decimal", "."))
                if mapped.get("value") not in (None, "") and value is None:
                    row_issues.append("некорректное числовое значение")
                if value is None:
                    missing += 1
                mapped["value"] = value
                start = parse_date(mapped.get("period_start"), date_fmt)
                end = parse_date(mapped.get("period_end"), date_fmt)
                if mapped.get("period_start") and start is None:
                    row_issues.append("некорректная дата period_start")
                if mapped.get("period_end") and end is None:
                    row_issues.append("некорректная дата period_end")
                mapped["period_start"] = start or mapped.get("period_start")
                mapped["period_end"] = end or mapped.get("period_end")
                if start and end and start > end:
                    row_issues.append("несовпадающие/инвертированные периоды")
                if not mapped.get("unit"):
                    row_issues.append("неизвестная единица")
                if not mapped.get("region"):
                    row_issues.append("не указана территория")
            elif kind in {"sociology", "media"}:
                if "value" in mapped:
                    parsed_value = parse_number(mapped.get("value"), locale.get("decimal", "."))
                    if mapped.get("value") not in (None, "") and parsed_value is None and kind == "sociology":
                        # диапазон вроде 37..38 не является точечным значением
                        mapped["value_raw"] = mapped.get("value")
                    elif parsed_value is not None:
                        mapped["value"] = parsed_value
                    elif mapped.get("value") in (None, ""):
                        missing += 1
                        mapped["value"] = None
            mapped["_locator"] = mapped.get("locator") or f"{dest.name}:{idx}"
            mapped = {k: _json_safe(v) for k, v in mapped.items()}
            if kind == "media":
                mapped = enrich_media_payload(
                    mapped,
                    block_dictionary=block_dictionary,
                    date_format=locale.get("date_format") or None,
                )
            mapped_rows_for_pii.append(mapped)
            record_hash = sha256_json({k: mapped[k] for k in sorted(mapped) if not str(k).startswith("_") and not str(k).startswith("raw_")})
            origin_group = str(mapped.get("origin_group") or mapped.get("story_id") or record_hash[:16])
            if record_hash in seen_hashes:
                duplicates += 1
                excluded.append({"row": idx, "reason": "дубликат", "hash": record_hash})
                continue
            seen_hashes.add(record_hash)
            if row_issues:
                issues.extend([f"строка {idx}: {msg}" for msg in row_issues])
                if any("некоррект" in msg or "инвертир" in msg for msg in row_issues):
                    excluded.append({"row": idx, "reason": "; ".join(row_issues), "payload": mapped})
                    continue
            normalized_rows.append(
                {
                    "row_id": new_id("R"),
                    "record_hash": record_hash,
                    "origin_group": origin_group,
                    "payload": mapped,
                }
            )

        pii = scan_rows(mapped_rows_for_pii) if kind == "media" else {"pii_detected": False, "pii_types": [], "n_pii_rows": 0}
        if pii.get("pii_detected"):
            issues.append(
                "Обнаружены возможные ПДн (телефон/e-mail). Для внешней передачи укажите classification=restricted или personal."
            )
            if classification in {"open_aggregated", "open", "deidentified_aggregated"}:
                issues.append("Классификация источника не соответствует найденным ПДн; отправка во внешний API должна быть запрещена.")

        quality = {
            "n_input": int(len(df)),
            "n_normalized": len(normalized_rows),
            "n_excluded": len(excluded),
            "duplicates": duplicates,
            "missing_values": missing,
            "issues": issues,
            "excluded": excluded[:200],
            "columns": preview_columns,
            "original_sha256": original_hash,
            "sheet": sheet_name,
            "wide_to_long": wide_to_long_mode,
            "classification": classification,
            "mapping_sources": sorted(mapping_sources(mapping)),
            "pii": pii,
        }
        dataset_id = new_id("D")
        normalized_hash = sha256_json([r["payload"] for r in normalized_rows])
        norm_path = self.project_dir(project_id) / "normalized" / f"{dataset_id}.json"
        norm_path.write_text(json.dumps(normalized_rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sources(
                    source_id, project_id, kind, title, author_or_org, date, provenance,
                    source_url, source_hash, license_or_access, original_path, classification, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    project_id,
                    kind,
                    title,
                    None,
                    None,
                    provenance,
                    None,
                    original_hash,
                    license_or_access,
                    str(dest),
                    classification,
                    utcnow(),
                ),
            )
            conn.execute(
                """
                INSERT INTO datasets(
                    dataset_id, project_id, source_id, version, kind, original_hash, normalized_hash,
                    mapping_json, locale_json, quality_report_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    project_id,
                    source_id,
                    1,
                    kind,
                    original_hash,
                    normalized_hash,
                    json.dumps(mapping, ensure_ascii=False),
                    json.dumps(locale, ensure_ascii=False),
                    json.dumps(quality, ensure_ascii=False, default=str),
                    "normalized",
                    utcnow(),
                ),
            )
            for row in normalized_rows:
                conn.execute(
                    """
                    INSERT INTO dataset_rows(row_id, dataset_id, record_hash, origin_group, partition, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["row_id"],
                        dataset_id,
                        row["record_hash"],
                        row["origin_group"],
                        None,
                        json.dumps(row["payload"], ensure_ascii=False, default=str),
                    ),
                )
        return {
            "source_id": source_id,
            "dataset_id": dataset_id,
            "original_hash": original_hash,
            "normalized_hash": normalized_hash,
            "quality": quality,
            "n_rows": len(normalized_rows),
        }

    def approve_dataset(self, dataset_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("UPDATE datasets SET status = ? WHERE dataset_id = ?", ("approved", dataset_id))

    def load_rows(self, dataset_id: str) -> list[dict[str, Any]]:
        # Fetch without ORDER BY json_extract (no index); sort by locator in Python (O(N log N)).
        rows = self.db.execute(
            "SELECT * FROM dataset_rows WHERE dataset_id = ?",
            (dataset_id,),
        )
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            result.append(item)
        result.sort(
            key=lambda item: str(
                (item.get("payload") or {}).get("_locator")
                or (item.get("payload") or {}).get("locator")
                or item.get("row_id")
                or ""
            )
        )
        return result

    def project_classification(self, project_id: str) -> str:
        from app.data.classification import most_restrictive

        rows = self.db.execute("SELECT classification FROM sources WHERE project_id = ?", (project_id,))
        return most_restrictive([row["classification"] for row in rows])
