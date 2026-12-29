from __future__ import annotations

import json
from typing import Any

from app.db import Database
from app.hashing import sha256_json
from app.ids import new_id, utcnow


class SplitError(ValueError):
    pass


def assign_partitions(
    rows: list[dict[str, Any]],
    *,
    holdout_from: str | None = None,
    validation_from: str | None = None,
) -> list[dict[str, Any]]:
    """Разбиение по времени и origin_group. Связанные сюжеты не пересекают части."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["origin_group"], []).append(row)

    assigned: list[dict[str, Any]] = []
    for origin, items in groups.items():
        periods = []
        for item in items:
            payload = item["payload"]
            periods.append(str(payload.get("period_start") or payload.get("period") or payload.get("date") or ""))
        marker = max(periods) if periods else ""
        if holdout_from and marker >= holdout_from:
            part = "holdout"
        elif validation_from and marker >= validation_from:
            part = "validation"
        else:
            part = "exploratory"
        for item in items:
            clone = dict(item)
            clone["partition"] = part
            assigned.append(clone)

    hashes = {row["record_hash"] for row in assigned}
    if len(hashes) != len(assigned):
        raise SplitError("Обнаружены пересекающиеся хеши записей")
    parts = {"exploratory": set(), "validation": set(), "holdout": set()}
    origin_parts: dict[str, str] = {}
    for row in assigned:
        parts[row["partition"]].add(row["record_hash"])
        prev = origin_parts.get(row["origin_group"])
        if prev and prev != row["partition"]:
            raise SplitError("Связанный origin_group попал в разные части")
        origin_parts[row["origin_group"]] = row["partition"]
    if parts["exploratory"] & parts["holdout"] or parts["validation"] & parts["holdout"]:
        raise SplitError("Пересечение holdout с другими частями")
    return assigned


class SplitService:
    def __init__(self, db: Database):
        self.db = db

    def split_project(
        self,
        project_id: str,
        *,
        holdout_from: str | None = None,
        validation_from: str | None = None,
    ) -> dict[str, Any]:
        datasets = self.db.execute(
            "SELECT dataset_id FROM datasets WHERE project_id = ? AND status = 'approved'",
            (project_id,),
        )
        if not datasets:
            raise SplitError("Нет утверждённых датасетов")
        all_rows: list[dict[str, Any]] = []
        for ds in datasets:
            rows = self.db.execute("SELECT * FROM dataset_rows WHERE dataset_id = ?", (ds["dataset_id"],))
            for row in rows:
                item = dict(row)
                item["payload"] = json.loads(item.pop("payload_json"))
                all_rows.append(item)
        assigned = assign_partitions(all_rows, holdout_from=holdout_from, validation_from=validation_from)
        buckets = {"exploratory": [], "validation": [], "holdout": []}
        with self.db.transaction() as conn:
            for row in assigned:
                conn.execute(
                    "UPDATE dataset_rows SET partition = ? WHERE row_id = ?",
                    (row["partition"], row["row_id"]),
                )
                buckets[row["partition"]].append(row["record_hash"])
            split_id = new_id("SPL")
            payload = {
                "split_id": split_id,
                "project_id": project_id,
                "rules": {
                    "holdout_from": holdout_from,
                    "validation_from": validation_from,
                    "group_by": "origin_group",
                    "time_field": "period_start|period|date",
                },
                "exploratory_hash": sha256_json(sorted(buckets["exploratory"])),
                "validation_hash": sha256_json(sorted(buckets["validation"])),
                "holdout_hash": sha256_json(sorted(buckets["holdout"])),
                "counts": {k: len(v) for k, v in buckets.items()},
            }
            conn.execute(
                """
                INSERT INTO splits(
                    split_id, project_id, rules_json, exploratory_hash, validation_hash,
                    holdout_hash, created_at, approved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    split_id,
                    project_id,
                    json.dumps(payload["rules"], ensure_ascii=False),
                    payload["exploratory_hash"],
                    payload["validation_hash"],
                    payload["holdout_hash"],
                    utcnow(),
                    None,
                ),
            )
        return payload

    def approve_split(self, split_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("UPDATE splits SET approved_at = ? WHERE split_id = ?", (utcnow(), split_id))
