from __future__ import annotations

import json
from typing import Any

from app.audit.log import AuditLog
from app.db import Database
from app.ids import new_id, utcnow

DEFAULT_CONFIG = {
    "N": 12,
    "K": 3,
    "max_cycles": 2,
    "max_retries": 2,
    "max_parallel": 1,
    "schema_version": "5.1-reg.1",
    "source_variant": "A",
}


class ProjectService:
    def __init__(self, db: Database, audit: AuditLog):
        self.db = db
        self.audit = audit

    def create(self, passport: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        project_id = passport.get("project_id") or new_id("P")
        now = utcnow()
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        passport = {**passport, "project_id": project_id}
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO projects(project_id, title, status, created_at, updated_at, archived_at, clone_of, passport_json, config_json)
                VALUES (?, ?, 'active', ?, ?, NULL, NULL, ?, ?)
                """,
                (
                    project_id,
                    passport.get("title") or "Без названия",
                    now,
                    now,
                    json.dumps(passport, ensure_ascii=False),
                    json.dumps(cfg, ensure_ascii=False),
                ),
            )
        self.audit.record(actor="researcher", action="project.create", object_id=project_id, project_id=project_id)
        return self.get(project_id)

    def get(self, project_id: str) -> dict[str, Any]:
        row = self.db.execute_one("SELECT * FROM projects WHERE project_id = ?", (project_id,))
        if not row:
            raise KeyError(project_id)
        item = dict(row)
        item["passport"] = json.loads(item.pop("passport_json"))
        item["config"] = json.loads(item.pop("config_json"))
        return item

    def list(self, include_archived: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT * FROM projects"
        if not include_archived:
            sql += " WHERE status != 'archived'"
        sql += " ORDER BY updated_at DESC"
        result = []
        for row in self.db.execute(sql):
            item = dict(row)
            item["passport"] = json.loads(item.pop("passport_json"))
            item["config"] = json.loads(item.pop("config_json"))
            result.append(item)
        return result

    def clone(self, project_id: str) -> dict[str, Any]:
        src = self.get(project_id)
        passport = dict(src["passport"])
        passport["title"] = passport.get("title", "") + " (клон)"
        passport.pop("project_id", None)
        cloned = self.create(passport, src["config"])
        with self.db.transaction() as conn:
            conn.execute("UPDATE projects SET clone_of = ? WHERE project_id = ?", (project_id, cloned["project_id"]))
        self.audit.record(actor="researcher", action="project.clone", object_id=cloned["project_id"], project_id=cloned["project_id"])
        return self.get(cloned["project_id"])

    def archive(self, project_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE projects SET status = 'archived', archived_at = ?, updated_at = ? WHERE project_id = ?",
                (utcnow(), utcnow(), project_id),
            )
        self.audit.record(actor="researcher", action="project.archive", object_id=project_id, project_id=project_id, reason="архивирование не удаляет журнал")
        return self.get(project_id)

    def export_project(self, project_id: str) -> dict[str, Any]:
        project = self.get(project_id)
        sources = [dict(r) for r in self.db.execute("SELECT source_id, kind, title, source_hash, classification FROM sources WHERE project_id = ?", (project_id,))]
        return {"project": project, "sources": sources, "schema_version": "5.1-reg.1"}
