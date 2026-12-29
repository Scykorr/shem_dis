from __future__ import annotations

import json
from typing import Any

from app.db import Database
from app.ids import new_id, utcnow
from app.providers.redact import redact_secrets


class AuditLog:
    def __init__(self, db: Database):
        self.db = db

    def record(
        self,
        *,
        actor: str,
        action: str,
        object_id: str | None = None,
        run_id: str | None = None,
        project_id: str | None = None,
        old_hash: str | None = None,
        new_hash: str | None = None,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> str:
        event_id = new_id("EVT")
        safe_details = redact_secrets(details or {})
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO audit_events(
                    event_id, timestamp, actor, action, object_id, run_id, project_id,
                    old_hash, new_hash, reason, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    utcnow(),
                    actor,
                    action,
                    object_id,
                    run_id,
                    project_id,
                    old_hash,
                    new_hash,
                    reason,
                    json.dumps(safe_details, ensure_ascii=False),
                ),
            )
        return event_id

    def list_events(
        self,
        *,
        run_id: str | None = None,
        project_id: str | None = None,
        agent_id: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM audit_events WHERE 1=1"
        params: list[Any] = []
        if run_id:
            sql += " AND run_id = ?"
            params.append(run_id)
        if project_id:
            sql += " AND project_id = ?"
            params.append(project_id)
        sql += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self.db.execute(sql, tuple(params))
        events = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(item.pop("details_json") or "{}")
            if agent_id and item["details"].get("agent_id") != agent_id:
                continue
            events.append(item)
        return events
