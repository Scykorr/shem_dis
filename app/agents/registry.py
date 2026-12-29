from __future__ import annotations

import json
import re
from typing import Any

from app.db import Database
from app.domain.scoring import compute_s, ranking_key
from app.ids import new_id, utcnow


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


class HypothesisRegistry:
    def __init__(self, db: Database):
        self.db = db

    def save_hypothesis(self, project_id: str, run_id: str, payload: dict[str, Any], state: str | None = None) -> None:
        state = state or payload.get("state") or "PROPOSED"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hypotheses(
                    hypothesis_id, version, run_id, project_id, parent_version, payload_json, state,
                    score, duplicate_of, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["hypothesis_id"],
                    payload["version"],
                    run_id,
                    project_id,
                    payload.get("parent_version"),
                    json.dumps(payload, ensure_ascii=False),
                    state,
                    None,
                    payload.get("duplicate_of"),
                    utcnow(),
                ),
            )

    def list_latest(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM hypotheses WHERE run_id = ? ORDER BY hypothesis_id, version", (run_id,))
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            prev = latest.get(item["hypothesis_id"])
            if prev is None or item["version"] >= prev["version"]:
                latest[item["hypothesis_id"]] = item
        return list(latest.values())

    def save_critique(self, run_id: str, payload: dict[str, Any]) -> None:
        active = any(f.get("severity") == "BLOCK" for f in payload.get("findings") or [])
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO critiques(
                    review_id, run_id, hypothesis_id, version, reviewer_role, payload_json, active_block, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["review_id"],
                    run_id,
                    payload["hypothesis_id"],
                    payload["version"],
                    payload["reviewer_role"],
                    json.dumps(payload, ensure_ascii=False),
                    1 if active else 0,
                    utcnow(),
                ),
            )

    def active_blocks(self, run_id: str, hypothesis_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM critiques WHERE run_id = ? AND active_block = 1"
        params: list[Any] = [run_id]
        if hypothesis_id:
            sql += " AND hypothesis_id = ?"
            params.append(hypothesis_id)
        rows = self.db.execute(sql, tuple(params))
        resolved = {
            r["review_id"]
            for r in self.db.execute("SELECT review_id FROM block_resolutions")
        }
        result = []
        for row in rows:
            if row["review_id"] in resolved:
                continue
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            result.append(item)
        return result

    def resolve_block(self, review_id: str, actor: str, actor_role: str, reason: str) -> None:
        if actor_role not in {"methodologist", "researcher", "A07"}:
            raise PermissionError("Снять BLOCK может только методолог или исследователь с документированным решением")
        if actor_role == "A11" or actor == "A11":
            raise PermissionError("Координатор не может снять BLOCK")
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO block_resolutions(resolution_id, review_id, actor, actor_role, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (new_id("RES"), review_id, actor, actor_role, reason, utcnow()),
            )
            conn.execute("UPDATE critiques SET active_block = 0 WHERE review_id = ?", (review_id,))

    def apply_score(self, run_id: str, score_payload: dict[str, Any]) -> float | None:
        value = compute_s(score_payload)
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE hypotheses SET score = ?
                WHERE run_id = ? AND hypothesis_id = ? AND version = ?
                """,
                (value, run_id, score_payload["hypothesis_id"], score_payload["version"]),
            )
        return value

    def admit(self, run_id: str, hypothesis_id: str, version: int, actor: str) -> None:
        blocks = self.active_blocks(run_id, hypothesis_id)
        if blocks:
            raise PermissionError("Активный BLOCK нельзя снять баллом или решением координатора")
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE hypotheses SET state = 'ADMITTED' WHERE run_id = ? AND hypothesis_id = ? AND version = ?",
                (run_id, hypothesis_id, version),
            )

    def set_state(self, run_id: str, hypothesis_id: str, version: int, state: str) -> None:
        if state == "FALSIFIED_WITHIN_TEST":
            # вызывающий код обязан проверить наличие достаточных данных
            pass
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE hypotheses SET state = ? WHERE run_id = ? AND hypothesis_id = ? AND version = ?",
                (state, run_id, hypothesis_id, version),
            )

    def find_duplicates(self, run_id: str) -> list[dict[str, Any]]:
        items = self.list_latest(run_id)
        seen: dict[str, str] = {}
        proposals = []
        for item in items:
            key = normalize_text(item["payload"].get("statement") or "")
            if key in seen:
                proposals.append(
                    {
                        "hypothesis_id": item["hypothesis_id"],
                        "duplicate_of": seen[key],
                        "reason": "совпадение нормализованного текста",
                    }
                )
            else:
                seen[key] = item["hypothesis_id"]
            # смысловой повтор по типу+переменным+механизму
        signatures: dict[str, str] = {}
        for item in items:
            payload = item["payload"]
            sig = json.dumps(
                {
                    "type": payload.get("type"),
                    "variables": payload.get("variables"),
                    "mechanism": normalize_text(payload.get("mechanism") or ""),
                    "implications": payload.get("discriminating_implications"),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            if sig in signatures and signatures[sig] != item["hypothesis_id"]:
                proposals.append(
                    {
                        "hypothesis_id": item["hypothesis_id"],
                        "duplicate_of": signatures[sig],
                        "reason": "смысловой повтор структуры переменных/механизма/следствий",
                    }
                )
            else:
                signatures[sig] = item["hypothesis_id"]
        return proposals

    def ranked(self, run_id: str) -> list[dict[str, Any]]:
        items = []
        for row in self.list_latest(run_id):
            payload = row["payload"]
            items.append(
                {
                    "hypothesis_id": row["hypothesis_id"],
                    "version": row["version"],
                    "state": row["state"],
                    "score": row["score"],
                    "empirical_testability": None,
                    "payload": payload,
                }
            )
        items.sort(key=ranking_key)
        return items
