from __future__ import annotations

import json
from typing import Any

from app.agents.contracts import ContractLibrary
from app.data.evidence import EvidenceStore
from app.db import Database
from app.domain.fsm import can_open_holdout
from app.ids import new_id


KIND_BY_ROLE = {
    "A01": ["statistics"],
    "A02": ["sociology"],
    "A03": ["media"],
    "A04": ["literature"],
}


class PacketBuilder:
    def __init__(self, db: Database, library: ContractLibrary):
        self.db = db
        self.library = library
        self.evidence = EvidenceStore(db)

    def passport_envelope(self, project: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        passport = project["passport"]
        scope = passport.get("scope") or {
            "region": passport.get("region") or "не указан",
            "period": passport.get("period") or "не указан",
            "population": passport.get("population") or "агрегат",
            "unit_of_analysis": passport.get("unit_of_analysis") or "агрегат",
            "level": passport.get("level") or "aggregate",
        }
        return {
            "question": passport.get("question") or passport.get("research_question") or "не указан",
            "criterion": passport.get("criterion") or "описание",
            "criterion_status": passport.get("criterion_status") or "draft",
            "scope": scope,
            "target_material": passport.get("target_material") or "аналитическая справка",
            "mode": run["mode"],
            "config": project["config"],
        }

    def build(
        self,
        *,
        project: dict[str, Any],
        run: dict[str, Any],
        agent_id: str,
        phase: str,
        task_id: str,
        extra_artifacts: list[dict[str, Any]] | None = None,
        reserved_ids: list[str] | None = None,
        packet_limit: int = 40,
    ) -> dict[str, Any]:
        include_holdout = can_open_holdout(run["status"]) and phase in {"TESTING", "FINAL_VERIFY"}
        include_holdout_calcs = can_open_holdout(run["status"])
        kinds = KIND_BY_ROLE.get(agent_id)
        evidence = self.evidence.list_for_packet(
            project["project_id"],
            kinds=kinds,
            include_holdout=include_holdout,
            limit=packet_limit,
        )
        # A05–A10 may see mixed exploratory evidence, still without holdout until allowed
        if agent_id in {"A05", "A06", "A07", "A08", "A09", "A10"}:
            evidence = self.evidence.list_for_packet(
                project["project_id"],
                kinds=None,
                include_holdout=include_holdout,
                limit=packet_limit,
            )
        if agent_id == "A11":
            evidence = []
        calculations = []
        if agent_id != "A11":
            rows = self.db.execute(
                "SELECT * FROM calculations WHERE project_id = ? ORDER BY created_at",
                (project["project_id"],),
            )
            for row in rows:
                if not include_holdout_calcs and row["partition_used"] == "holdout":
                    continue
                calculations.append(
                    {
                        "calc_id": row["calc_id"],
                        "dataset_hash": row["dataset_hash"],
                        "method_id": row["method_id"],
                        "params": json.loads(row["params_json"]),
                        "filters": json.loads(row["filters_json"]),
                        "n": row["n"],
                        "assumptions": json.loads(row["assumptions_json"]),
                        "result": json.loads(row["result_json"]),
                        "warnings": json.loads(row["warnings_json"]),
                        "software_version": row["software_version"],
                        "script_hash": row["script_hash"],
                        "status": row["status"],
                    }
                )
        artifacts = list(extra_artifacts or [])
        if agent_id == "A03":
            artifacts.append(self._media_profile(project["project_id"], include_holdout, packet_limit))
            evidence = self.evidence.list_for_packet(
                project["project_id"],
                kinds=["media"],
                include_holdout=include_holdout,
                limit=packet_limit,
                stratified=True,
            )
        envelope = {
            "schema_version": "5.0-reg.1",
            "agent_id": agent_id,
            "run_id": run["run_id"],
            "task_id": task_id,
            "phase": phase,
            "passport": self.passport_envelope(project, run),
            "evidence": evidence,
            "calculations": calculations[:packet_limit],
            "artifacts": artifacts,
            "reserved_ids": reserved_ids or [new_id("ID") for _ in range(3)],
            "limits": {
                "remaining_tokens": (run.get("budget") or {}).get("remaining_tokens"),
                "packet_limit": packet_limit,
            },
            "approved_source_ids": self.evidence.approved_source_ids(project["project_id"]),
        }
        self.library.validate(agent_id, "input", envelope)
        return envelope

    def _media_profile(self, project_id: str, include_holdout: bool, packet_limit: int) -> dict[str, Any]:
        rows = self.evidence.list_for_packet(
            project_id,
            kinds=["media"],
            include_holdout=include_holdout,
            limit=100000,
        )
        by_month: dict[str, int] = {}
        by_source: dict[str, int] = {}
        by_origin: dict[str, int] = {}
        for item in rows:
            month = str(item.get("period") or "")[:7]
            by_month[month] = by_month.get(month, 0) + 1
            by_source[item.get("source_id") or ""] = by_source.get(item.get("source_id") or "", 0) + 1
            by_origin[item.get("origin_group") or ""] = by_origin.get(item.get("origin_group") or "", 0) + 1
        top_sources = sorted(by_source.items(), key=lambda kv: kv[1], reverse=True)[:10]
        top_stories = sorted(by_origin.items(), key=lambda kv: kv[1], reverse=True)[:10]
        return {
            "kind": "media_profile",
            "artifact_id": f"MEDIA-{project_id}",
            "version": 1,
            "payload": {
                "n_total": len(rows),
                "packet_limit": packet_limit,
                "by_month": by_month,
                "top_sources": [{"source_id": k, "n": v} for k, v in top_sources],
                "top_origin_groups": [{"origin_group": k, "n": v} for k, v in top_stories],
                "note": "Сводка построена по всему разрешённому корпусу; в evidence передана стратифицированная выборка.",
            },
        }
