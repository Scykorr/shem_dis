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


def _stage_of(calc: dict[str, Any]) -> str:
    params = calc.get("params") or {}
    return str(params.get("stage") or "")


def _prefer_media_frequency(calculations: list[dict[str, Any]]) -> dict[str, Any] | None:
    media = [item for item in calculations if item.get("method_id") == "media_frequency"]
    if not media:
        return None
    post = [item for item in media if _stage_of(item) == "post_a03"]
    return (post or media)[-1]


def _strip_media_coding(calc: dict[str, Any]) -> dict[str, Any]:
    item = dict(calc)
    params = dict(item.get("params") or {})
    params.pop("coding", None)
    item["params"] = params
    return item


def summarize_media_frequency(calc: dict[str, Any]) -> dict[str, Any]:
    """Keep A03 batch prompts small: only corpus counts and date range, not full tables."""
    item = _strip_media_coding(calc)
    summary = ((item.get("result") or {}).get("summary") or {})
    item["result"] = {
        "summary": {
            "publications_count": summary.get("publications_count"),
            "unique_stories_count": summary.get("unique_stories_count"),
            "date_min": summary.get("date_min"),
            "date_max": summary.get("date_max"),
            "coded_count": summary.get("coded_count"),
            "coverage_pct": summary.get("coverage_pct"),
            "stage": summary.get("stage") or _stage_of(calc),
        }
    }
    item["warnings"] = ["Сводка media_frequency без полных таблиц."]
    item["assumptions"] = ["publications_count отделён от unique_stories_count"]
    return item


def dedupe_media_frequency_for_prompt(calc: dict[str, Any]) -> dict[str, Any]:
    """Drop prompt-only duplicates; SQLite and export keep the full calculation."""
    item = _strip_media_coding(calc)
    result = dict(item.get("result") or {})
    result.pop("time_series", None)
    result.pop("period_x_tone", None)
    item["result"] = result
    return item


def _scope_calculations(
    calculations: list[dict[str, Any]],
    packet_limit: int,
    agent_id: str,
) -> list[dict[str, Any]]:
    other = [item for item in calculations if item.get("method_id") != "media_frequency"]
    preferred = _prefer_media_frequency(calculations)
    reserved: list[dict[str, Any]] = []
    if preferred and agent_id not in {"A01", "A02"}:
        if agent_id == "A03":
            reserved = [summarize_media_frequency(preferred)]
        else:
            reserved = [dedupe_media_frequency_for_prompt(preferred)]
    room = max(0, packet_limit - len(reserved))
    return reserved + other[:room]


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
                        "block_ids": ["general"],
                        "pair_id": None,
                        "family_id": None,
                        "partition": row["partition_used"] if row["partition_used"] in {"exploratory", "validation", "holdout", "reference"} else "exploratory",
                        "coverage": None,
                        "multiplicity_method": None,
                        "diagnostics": [],
                    }
                )
        artifacts = list(extra_artifacts or [])
        if agent_id == "A03":
            artifacts.append(self._media_profile(project["project_id"], include_holdout, packet_limit))
            evidence = self.evidence.list_for_packet(
                project["project_id"],
                kinds=["media"],
                include_holdout=include_holdout,
                limit=1_000_000,
                stratified=False,
            )
        envelope = {
            "schema_version": "5.1-reg.1",
            "agent_id": agent_id,
            "run_id": run["run_id"],
            "task_id": task_id,
            "phase": phase,
            "passport": self.passport_envelope(project, run),
            "evidence": evidence,
            "calculations": _scope_calculations(calculations, packet_limit, agent_id),
            "artifacts": artifacts,
            "reserved_ids": reserved_ids or [new_id("ID") for _ in range(3)],
            "limits": {
                "remaining_tokens": (run.get("budget") or {}).get("remaining_tokens"),
                "packet_limit": packet_limit,
            },
            "approved_source_ids": self.evidence.approved_source_ids(project["project_id"]),
            "dataset_context": self._dataset_context(project, run, evidence, phase, include_holdout),
        }
        self.library.validate(agent_id, "input", envelope)
        return envelope

    def _dataset_context(self, project, run, evidence, phase, include_holdout) -> dict[str, Any]:
        passport = project.get("passport") or {}
        config = project.get("config") or {}
        variant = passport.get("source_variant") or config.get("source_variant") or "A"
        media_rows = self.db.execute(
            "SELECT COUNT(*) AS n FROM evidence WHERE project_id=? AND kind='media'",
            (project["project_id"],),
        )
        media_present = bool(media_rows and media_rows[0]["n"])
        variable_ids = []
        for item in evidence:
            measurement = item.get("measurement") or {}
            vid = measurement.get("variable_id")
            if vid and vid not in variable_ids:
                variable_ids.append(vid)
        if not variable_ids:
            variable_ids = [f"{project['project_id']}:none"]
        stage = "INTRA_BLOCK" if phase == "ANALYSIS" else "GENERAL"
        holdout_authorized = bool(include_holdout and phase in {"TESTING", "FINAL_VERIFY"})
        ctx = {
            "dataset_id": passport.get("dataset_id") or project["project_id"],
            "dataset_hash": run.get("data_hash") or project["project_id"],
            "source_variant": variant if variant in {"A", "B", "V"} else "A",
            "media_availability": "PRESENT" if media_present else "ABSENT",
            "ant_availability": "NOT_AVAILABLE",
            "stage": stage,
            "block_ids": ["general"],
            "packet_id": f"{run['run_id']}:{phase}",
            "manifest_hash": run.get("prompt_hash") or "manifest",
            "allowed_variable_ids": variable_ids,
            "allowed_pair_ids": [],
            "allowed_family_ids": [],
            "holdout_authorized": holdout_authorized,
        }
        return ctx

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
