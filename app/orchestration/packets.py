from __future__ import annotations

import json
from collections import Counter, defaultdict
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

# Bounded tables for downstream LLM packets (A04+). Full calc stays in SQLite/exports.
MEDIA_PROMPT_TOP_THEMES = 20
MEDIA_PROMPT_TOP_PERIODS = 24
MEDIA_PROMPT_TOP_SOURCES = 15
CODING_SAMPLE_RATIONALE_CHARS = 240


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


def _top_rows_by_count(rows: list[dict[str, Any]], *, limit: int, count_key: str = "publications_count") -> list[dict[str, Any]]:
    if not isinstance(rows, list) or len(rows) <= limit:
        return list(rows or [])
    ranked = sorted(rows, key=lambda row: (-int(row.get(count_key) or 0), str(row.get("name") or row.get("period") or row.get("theme") or "")))
    return ranked[:limit]


def dedupe_media_frequency_for_prompt(calc: dict[str, Any]) -> dict[str, Any]:
    """Drop prompt-only duplicates and cap free-text tables; SQLite/export keep the full calculation."""
    item = _strip_media_coding(calc)
    result = dict(item.get("result") or {})
    result.pop("time_series", None)
    result.pop("period_x_tone", None)
    warnings = list(item.get("warnings") or [])
    if isinstance(result.get("by_theme"), list) and len(result["by_theme"]) > MEDIA_PROMPT_TOP_THEMES:
        result["by_theme_total"] = len(result["by_theme"])
        result["by_theme"] = _top_rows_by_count(result["by_theme"], limit=MEDIA_PROMPT_TOP_THEMES)
        result["by_theme_truncated"] = True
        warnings.append(f"by_theme усечён до {MEDIA_PROMPT_TOP_THEMES} для LLM-пакета.")
    if isinstance(result.get("by_period"), list) and len(result["by_period"]) > MEDIA_PROMPT_TOP_PERIODS:
        result["by_period_total"] = len(result["by_period"])
        result["by_period"] = _top_rows_by_count(result["by_period"], limit=MEDIA_PROMPT_TOP_PERIODS)
        result["by_period"].sort(key=lambda row: str(row.get("period") or ""))
        result["by_period_truncated"] = True
        warnings.append(f"by_period усечён до {MEDIA_PROMPT_TOP_PERIODS} для LLM-пакета.")
    if isinstance(result.get("by_source"), list) and len(result["by_source"]) > MEDIA_PROMPT_TOP_SOURCES:
        result["by_source_total"] = len(result["by_source"])
        result["by_source"] = _top_rows_by_count(result["by_source"], limit=MEDIA_PROMPT_TOP_SOURCES)
        result["by_source_truncated"] = True
        warnings.append(f"by_source усечён до {MEDIA_PROMPT_TOP_SOURCES} для LLM-пакета.")
    item["result"] = result
    if warnings:
        item["warnings"] = warnings
    return item


def summarize_a03_coding(coding: list[dict[str, Any]], *, sample_size: int = 40) -> dict[str, Any]:
    """Aggregate A03 coding for downstream LLM packets. Full coding stays in SQLite/artifacts/exports."""
    tones: Counter[str] = Counter()
    rubrics: Counter[str] = Counter()
    stances: Counter[str] = Counter()
    themes: Counter[str] = Counter()
    for row in coding:
        tones[str(row.get("tone") or "UNASSIGNED")] += 1
        rubrics[str(row.get("rubric") or "Не указана")] += 1
        stance = str(row.get("stance") or "").strip()
        if stance:
            stances[stance] += 1
        theme = str(row.get("theme") or "").strip()
        if theme:
            themes[theme] += 1

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in coding:
        key = (str(row.get("rubric") or ""), str(row.get("tone") or ""))
        buckets[key].append(row)
    for key in buckets:
        buckets[key].sort(key=lambda item: str(item.get("evidence_id") or ""))

    sample: list[dict[str, Any]] = []
    keys = sorted(buckets)
    cursor = 0
    target = min(max(0, sample_size), len(coding))
    while len(sample) < target and keys:
        key = keys[cursor % len(keys)]
        bucket = buckets[key]
        if bucket:
            row = bucket.pop(0)
            sample.append(
                {
                    "evidence_id": row.get("evidence_id"),
                    "origin_group": row.get("origin_group"),
                    "rubric": row.get("rubric"),
                    "theme": row.get("theme"),
                    "tone": row.get("tone"),
                    "stance": row.get("stance"),
                    "target": row.get("target"),
                    "locator": row.get("locator"),
                    "rationale": str(row.get("rationale") or "")[:CODING_SAMPLE_RATIONALE_CHARS],
                }
            )
        if not bucket:
            keys = [item for item in keys if buckets[item]]
            cursor = 0
            continue
        cursor += 1

    summary = {
        "coded_count": len(coding),
        "tone_distribution": dict(sorted(tones.items())),
        "rubric_distribution": dict(sorted(rubrics.items())),
        "stance_distribution": dict(sorted(stances.items())),
        "top_themes": [{"theme": theme, "n": n} for theme, n in themes.most_common(MEDIA_PROMPT_TOP_THEMES)],
        "limitations": [
            "Полный coding A03 сохранён в артефакте прогона, SQLite и экспортах; в LLM-пакет передана агрегированная сводка и стратифицированная выборка.",
        ],
        "sample_size": len(sample),
        "sample": sample,
    }
    return summary


def compact_a03_payload_for_prompt(payload: dict[str, Any], *, packet_limit: int = 40) -> dict[str, Any]:
    """Replace a large A03 coding array with summary + bounded sample for prompt envelopes only."""
    coding = payload.get("coding")
    if not isinstance(coding, list) or len(coding) <= packet_limit:
        return payload
    summary = summarize_a03_coding(coding, sample_size=packet_limit)
    out = dict(payload)
    out["coding"] = summary["sample"]
    out["coding_summary"] = {key: value for key, value in summary.items() if key != "sample"}
    limits = list(out.get("corpus_limits") or [])
    limits.append(
        f"coding в LLM-пакете: сводка по {summary['coded_count']} записям и выборка {summary['sample_size']} "
        f"(полный coding в артефакте прогона)."
    )
    out["corpus_limits"] = limits
    return out


def compact_artifact_for_prompt(artifact: dict[str, Any], *, packet_limit: int = 40) -> dict[str, Any]:
    item = dict(artifact)
    payload = item.get("payload")
    if isinstance(payload, dict) and isinstance(payload.get("coding"), list):
        item["payload"] = compact_a03_payload_for_prompt(payload, packet_limit=packet_limit)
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
        artifacts = [compact_artifact_for_prompt(item, packet_limit=packet_limit) for item in (extra_artifacts or [])]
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
            "schema_version": "5.3-reg.1",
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
