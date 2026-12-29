from __future__ import annotations

import json
from typing import Any

from app.hashing import sha256_json
from app.ids import new_id
from app.nlp.rubrics import TAXONOMY_VERSION, canonical_rubric, rubric_id_for_name


SCHEMA_VERSION = "5.3-reg.1"
ENTRY_CAP = 40


def _source_variant(project: dict[str, Any], run: dict[str, Any]) -> str:
    passport = project.get("passport") or {}
    config = project.get("config") or {}
    variant = passport.get("source_variant") or config.get("source_variant") or run.get("mode") or "A"
    return variant if variant in {"A", "B", "V"} else "A"


def _artifact_payloads(artifacts: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in artifacts or []:
        kind = str(item.get("kind") or "")
        payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
        agent = None
        artifact_id = str(item.get("artifact_id") or "")
        if "A01" in artifact_id or kind == "observations" and "A01" in str(item):
            agent = "A01"
        # Prefer explicit mapping by stored agent artifact id convention.
        if artifact_id.startswith("ART-") and ":" in str(item.get("source_agent") or ""):
            agent = str(item.get("source_agent"))
        out.setdefault(kind, {})
        # Keep last payload per kind; also index by agent hint in payload.
        out[kind] = payload
        if agent:
            out[agent] = payload
    return out


def _collect_terms(payload: dict[str, Any], *, prefer_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not payload:
        return rows
    for key in prefer_keys:
        for item in payload.get(key) or []:
            if not isinstance(item, dict):
                continue
            rows.append(item)
    return rows


def _entry_key(item: dict[str, Any]) -> str:
    rubric = canonical_rubric(item.get("rubric") or item.get("primary_rubric") or item.get("theme")) or ""
    name = str(item.get("indicator") or item.get("variable_id") or item.get("theme") or item.get("name") or "").strip()
    return f"{rubric_id_for_name(rubric) or rubric}|{name.lower()}"


def _has_numeric(item: dict[str, Any]) -> bool:
    for key in ("value", "n", "share", "rate", "index", "calc_ids", "measurement"):
        if item.get(key) not in (None, "", [], {}):
            if key == "calc_ids" and not item.get(key):
                continue
            return True
    measurement = item.get("measurement") or {}
    if isinstance(measurement, dict) and measurement.get("value") not in (None, ""):
        return True
    return False


def summarize_integration_result(result: dict[str, Any], *, entry_cap: int = ENTRY_CAP) -> dict[str, Any]:
    """Compact IntegrationResult for LLM packets; full result stays in artifacts/SQLite."""
    compact = dict(result)
    entries = list(result.get("entries") or [])
    if len(entries) > entry_cap:
        compact["entries"] = entries[:entry_cap]
        compact["entries_truncated"] = True
        compact["entries_total"] = len(entries)
        limits = list(compact.get("limitations") or [])
        limits.append(f"IntegrationResult.entries усечён до {entry_cap} для LLM-пакета.")
        compact["limitations"] = limits
    return compact


class IntegrationService:
    """Deterministic ANALYSIS→GENERATION bridge (FR-07, FR-23). No LLM call."""

    def build(
        self,
        *,
        run: dict[str, Any],
        project: dict[str, Any],
        analysis_artifacts: list[dict[str, Any]] | None = None,
        calculations: list[dict[str, Any]] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        artifacts = analysis_artifacts or []
        by_agent: dict[str, dict[str, Any]] = {}
        for item in artifacts:
            artifact_id = str(item.get("artifact_id") or "")
            kind = str(item.get("kind") or "")
            payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
            for agent in ("A01", "A02", "A03", "A04"):
                if f"agent:{agent}:" in kind or f":{agent}:" in artifact_id or agent in artifact_id:
                    by_agent[agent] = payload
            # _analysis_artifacts maps A01/A02/A03 → observations, A04 → propositions in order.
        # Fallback order if agent tags absent: observations payloads in sequence A01..A03.
        if not by_agent:
            observations = [item for item in artifacts if item.get("kind") == "observations"]
            propositions = [item for item in artifacts if item.get("kind") == "propositions"]
            if len(observations) >= 1:
                by_agent["A01"] = observations[0].get("payload") or {}
            if len(observations) >= 2:
                by_agent["A02"] = observations[1].get("payload") or {}
            if len(observations) >= 3:
                by_agent["A03"] = observations[2].get("payload") or {}
            if propositions:
                by_agent["A04"] = propositions[0].get("payload") or {}

        a01 = _collect_terms(by_agent.get("A01") or {}, prefer_keys=("observations", "indicators", "series"))
        a02 = _collect_terms(by_agent.get("A02") or {}, prefer_keys=("observations", "findings", "indicators"))
        a03 = _collect_terms(by_agent.get("A03") or {}, prefer_keys=("coding", "observations"))
        a04 = _collect_terms(by_agent.get("A04") or {}, prefer_keys=("propositions", "observations"))

        buckets: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for source, rows in (("A01", a01), ("A02", a02), ("A03", a03), ("A04", a04)):
            for row in rows:
                key = _entry_key(row)
                if key == "|":
                    continue
                buckets.setdefault(key, {"A01": [], "A02": [], "A03": [], "A04": []})[source].append(row)

        entries: list[dict[str, Any]] = []
        for key, groups in sorted(buckets.items()):
            present = {src: items for src, items in groups.items() if items}
            sources = sorted(present)
            has_a01_numeric = any(_has_numeric(item) for item in present.get("A01") or [])
            has_peer_numeric = any(
                _has_numeric(item)
                for src in ("A02", "A03", "A04")
                for item in present.get(src) or []
            )
            multi_source = len(sources) >= 2
            if multi_source and has_a01_numeric and has_peer_numeric:
                match_kind = "numeric"
            elif multi_source:
                match_kind = "thematic_only"
            else:
                match_kind = "not_comparable"

            rubric_id = key.split("|", 1)[0] or None
            label = key.split("|", 1)[1] if "|" in key else key
            entries.append(
                {
                    "entry_id": new_id("INT"),
                    "key": key,
                    "label": label or key,
                    "rubric_id": rubric_id or None,
                    "match_kind": match_kind,
                    "sources": sources,
                    "has_numeric": bool(has_a01_numeric or has_peer_numeric),
                }
            )

        missing_sources: list[str] = []
        variant = _source_variant(project, run)
        if variant != "A" and "A03" not in by_agent and not a03:
            missing_sources.append("A03")
        if "A01" not in by_agent and not a01:
            missing_sources.append("A01")
        if "A02" not in by_agent and not a02:
            missing_sources.append("A02")

        limitations = [
            "IntegrationService детерминирован и не вызывает LLM.",
            "Сопоставление идёт по рубрике/теме/индикатору; числовые связи требуют общих величин.",
        ]
        if calculations:
            limitations.append(f"Учтено расчётов в контуре: {len(calculations)}.")
        if missing_sources:
            limitations.append("Отсутствуют артефакты: " + ", ".join(missing_sources))

        if not entries and missing_sources:
            status = "BLOCKED"
        elif missing_sources or any(item["match_kind"] == "not_comparable" for item in entries):
            status = "PARTIAL"
        else:
            status = "READY"

        manifest_hash = sha256_json(
            {
                "run_id": run.get("run_id"),
                "agents": sorted(by_agent),
                "entry_keys": [item["key"] for item in entries[:100]],
            }
        )
        result = {
            "schema_version": SCHEMA_VERSION,
            "taxonomy_version": TAXONOMY_VERSION,
            "run_id": run.get("run_id"),
            "task_id": task_id or new_id("TASK"),
            "manifest_hash": manifest_hash,
            "source_variant": variant,
            "status": status,
            "entries": entries,
            "missing_sources": missing_sources,
            "limitations": limitations,
            "created_by": "IntegrationService",
        }
        return result
