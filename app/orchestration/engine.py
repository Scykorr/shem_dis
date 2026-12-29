from __future__ import annotations

import json
from typing import Any

import pandas as pd

from app.agents.contracts import ContractLibrary
from app.agents.registry import HypothesisRegistry
from app.agents.validator import (
    ApplicationValidationError,
    normalize_agent_output,
    pin_envelope_ids,
    validate_input_access,
    validate_output_application,
)
from app.audit.log import AuditLog
from app.data.evidence import EvidenceStore
from app.db import Database
from app.domain.fsm import TransitionError, assert_transition
from app.domain.projects import ProjectService
from app.hashing import sha256_json
from app.ids import new_id, utcnow
from app.orchestration.a03_batch import merge_a03_outputs, plan_a03_batches, split_batch
from app.orchestration.packets import PacketBuilder
from app.providers.base import ModelProfile, ProviderError
from app.providers.gateway import ModelGateway
from app.stats.engine import StatsEngine


class Orchestrator:
    def __init__(self, db: Database, audit: AuditLog, data_dir):
        self.db = db
        self.audit = audit
        self.library = ContractLibrary()
        self.projects = ProjectService(db, audit)
        self.registry = HypothesisRegistry(db)
        self.packets = PacketBuilder(db, self.library)
        self.gateway = ModelGateway(self.library)
        self.stats = StatsEngine(db)
        self.evidence = EvidenceStore(db)
        self.data_dir = data_dir

    def create_run(
        self,
        project_id: str,
        *,
        mode: str = "M",
        provider_mode: str = "MOCK",
        profile: dict[str, Any] | None = None,
        budget: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        project = self.projects.get(project_id)
        run_id = new_id("RUN")
        import os

        profile = profile or {
            "id": "default",
            "mode": provider_mode,
            "provider_kind": (
                "mock"
                if provider_mode == "MOCK"
                else ("ollama" if provider_mode == "LOCAL" else provider_mode.lower())
            ),
            "base_url": os.environ.get("MAHD_LOCAL_BASE_URL", "http://127.0.0.1:11434/v1")
            if provider_mode == "LOCAL"
            else None,
            "model_id": (
                "mock-mahd-5.0"
                if provider_mode == "MOCK"
                else os.environ.get("MAHD_LOCAL_MODEL", "unset")
                if provider_mode == "LOCAL"
                else "unset"
            ),
            "timeout_s": float(os.environ.get("MAHD_LOCAL_TIMEOUT_S", "180" if provider_mode == "LOCAL" else "60")),
            "prompt_profile": "full",
            "supports_json_schema": provider_mode in {"MOCK", "LOCAL"},
            "max_output_tokens": 8192 if provider_mode == "LOCAL" else 2000,
            "context_limit": 24576 if provider_mode == "LOCAL" else 8192,
        }
        default_limit = 1_000_000 if provider_mode == "LOCAL" else 200_000
        budget = budget or {
            "output_tokens_limit": default_limit,
            "output_tokens_used": 0,
            "input_tokens_used": 0,
            "remaining_tokens": default_limit,
            "cost_limit": None,
            "cost_used": None,
            "cost_status": "не определена",
        }
        prompt_hash = self.library.compile_prompt("A01")["prompt_hash"]
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs(
                    run_id, project_id, mode, provider_mode, model_profiles_hash, data_hash, prompt_hash,
                    config_json, status, budget_json, usage_json, started_at, finished_at, pause_reason,
                    stop_reason, revision, parent_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, 1, NULL)
                """,
                (
                    run_id,
                    project_id,
                    mode,
                    provider_mode,
                    sha256_json(profile),
                    "pending",
                    prompt_hash,
                    json.dumps({"profile": profile, "pilot": project["config"]}, ensure_ascii=False),
                    "DRAFT",
                    json.dumps(budget, ensure_ascii=False),
                    json.dumps({}, ensure_ascii=False),
                    utcnow(),
                ),
            )
        self.audit.record(actor="researcher", action="run.create", object_id=run_id, run_id=run_id, project_id=project_id)
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> dict[str, Any]:
        row = self.db.execute_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        if not row:
            raise KeyError(run_id)
        item = dict(row)
        item["config"] = json.loads(item.pop("config_json"))
        item["budget"] = json.loads(item.pop("budget_json"))
        item["usage"] = json.loads(item.pop("usage_json"))
        return item

    def _save_run(self, run: dict[str, Any]) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE runs SET status=?, budget_json=?, usage_json=?, finished_at=?, pause_reason=?, stop_reason=?, data_hash=?
                WHERE run_id=?
                """,
                (
                    run["status"],
                    json.dumps(run["budget"], ensure_ascii=False),
                    json.dumps(run.get("usage") or {}, ensure_ascii=False),
                    run.get("finished_at"),
                    run.get("pause_reason"),
                    run.get("stop_reason"),
                    run.get("data_hash") or "pending",
                    run["run_id"],
                ),
            )

    def transition(self, run_id: str, target: str, actor: str = "orchestrator", reason: str | None = None) -> dict[str, Any]:
        run = self.get_run(run_id)
        current = run["status"]
        if current == "PAUSED" and target not in {"FAILED", "CANCELLED"}:
            resume_to = run.get("pause_reason") or "DRAFT"
            # pause_reason хранит предыдущую фазу
            if target != resume_to and target != "PAUSED":
                # разрешаем возврат в сохранённую фазу
                target = resume_to if target == resume_to else target
        try:
            if current == "PAUSED":
                if target not in {run.get("pause_reason"), "FAILED", "CANCELLED"}:
                    raise TransitionError(f"Из PAUSED можно вернуться только в {run.get('pause_reason')}")
            else:
                assert_transition(current, target)
        except TransitionError:
            raise
        run["status"] = target
        if target in {"FAILED", "CANCELLED", "EXPORTED"}:
            run["finished_at"] = utcnow()
        self._save_run(run)
        self.audit.record(actor=actor, action="run.transition", object_id=run_id, run_id=run_id, project_id=run["project_id"], reason=reason or f"{current}->{target}")
        return self.get_run(run_id)

    def pause(self, run_id: str, reason: str = "ручная пауза") -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] in {"PAUSED", "CANCELLED", "EXPORTED"}:
            return run
        previous = run["status"]
        run["pause_reason"] = previous
        run["status"] = "PAUSED"
        self._save_run(run)
        self.audit.record(actor="researcher", action="run.pause", object_id=run_id, run_id=run_id, reason=reason)
        return self.get_run(run_id)

    def resume(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] != "PAUSED":
            return run
        target = run.get("pause_reason") or "DRAFT"
        run["status"] = target
        run["pause_reason"] = None
        self._save_run(run)
        self.audit.record(actor="researcher", action="run.resume", object_id=run_id, run_id=run_id, reason=f"возврат в {target}")
        return self.get_run(run_id)

    def fail_run(self, run_id: str, reason: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] in {"FAILED", "CANCELLED", "EXPORTED"}:
            return run
        run = self.transition(run_id, "FAILED", actor="orchestrator", reason=reason)
        run["stop_reason"] = reason
        self._save_run(run)
        return self.get_run(run_id)

    def cancel(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        run["status"] = "CANCELLED"
        run["finished_at"] = utcnow()
        run["stop_reason"] = "отмена пользователем"
        self._save_run(run)
        self.audit.record(actor="researcher", action="run.cancel", object_id=run_id, run_id=run_id)
        return self.get_run(run_id)

    def approve_data(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] != "DRAFT":
            raise TransitionError("Утверждение данных возможно из DRAFT")
        return self.transition(run_id, "DATA_APPROVED", actor="researcher", reason="паспорт и данные утверждены")

    def _profile(self, run: dict[str, Any]) -> ModelProfile:
        raw = run["config"]["profile"]
        return ModelProfile(
            id=raw.get("id", "default"),
            mode=raw.get("mode", run["provider_mode"]),
            provider_kind=raw.get("provider_kind", "mock"),
            base_url=raw.get("base_url"),
            model_id=raw.get("model_id", "mock-mahd-5.0"),
            secret_ref=raw.get("secret_ref"),
            temperature=raw.get("temperature", 0.0),
            max_output_tokens=int(
                raw.get("max_output_tokens")
                or (8192 if raw.get("mode", run["provider_mode"]) == "LOCAL" else 2000)
            ),
            context_limit=int(
                raw.get("context_limit")
                or (24576 if raw.get("mode", run["provider_mode"]) == "LOCAL" else 8192)
            ),
            timeout_s=float(raw.get("timeout_s") or (180 if raw.get("mode", run["provider_mode"]) == "LOCAL" else 60)),
            max_retries=raw.get("max_retries", 2),
            supports_json_schema=raw.get(
                "supports_json_schema",
                raw.get("mode", run["provider_mode"]) in {"MOCK", "LOCAL"},
            ),
            supports_seed=raw.get("supports_seed", False),
            allowlisted_host=raw.get("allowlisted_host") or ["127.0.0.1", "localhost", "::1"],
            prompt_profile=raw.get("prompt_profile", "full"),
            seed=raw.get("seed"),
        )

    def _open_a03_task(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.execute_one(
            """
            SELECT * FROM tasks
            WHERE run_id=? AND agent_id='A03' AND phase='ANALYSIS' AND status IN ('QUEUED','RUNNING','FAILED')
            ORDER BY updated_at DESC
            """,
            (run_id,),
        )
        return dict(row) if row else None

    def _accepted_task(self, run_id: str, agent_id: str, phase: str) -> dict[str, Any] | None:
        row = self.db.execute_one(
            """
            SELECT * FROM tasks WHERE run_id=? AND agent_id=? AND phase=? AND status='SUCCEEDED'
            ORDER BY updated_at DESC
            """,
            (run_id, agent_id, phase),
        )
        return dict(row) if row else None

    def execute_agent(
        self,
        run_id: str,
        agent_id: str,
        phase: str,
        extra_artifacts: list[dict[str, Any]] | None = None,
        mock_script: dict | None = None,
        allow_external: bool = False,
        transfer_confirmed: bool = False,
        classification: str | None = None,
    ) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] == "PAUSED":
            raise TransitionError("Прогон на паузе")
        accepted = self._accepted_task(run_id, agent_id, phase)
        if accepted:
            artifact = self.db.execute_one(
                "SELECT * FROM artifacts WHERE run_id=? AND kind=? ORDER BY created_at DESC",
                (run_id, f"agent:{agent_id}:{phase}"),
            )
            return {"task": accepted, "reused": True, "output": json.loads(artifact["payload_json"]) if artifact else None}

        project = self.projects.get(run["project_id"])
        from app.data.importer import DataManager

        if classification is None:
            classification = DataManager(self.db, self.data_dir / "projects").project_classification(run["project_id"])
        open_task = self._open_a03_task(run_id) if agent_id == "A03" and phase == "ANALYSIS" else None
        task_id = open_task["task_id"] if open_task else new_id("TASK")
        prefix = {"A01": "OBS", "A02": "OBS", "A03": "OBS", "A04": "P", "A05": "H", "A09": "C", "A10": "REP"}.get(agent_id, "ID")
        reserved = [new_id(prefix) for _ in range(12)]
        if open_task:
            saved = json.loads(open_task.get("input_manifest_json") or "{}")
            if saved.get("reserved_ids"):
                reserved = list(saved["reserved_ids"])
        if agent_id == "A05" and phase == "CRITIQUE":
            reserved = [h["hypothesis_id"] for h in self.registry.list_latest(run_id)] + reserved
        if agent_id == "A03":
            self._register_media_frequency(run, stage="pre_a03")
            run = self.get_run(run_id)
        envelope = self.packets.build(
            project=project,
            run=run,
            agent_id=agent_id,
            phase=phase,
            task_id=task_id,
            extra_artifacts=extra_artifacts,
            reserved_ids=reserved,
        )
        validate_input_access(envelope, run["status"] if run["status"] != "DATA_APPROVED" else "ANALYSIS")
        input_hash = sha256_json(envelope)
        now = utcnow()
        with self.db.transaction() as conn:
            if open_task:
                conn.execute(
                    "UPDATE tasks SET status='QUEUED', input_hash=?, error=NULL, updated_at=? WHERE task_id=?",
                    (input_hash, now, task_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO tasks(task_id, run_id, agent_id, phase, input_manifest_json, input_hash, status, output_hash, error, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'QUEUED', NULL, NULL, ?, ?)
                    """,
                    (task_id, run_id, agent_id, phase, json.dumps({"packet_limit": 40, "n_evidence": len(envelope["evidence"]), "reserved_ids": reserved}, ensure_ascii=False), input_hash, now, now),
                )
        budget = run["budget"]
        profile = self._profile(run)
        coding_envelope = envelope
        a03_scale = None
        if agent_id == "A03" and (envelope.get("evidence") or []):
            coding_envelope, a03_scale = self._prepare_a03_coding_envelope(run, project, envelope)
        try:
            if agent_id == "A03" and (envelope.get("evidence") or []):
                parsed, response = self._execute_a03_batches(
                    run=run,
                    project=project,
                    envelope=coding_envelope,
                    profile=profile,
                    budget=budget,
                    task_id=task_id,
                    input_hash=input_hash,
                    mock_script=mock_script,
                    allow_external=allow_external,
                    classification=classification,
                    transfer_confirmed=transfer_confirmed,
                    full_envelope=envelope,
                    scale_meta=a03_scale,
                )
                last_error = None
            else:
                parsed, response, last_error = self._generate_with_retries(
                    run=run,
                    project=project,
                    envelope=envelope,
                    profile=profile,
                    budget=budget,
                    task_id=task_id,
                    input_hash=input_hash,
                    mock_script=mock_script,
                    allow_external=allow_external,
                    classification=classification,
                    transfer_confirmed=transfer_confirmed,
                )
        except Exception as exc:
            self._fail_task(run, budget, task_id, agent_id, str(exc))
            raise
        self._persist_budget(run, budget)
        if last_error or parsed is None:
            self._fail_task(run, budget, task_id, agent_id, last_error or "пустой ответ")
            raise ApplicationValidationError(last_error or "пустой ответ", "TASK_FAILED")
        output_hash = sha256_json(parsed)
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE tasks SET status=?, output_hash=?, updated_at=? WHERE task_id=?",
                ("BLOCKED" if parsed.get("status") == "BLOCKED" else "SUCCEEDED", output_hash, utcnow(), task_id),
            )
            conn.execute(
                """
                INSERT INTO artifacts(artifact_id, run_id, project_id, kind, version, payload_json, content_hash, created_at)
                VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (new_id("ART"), run_id, run["project_id"], f"agent:{agent_id}:{phase}", json.dumps(parsed, ensure_ascii=False), output_hash, utcnow()),
            )
        self._ingest_output(run, agent_id, parsed)
        self._fulfill_calculation_requests(run, parsed)
        if agent_id == "A03":
            coding = ((parsed.get("output") or {}).get("coding") or [])
            self._register_media_frequency(run, stage="post_a03", coding=coding)
        self.audit.record(actor=agent_id, action="task.succeeded", object_id=task_id, run_id=run_id, new_hash=output_hash, details={"agent_id": agent_id, "test_marker": bool(response and response.test_marker)})
        return {"task_id": task_id, "output": parsed, "reused": False, "input": envelope}

    def _persist_budget(self, run: dict[str, Any], budget: dict[str, Any]) -> None:
        run["budget"] = budget
        if budget.get("output_tokens_limit") is not None:
            budget["remaining_tokens"] = max(0, budget["output_tokens_limit"] - (budget.get("output_tokens_used") or 0))
        self._save_run(run)

    def _fail_task(self, run: dict[str, Any], budget: dict[str, Any], task_id: str, agent_id: str, error: str) -> None:
        self._persist_budget(run, budget)
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE tasks SET status='FAILED', error=?, updated_at=? WHERE task_id=?",
                (error, utcnow(), task_id),
            )
        self.audit.record(
            actor=agent_id,
            action="task.failed",
            object_id=task_id,
            run_id=run["run_id"],
            details={"agent_id": agent_id, "error": error},
        )

    def _generate_with_retries(
        self,
        *,
        run,
        project,
        envelope,
        profile,
        budget,
        task_id,
        input_hash,
        mock_script,
        allow_external,
        classification,
        transfer_confirmed,
    ):
        max_struct = int(project["config"].get("max_retries") or 2)
        last_error = None
        parsed = None
        response = None
        retry_feedback = None
        for attempt_no in range(1, max_struct + 2):
            attempt_id = new_id("ATT")
            with self.db.transaction() as conn:
                conn.execute("UPDATE tasks SET status='RUNNING', updated_at=? WHERE task_id=?", (utcnow(), task_id))
                conn.execute(
                    """
                    INSERT INTO attempts(attempt_id, task_id, run_id, attempt_no, status, request_json, response_json, usage_json, error, started_at, finished_at)
                    VALUES (?, ?, ?, ?, 'RUNNING', ?, NULL, NULL, NULL, ?, NULL)
                    """,
                    (attempt_id, task_id, run["run_id"], attempt_no, json.dumps({"input_hash": input_hash, "agent_id": envelope["agent_id"]}, ensure_ascii=False), utcnow()),
                )
            try:
                response, parsed = self.gateway.generate_structured(
                    profile=profile,
                    envelope=envelope,
                    budget=budget,
                    allow_external=allow_external,
                    classification=classification,
                    transfer_confirmed=transfer_confirmed if profile.mode == "EXTERNAL_API" else True,
                    mock_script=mock_script,
                    retry_feedback=retry_feedback,
                )
                pin_envelope_ids(envelope, parsed)
                validate_output_application(self.library, envelope, parsed)
                last_error = None
                with self.db.transaction() as conn:
                    conn.execute(
                        "UPDATE attempts SET status='SUCCEEDED', response_json=?, usage_json=?, finished_at=? WHERE attempt_id=?",
                        (
                            json.dumps(parsed, ensure_ascii=False),
                            json.dumps(response.usage, ensure_ascii=False),
                            utcnow(),
                            attempt_id,
                        ),
                    )
                break
            except (ProviderError, ApplicationValidationError, Exception) as exc:
                last_error = str(exc)
                from app.providers.gateway import calc_id_note, claim_id_note, evidence_id_note

                retry_feedback = (
                    f"{last_error}. {calc_id_note(envelope)} {evidence_id_note(envelope)} "
                    + (claim_id_note(envelope) + " " if envelope.get("agent_id") == "A10" else "")
                    + "status BLOCKED используй только с output: null; замечания severity BLOCK возвращай при status PARTIAL."
                )
                retryable = isinstance(exc, ApplicationValidationError) or (
                    isinstance(exc, ProviderError) and exc.retryable
                )
                with self.db.transaction() as conn:
                    conn.execute(
                        "UPDATE attempts SET status='FAILED', error=?, finished_at=? WHERE attempt_id=?",
                        (last_error, utcnow(), attempt_id),
                    )
                if not retryable or attempt_no > max_struct:
                    break
        return parsed, response, last_error

    def _execute_a03_batches(
        self,
        *,
        run,
        project,
        envelope,
        profile,
        budget,
        task_id,
        input_hash,
        mock_script,
        allow_external,
        classification,
        transfer_confirmed,
        full_envelope=None,
        scale_meta=None,
    ):
        pending = plan_a03_batches(envelope, profile, self.library)
        parts: list[dict[str, Any]] = []
        last_response = None
        index = 0
        checkpoints = self._load_a03_checkpoints(run["run_id"])
        while pending:
            batch = pending.pop(0)
            index += 1
            cached = self._cached_a03_parts(batch, checkpoints)
            if cached:
                parts.extend(cached)
                continue
            batch_envelope = dict(envelope)
            batch_envelope["evidence"] = batch
            batch_envelope["reserved_ids"] = [f"{rid}-b{index}" for rid in (envelope.get("reserved_ids") or ["OBS"])]
            try:
                parsed, response, last_error = self._generate_with_retries(
                    run=run,
                    project=project,
                    envelope=batch_envelope,
                    profile=profile,
                    budget=budget,
                    task_id=task_id,
                    input_hash=input_hash,
                    mock_script=mock_script,
                    allow_external=allow_external,
                    classification=classification,
                    transfer_confirmed=transfer_confirmed,
                )
                if last_error or parsed is None:
                    raise ApplicationValidationError(last_error or "пустой ответ A03", "TASK_FAILED")
                self._save_a03_checkpoint(
                    run_id=run["run_id"],
                    task_id=task_id,
                    input_hash=input_hash,
                    batch_index=index,
                    batch=batch,
                    payload=parsed,
                )
                checkpoints = self._load_a03_checkpoints(run["run_id"])
                parts.append(parsed)
                last_response = response
            except ApplicationValidationError as exc:
                message = str(exc)
                overflow = "CONTEXT" in message or ("exceed" in message.lower() and "context" in message.lower())
                if overflow and len(batch) > 1:
                    pending = split_batch(batch) + pending
                    continue
                raise
        merged = merge_a03_outputs(parts, envelope)
        target_envelope = full_envelope or envelope
        if scale_meta and scale_meta.get("story_members"):
            from app.orchestration.a03_scale import propagate_story_coding

            output = merged.get("output") or {}
            evidence_by_id = {item["evidence_id"]: item for item in target_envelope.get("evidence") or []}
            propagated = propagate_story_coding(
                output.get("coding") or [],
                scale_meta["story_members"],
                evidence_by_id,
            )
            clean_coding = []
            for row in propagated:
                item = dict(row)
                # Keep FR-25/C43 audit fields on coding; drop only internal alias.
                item.pop("story_representative_id", None)
                clean_coding.append(item)
            output["coding"] = clean_coding
            scale_meta.setdefault("audit", {})["propagated_coding"] = [
                {
                    "evidence_id": row.get("evidence_id"),
                    "canonical_publication_id": row.get("canonical_publication_id")
                    or row.get("story_representative_id"),
                    "propagated_from_story": row.get("propagated_from_story"),
                    "audit_id": row.get("audit_id"),
                    "requires_direct_coding": row.get("requires_direct_coding"),
                    "propagation_skipped_reason": row.get("propagation_skipped_reason"),
                }
                for row in propagated
            ]
            limits = list(output.get("corpus_limits") or [])
            limits.append(
                "A03 coded unique story representatives; coding propagated to reprints of the same story_id."
            )
            output["corpus_limits"] = limits
            merged["output"] = output
        pin_envelope_ids(target_envelope, merged)
        normalize_agent_output(target_envelope, merged)
        self.library.validate("A03", "output", merged)
        validate_output_application(self.library, target_envelope, merged)
        if scale_meta:
            usage = dict(run.get("usage") or {})
            usage["a03_scale"] = scale_meta.get("audit") or {}
            run["usage"] = usage
            self._save_run(run)
        return merged, last_response

    def _prepare_a03_coding_envelope(
        self,
        run: dict[str, Any],
        project: dict[str, Any],
        envelope: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        config = project.get("config") or {}
        mode = str(config.get("a03_mode") or "full")
        story_dedup = bool(config.get("story_dedup")) if "story_dedup" in config else mode == "targeted"
        if mode == "full" and not story_dedup:
            return envelope, None
        from app.orchestration.a03_scale import dedupe_stories, select_targeted_evidence

        evidence = list(envelope.get("evidence") or [])
        annotations = {
            item["evidence_id"]: {
                "mentions_target": bool((item.get("measurement") or {}).get("mentions_target")),
                "rubric": item.get("rubric"),
            }
            for item in evidence
        }
        # payload annotations may live on evidence via period/origin only; read dataset payload flags if present
        selected = evidence
        if mode == "targeted":
            selected = select_targeted_evidence(
                evidence,
                annotations,
                sample_size=int(config.get("validation_sample_size") or 400),
            )
        members = {item["evidence_id"]: [item["evidence_id"]] for item in selected}
        representatives = selected
        if story_dedup:
            representatives, members = dedupe_stories(selected)
        coding_envelope = dict(envelope)
        coding_envelope["evidence"] = representatives
        audit = {
            "a03_mode": mode,
            "story_dedup": story_dedup,
            "publications_count": len(evidence),
            "selected_publications": len(selected),
            "unique_stories_coded": len(representatives),
            "propagated_publications": max(0, len(selected) - len(representatives)),
            "dedup_ratio": round(len(representatives) / len(selected), 6) if selected else 0.0,
        }
        return coding_envelope, {"story_members": members, "audit": audit}

    def _batch_evidence_ids(self, batch: list[dict[str, Any]]) -> list[str]:
        return [str(item.get("evidence_id")) for item in batch if item.get("evidence_id")]

    def _batch_evidence_hash(self, evidence_ids: list[str]) -> str:
        return sha256_json(evidence_ids)

    def _load_a03_checkpoints(self, run_id: str) -> dict[str, dict[str, Any]]:
        rows = self.db.execute(
            "SELECT * FROM a03_batch_checkpoints WHERE run_id=? ORDER BY batch_index, created_at",
            (run_id,),
        )
        loaded = {}
        for row in rows:
            loaded[row["evidence_ids_hash"]] = {
                "batch_index": row["batch_index"],
                "evidence_ids": json.loads(row["evidence_ids_json"]),
                "payload": json.loads(row["payload_json"]),
            }
        return loaded

    def _cached_a03_parts(
        self,
        batch: list[dict[str, Any]],
        checkpoints: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]] | None:
        evidence_ids = self._batch_evidence_ids(batch)
        exact = checkpoints.get(self._batch_evidence_hash(evidence_ids))
        if exact:
            return [exact["payload"]]
        wanted = set(evidence_ids)
        covering = []
        covered: set[str] = set()
        for item in sorted(checkpoints.values(), key=lambda row: row["batch_index"]):
            ids = set(item["evidence_ids"])
            if ids and ids <= wanted and not (ids & covered):
                covering.append(item)
                covered |= ids
        if wanted and covered == wanted:
            return [item["payload"] for item in covering]
        return None

    def _save_a03_checkpoint(
        self,
        *,
        run_id: str,
        task_id: str,
        input_hash: str,
        batch_index: int,
        batch: list[dict[str, Any]],
        payload: dict[str, Any],
    ) -> None:
        evidence_ids = self._batch_evidence_ids(batch)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO a03_batch_checkpoints(
                    checkpoint_id, run_id, task_id, input_hash, batch_index,
                    evidence_ids_hash, evidence_ids_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id("CKPT"),
                    run_id,
                    task_id,
                    input_hash,
                    batch_index,
                    self._batch_evidence_hash(evidence_ids),
                    json.dumps(evidence_ids, ensure_ascii=False),
                    json.dumps(payload, ensure_ascii=False),
                    utcnow(),
                ),
            )

    def _media_frequency_frame(self, project_id: str, *, include_holdout: bool = False) -> pd.DataFrame:
        """Build media frame in O(N) via in-memory locator map (avoid SQL JSON join)."""
        evidence_rows = self.db.execute(
            """
            SELECT evidence_id, origin_group, period, partition, locator, dataset_id
            FROM evidence
            WHERE project_id = ? AND kind = 'media'
            ORDER BY evidence_id
            """,
            (project_id,),
        )
        dataset_ids = sorted({row["dataset_id"] for row in evidence_rows if row["dataset_id"]})
        payload_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for dataset_id in dataset_ids:
            for dr in self.db.execute(
                "SELECT payload_json FROM dataset_rows WHERE dataset_id = ?",
                (dataset_id,),
            ):
                payload = json.loads(dr["payload_json"]) if dr["payload_json"] else {}
                locator = str(payload.get("_locator") or payload.get("locator") or "")
                if locator:
                    payload_by_key[(dataset_id, locator)] = payload
        records = []
        for row in evidence_rows:
            if not include_holdout and row["partition"] == "holdout":
                continue
            payload = payload_by_key.get((row["dataset_id"], row["locator"])) or {}
            records.append(
                {
                    "evidence_id": row["evidence_id"],
                    "origin_group": payload.get("origin_group") or row["origin_group"],
                    "period": payload.get("period") or payload.get("date") or row["period"],
                    "date": payload.get("date") or row["period"],
                    "partition": row["partition"] or "exploratory",
                    "rubric": payload.get("rubric") or "Не указана",
                    "theme": payload.get("theme"),
                    "tone": None,
                    "media_source": payload.get("media_source") or payload.get("channel"),
                    "channel": payload.get("channel"),
                    "source_tonality": payload.get("source_tonality"),
                    "general_sentiment": payload.get("general_sentiment"),
                    "mentions_target": payload.get("mentions_target"),
                    "locator": row["locator"],
                }
            )
        return pd.DataFrame(records)

    def _register_media_frequency(
        self,
        run: dict[str, Any],
        *,
        stage: str,
        coding: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        frame = self._media_frequency_frame(run["project_id"], include_holdout=False)
        if frame.empty:
            return None
        existing = self.db.execute(
            "SELECT calc_id, params_json FROM calculations WHERE run_id=? AND method_id='media_frequency'",
            (run["run_id"],),
        )
        for row in existing:
            params = json.loads(row["params_json"] or "{}")
            if params.get("stage") == stage:
                return None
        return self.stats.run(
            project_id=run["project_id"],
            run_id=run["run_id"],
            method_id="media_frequency",
            frame=frame,
            params={"stage": stage, "coding": coding or []},
            dataset_hash=run.get("data_hash") or "pending",
            partition_used="exploratory",
            exploratory=True,
        )

    def _fulfill_calculation_requests(self, run: dict[str, Any], parsed: dict[str, Any]) -> None:
        requests = ((parsed.get("output") or {}).get("calculation_requests") or [])
        if not requests:
            return
        records = []
        datasets = self.db.execute(
            "SELECT dataset_id FROM datasets WHERE project_id=? AND status='approved'",
            (run["project_id"],),
        )
        from app.data.importer import DataManager

        manager = DataManager(self.db, self.data_dir / "projects")
        for ds in datasets:
            for row in manager.load_rows(ds["dataset_id"]):
                payload = row.get("payload") or {}
                if payload.get("value") is None:
                    continue
                partition = row.get("partition") or payload.get("partition") or "exploratory"
                records.append(
                    {
                        "value": payload.get("value"),
                        "period": payload.get("period") or payload.get("period_start"),
                        "period_start": payload.get("period_start") or payload.get("period"),
                        "indicator_code": payload.get("indicator_code"),
                        "indicator_name": payload.get("indicator_name"),
                        "indicator": payload.get("indicator"),
                        "metric": payload.get("metric"),
                        "dataset_id": ds["dataset_id"],
                        "unit": payload.get("unit"),
                        "region": payload.get("region"),
                        "partition": partition,
                    }
                )
        if not records:
            return
        frame = pd.DataFrame(records)
        for req in requests:
            method = req.get("method_id")
            if method not in {"descriptive", "dynamics", "align_series", "pearson", "spearman", "lag_align", "sensitivity", "time_series_diagnostics"}:
                continue
            partition_used = req.get("partition") or "exploratory"
            if partition_used == "holdout":
                part_frame = frame[frame["partition"] == "holdout"]
            else:
                part_frame = frame[frame["partition"] != "holdout"]
            if part_frame.empty:
                continue
            try:
                self.stats.run(
                    project_id=run["project_id"],
                    run_id=run["run_id"],
                    method_id=method,
                    frame=part_frame,
                    params=req.get("params") or {"column": "value", "time": "period_start"},
                    filters=req.get("filters") or {},
                    dataset_hash=run.get("data_hash") or "pending",
                    partition_used=partition_used,
                )
            except Exception:
                continue

    def _ingest_output(self, run: dict[str, Any], agent_id: str, parsed: dict[str, Any]) -> None:
        output = parsed.get("output") or {}
        if agent_id == "A05":
            for hyp in output.get("hypotheses") or []:
                self.registry.save_hypothesis(run["project_id"], run["run_id"], hyp)
        if agent_id in {"A06", "A07", "A08"}:
            for crit in output.get("critiques") or []:
                self.registry.save_critique(run["run_id"], crit)
        if agent_id == "A07":
            for score in output.get("scores") or []:
                self.registry.apply_score(run["run_id"], score)
            for plan in output.get("candidate_plans") or []:
                plan_hash = sha256_json(plan)
                with self.db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO test_plans(plan_id, run_id, hypothesis_id, hypothesis_version, payload_json, plan_hash, approved_at, locked)
                        VALUES (?, ?, ?, ?, ?, ?, NULL, 0)
                        """,
                        (plan["plan_id"], run["run_id"], plan["hypothesis_id"], plan["hypothesis_version"], json.dumps(plan, ensure_ascii=False), plan_hash),
                    )
        if agent_id == "A08":
            for ver in output.get("verification") or []:
                with self.db.transaction() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO verifications(verification_id, run_id, payload_json, created_at) VALUES (?, ?, ?, ?)",
                        (ver["verification_id"], run["run_id"], json.dumps(ver, ensure_ascii=False), utcnow()),
                    )
        if agent_id == "A09":
            for claim in output.get("claims") or []:
                with self.db.transaction() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO claims(claim_id, run_id, payload_json, approved_by, approval_time) VALUES (?, ?, ?, NULL, NULL)",
                        (claim["claim_id"], run["run_id"], json.dumps(claim, ensure_ascii=False)),
                    )
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO artifacts(artifact_id, run_id, project_id, kind, version, payload_json, content_hash, created_at)
                    VALUES (?, ?, ?, 'brief', 1, ?, ?, ?)
                    """,
                    (new_id("ART"), run["run_id"], run["project_id"], json.dumps(output, ensure_ascii=False), sha256_json(output), utcnow()),
                )
        if agent_id == "A10":
            report = output.get("report_draft") or {}
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO reports(report_id, run_id, version, payload_json, state, report_hash, exported_paths_json, created_at)
                    VALUES (?, ?, ?, ?, 'DRAFT', ?, NULL, ?)
                    """,
                    (
                        report.get("report_id") or new_id("REP"),
                        run["run_id"],
                        report.get("version") or 1,
                        json.dumps(output, ensure_ascii=False),
                        sha256_json(output),
                        utcnow(),
                    ),
                )

    def run_analysis(self, run_id: str, mock_script: dict | None = None) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] == "DATA_APPROVED":
            self.transition(run_id, "ANALYSIS")
        results = {}
        # независимые пакеты A01–A04, без чужих ответов
        project = self.projects.get(self.get_run(run_id)["project_id"])
        variant = (project.get("passport") or {}).get("source_variant") or (project.get("config") or {}).get("source_variant") or "A"
        media_n = self.db.execute(
            "SELECT COUNT(*) AS n FROM evidence WHERE project_id=? AND kind='media'",
            (project["project_id"],),
        )[0]["n"]
        if media_n:
            self._register_media_frequency(self.get_run(run_id), stage="pre_a03")
        for agent in ("A01", "A02", "A03", "A04"):
            if agent == "A03" and (variant == "A" or not media_n):
                task_id = new_id("TASK")
                now = utcnow()
                with self.db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO tasks(task_id, run_id, agent_id, phase, input_manifest_json, input_hash, status, output_hash, error, created_at, updated_at)
                        VALUES (?, ?, 'A03', 'ANALYSIS', ?, ?, 'SKIPPED_NOT_APPLICABLE', NULL, ?, ?, ?)
                        """,
                        (
                            task_id,
                            run_id,
                            json.dumps({"reason": "source_variant A or media ABSENT"}, ensure_ascii=False),
                            "skip",
                            "SKIPPED_NOT_APPLICABLE",
                            now,
                            now,
                        ),
                    )
                self.audit.record(actor="orchestrator", action="task.skipped", object_id=task_id, run_id=run_id, reason="A03 SKIPPED_NOT_APPLICABLE")
                results[agent] = {"status": "SKIPPED_NOT_APPLICABLE", "output": None}
                continue
            try:
                results[agent] = self.execute_agent(run_id, agent, "ANALYSIS", mock_script=mock_script)
            except ApplicationValidationError as exc:
                results[agent] = {"error": str(exc), "status": "FAILED"}
                if agent == "A03":
                    self.fail_run(run_id, str(exc))
                    return results
        return results

    def run_integration(self, run_id: str) -> dict[str, Any]:
        """Deterministic FR-07/FR-23 bridge between ANALYSIS and GENERATION (no LLM)."""
        run = self.get_run(run_id)
        if run["status"] == "ANALYSIS":
            self.transition(run_id, "INTEGRATION")
            run = self.get_run(run_id)
        if run["status"] != "INTEGRATION":
            raise TransitionError(f"run_integration требует ANALYSIS/INTEGRATION, сейчас {run['status']}")
        from app.orchestration.integration import IntegrationService, summarize_integration_result

        project = self.projects.get(run["project_id"])
        analysis_artifacts = self._analysis_artifacts(run_id)
        calcs = self.db.execute(
            "SELECT calc_id, method_id, status FROM calculations WHERE project_id=? ORDER BY created_at",
            (project["project_id"],),
        )
        task_id = new_id("TASK")
        result = IntegrationService().build(
            run=run,
            project=project,
            analysis_artifacts=analysis_artifacts,
            calculations=[dict(row) for row in calcs],
            task_id=task_id,
        )
        payload_json = json.dumps(result, ensure_ascii=False)
        content_hash = sha256_json(result)
        artifact_id = new_id("ART")
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO artifacts(artifact_id, run_id, project_id, kind, version, payload_json, content_hash, created_at)
                VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (artifact_id, run_id, run["project_id"], "integration_result", payload_json, content_hash, utcnow()),
            )
            conn.execute(
                """
                INSERT INTO tasks(task_id, run_id, agent_id, phase, input_manifest_json, input_hash, status, output_hash, error, created_at, updated_at)
                VALUES (?, ?, 'IntegrationService', 'INTEGRATION', ?, ?, 'SUCCEEDED', ?, NULL, ?, ?)
                """,
                (
                    task_id,
                    run_id,
                    json.dumps({"artifact_id": artifact_id}, ensure_ascii=False),
                    content_hash,
                    content_hash,
                    utcnow(),
                    utcnow(),
                ),
            )
        self.audit.record(
            actor="IntegrationService",
            action="integration.ready",
            object_id=artifact_id,
            run_id=run_id,
            new_hash=content_hash,
            details={"status": result.get("status"), "entries": len(result.get("entries") or [])},
        )
        return {
            "task_id": task_id,
            "artifact_id": artifact_id,
            "result": result,
            "compact": summarize_integration_result(result),
        }

    def run_generation(self, run_id: str, mock_script: dict | None = None) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] == "ANALYSIS":
            self.run_integration(run_id)
            run = self.get_run(run_id)
        if run["status"] == "INTEGRATION":
            self.transition(run_id, "GENERATION")
        artifacts = self._analysis_artifacts(run_id)
        integration = self._integration_artifact(run_id)
        if integration:
            artifacts = list(artifacts) + [integration]
        return self.execute_agent(run_id, "A05", "GENERATION", extra_artifacts=artifacts, mock_script=mock_script)

    def _integration_artifact(self, run_id: str) -> dict[str, Any] | None:
        from app.orchestration.integration import summarize_integration_result

        row = self.db.execute_one(
            "SELECT * FROM artifacts WHERE run_id=? AND kind='integration_result' ORDER BY created_at DESC",
            (run_id,),
        )
        if not row:
            return None
        payload = json.loads(row["payload_json"])
        return {
            "kind": "integration_result",
            "artifact_id": row["artifact_id"],
            "version": row["version"],
            "payload": summarize_integration_result(payload),
        }

    def _analysis_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        arts = []
        mapping = {"A01": "observations", "A02": "observations", "A03": "observations", "A04": "propositions"}
        for agent, kind in mapping.items():
            row = self.db.execute_one(
                "SELECT * FROM artifacts WHERE run_id=? AND kind=? ORDER BY created_at DESC",
                (run_id, f"agent:{agent}:ANALYSIS"),
            )
            if not row:
                continue
            payload = json.loads(row["payload_json"])
            arts.append(
                {
                    "kind": kind,
                    "artifact_id": row["artifact_id"],
                    "version": row["version"],
                    "payload": payload.get("output") or {},
                }
            )
        return arts

    def run_critique_round(self, run_id: str, mock_script: dict | None = None) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] == "GENERATION":
            self.transition(run_id, "CRITIQUE")
        hyps = [h["payload"] for h in self.registry.list_latest(run_id)]
        hyp_art = [{"kind": "hypotheses", "artifact_id": new_id("ART"), "version": 1, "payload": {"hypotheses": hyps}}]
        results = {}
        # первая критика изолирована: A06–A08 не видят чужие отзывы
        for agent in ("A06", "A07", "A08"):
            results[agent] = self.execute_agent(run_id, agent, "CRITIQUE", extra_artifacts=hyp_art, mock_script=mock_script)
        critiques = []
        for agent in ("A06", "A07", "A08"):
            critiques.extend((results[agent]["output"].get("output") or {}).get("critiques") or [])
        revision_arts = hyp_art + [
            {"kind": "critiques", "artifact_id": new_id("ART"), "version": 1, "payload": {"critiques": critiques}}
        ]
        results["A05"] = self.execute_agent(run_id, "A05", "CRITIQUE", extra_artifacts=revision_arts, mock_script=mock_script)
        return results

    def admit_hypothesis(self, run_id: str, hypothesis_id: str, version: int) -> None:
        self.registry.admit(run_id, hypothesis_id, version, actor="researcher")
        self.audit.record(actor="researcher", action="hypothesis.admit", object_id=hypothesis_id, run_id=run_id)

    def lock_plan(self, run_id: str, plan_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] not in {"SELECTION", "PLAN_LOCKED"}:
            if run["status"] == "CRITIQUE":
                self.transition(run_id, "SELECTION", actor="researcher")
        row = self.db.execute_one("SELECT * FROM test_plans WHERE plan_id=?", (plan_id,))
        if not row:
            raise KeyError(plan_id)
        plan_hash = row["plan_hash"]
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE test_plans SET locked=1, approved_at=? WHERE plan_id=?",
                (utcnow(), plan_id),
            )
        if self.get_run(run_id)["status"] == "SELECTION":
            self.transition(run_id, "PLAN_LOCKED", actor="researcher", reason=f"plan_hash={plan_hash}")
        self.audit.record(actor="researcher", action="plan.lock", object_id=plan_id, run_id=run_id, new_hash=plan_hash)
        return {"plan_id": plan_id, "plan_hash": plan_hash}

    def run_holdout_test(self, run_id: str, plan_id: str, plan_hash: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run["status"] != "PLAN_LOCKED" and run["status"] != "TESTING":
            raise TransitionError("Проверка holdout возможна только после PLAN_LOCKED")
        row = self.db.execute_one("SELECT * FROM test_plans WHERE plan_id=?", (plan_id,))
        if not row or not row["locked"]:
            raise PermissionError("План не зафиксирован")
        if row["plan_hash"] != plan_hash:
            raise PermissionError("plan_hash не совпадает с зафиксированным планом")
        holdout = self.db.execute(
            """
            SELECT dr.* FROM dataset_rows dr
            JOIN datasets d ON d.dataset_id = dr.dataset_id
            WHERE d.project_id=? AND dr.partition='holdout'
            """,
            (run["project_id"],),
        )
        if not holdout:
            if run["status"] == "PLAN_LOCKED":
                self.transition(run_id, "NO_TEST_DATA", actor="orchestrator", reason="недостаточно данных")
            test_id = new_id("TEST")
            payload = {
                "test_id": test_id,
                "plan_id": plan_id,
                "calc_ids": [],
                "independent_evidence_ids": [],
                "outcome": "INCONCLUSIVE",
                "interpretation": "Недостаточно контрольных данных; статус не является опровержением.",
                "limits": ["нет holdout"],
                "completed_at": utcnow(),
                "plan_hash": plan_hash,
            }
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO test_results(test_id, plan_id, run_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (test_id, plan_id, run_id, json.dumps(payload, ensure_ascii=False), utcnow()),
                )
            self.registry.set_state(run_id, row["hypothesis_id"], row["hypothesis_version"], "DEFERRED_NO_DATA")
            return payload
        if run["status"] == "PLAN_LOCKED":
            self.transition(run_id, "TESTING", actor="researcher")
        records = [json.loads(r["payload_json"]) for r in holdout]
        plan = json.loads(row["payload_json"])
        from app.stats.holdout import HoldoutFilterError, isolate_holdout_frame

        isolation: dict[str, Any] = {}
        try:
            frame, isolation = isolate_holdout_frame(records, plan)
        except HoldoutFilterError as exc:
            test_id = new_id("TEST")
            payload = {
                "test_id": test_id,
                "plan_id": plan_id,
                "calc_ids": [],
                "independent_evidence_ids": [],
                "outcome": "INCONCLUSIVE",
                "interpretation": str(exc),
                "limits": ["расчёт заблокирован: нельзя смешивать несоизмеримые ряды"],
                "completed_at": utcnow(),
                "plan_hash": plan_hash,
            }
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO test_results(test_id, plan_id, run_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (test_id, plan_id, run_id, json.dumps(payload, ensure_ascii=False), utcnow()),
                )
            self.registry.set_state(run_id, row["hypothesis_id"], row["hypothesis_version"], "INCONCLUSIVE")
            return payload
        if frame.empty:
            outcome = "INCONCLUSIVE"
            calc = None
            interpretation = "Недостаточно контрольных данных; статус не является опровержением."
        else:
            method = plan.get("method_id") if plan.get("method_id") in {"descriptive", "dynamics", "pearson", "spearman"} else "descriptive"
            params = {"column": "value", "time": "period_start"}
            params.update(plan.get("params") or {})
            calc = self.stats.run(
                project_id=run["project_id"],
                run_id=run_id,
                method_id=method,
                frame=frame,
                params=params,
                filters=isolation.get("filters") or {},
                dataset_hash=plan_hash,
                partition_used="holdout",
                exploratory=False,
            )
            outcome = "INCONCLUSIVE" if calc["status"] != "SUCCEEDED" else "SUPPORTED_WITHIN_TEST"
            interpretation = "Результат сверён с зафиксированным планом; причинная интерпретация не выполняется автоматически."
        test_id = new_id("TEST")
        payload = {
            "test_id": test_id,
            "plan_id": plan_id,
            "calc_ids": [calc["calc_id"]] if calc else [],
            "independent_evidence_ids": [],
            "outcome": outcome,
            "interpretation": interpretation,
            "limits": ["причинность не устанавливается автоматически", json.dumps(isolation, ensure_ascii=False)],
            "completed_at": utcnow(),
            "plan_hash": plan_hash,
        }
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO test_results(test_id, plan_id, run_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (test_id, plan_id, run_id, json.dumps(payload, ensure_ascii=False), utcnow()),
            )
        if outcome in {"SUPPORTED_WITHIN_TEST", "NOT_SUPPORTED", "INCONCLUSIVE", "FALSIFIED_WITHIN_TEST"}:
            self.registry.set_state(run_id, row["hypothesis_id"], row["hypothesis_version"], outcome if outcome != "SUPPORTED_WITHIN_TEST" else "SUPPORTED_WITHIN_TEST")
        return payload

    def continue_unfinished(self, run_id: str) -> dict[str, Any]:
        """После сбоя продолжать с первого незавершённого задания, не повторяя принятые ответы."""
        run = self.get_run(run_id)
        unfinished = self.db.execute(
            "SELECT * FROM tasks WHERE run_id=? AND status IN ('QUEUED','RUNNING','FAILED') ORDER BY created_at",
            (run_id,),
        )
        succeeded = self.db.execute(
            "SELECT task_id, agent_id, phase FROM tasks WHERE run_id=? AND status='SUCCEEDED'",
            (run_id,),
        )
        return {
            "run": run,
            "unfinished": [dict(r) for r in unfinished],
            "accepted": [dict(r) for r in succeeded],
        }
