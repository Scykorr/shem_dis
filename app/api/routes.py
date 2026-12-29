from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import asyncio

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import container
from app.providers.base import ModelProfile, ProviderError

router = APIRouter()


class ProjectIn(BaseModel):
    title: str
    question: str
    criterion: str = "описание"
    criterion_status: str = "draft"
    region: str
    period: str
    population: str = "агрегат"
    unit_of_analysis: str = "регион-период"
    level: str = "aggregate"
    target_material: str = "аналитическая справка"
    mode: str = "M"
    sources_allowed: list[str] = Field(default_factory=lambda: ["statistics"])
    seed: int | None = 1


class RunIn(BaseModel):
    project_id: str
    mode: str = "M"
    provider_mode: str = "MOCK"
    base_url: str | None = None
    model_id: str | None = None
    timeout_s: float | None = None


class DecisionIn(BaseModel):
    hypothesis_id: str
    version: int
    action: str
    reason: str | None = None


@router.get("/profiles/vologda")
def vologda_profile():
    from app.data.profile import build_manifest, load_profile, profile_coverage_report

    bundle = load_profile("vologda")
    return {
        "coverage": profile_coverage_report(bundle),
        "manifest": build_manifest(bundle),
        "status": bundle["profile"]["status"],
    }


@router.get("/projects")
def list_projects():
    return container()["projects"].list()


@router.post("/projects")
def create_project(body: ProjectIn):
    passport = {
        "title": body.title,
        "question": body.question,
        "criterion": body.criterion,
        "criterion_status": body.criterion_status,
        "scope": {
            "region": body.region,
            "period": body.period,
            "population": body.population,
            "unit_of_analysis": body.unit_of_analysis,
            "level": body.level,
        },
        "target_material": body.target_material,
        "mode": body.mode,
        "sources_allowed": body.sources_allowed,
        "seed": body.seed,
        "limits": {},
    }
    return container()["projects"].create(passport)


@router.get("/projects/{project_id}")
def get_project(project_id: str):
    try:
        return container()["projects"].get(project_id)
    except KeyError:
        raise HTTPException(404, "Проект не найден")


@router.post("/projects/{project_id}/clone")
def clone_project(project_id: str):
    return container()["projects"].clone(project_id)


@router.post("/projects/{project_id}/archive")
def archive_project(project_id: str):
    return container()["projects"].archive(project_id)


@router.get("/projects/{project_id}/export")
def export_project(project_id: str):
    return container()["projects"].export_project(project_id)


@router.post("/projects/{project_id}/preview")
async def preview_data(project_id: str, file: UploadFile = File(...)):
    from app.data.importer import preview_file

    settings = container()["settings"]
    dest = settings.data_dir / "uploads"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / file.filename
    path.write_bytes(await file.read())
    try:
        preview = preview_file(path)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    preview["project_id"] = project_id
    preview["upload_path"] = str(path)
    return preview


@router.post("/projects/{project_id}/import")
async def import_data(
    project_id: str,
    file: UploadFile = File(...),
    kind: str = Form("statistics"),
    title: str = Form("Источник"),
    mapping_json: str = Form(...),
    decimal: str = Form("."),
    sheet: str | None = Form(None),
    date_format: str = Form(""),
    classification: str = Form("open_aggregated"),
    wide_to_long: str = Form("false"),
):
    from app.data.classification import ClassificationError, normalize_classification

    settings = container()["settings"]
    dest = settings.data_dir / "uploads"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / file.filename
    path.write_bytes(await file.read())
    mapping = json.loads(mapping_json)
    try:
        classification = normalize_classification(classification)
        result = container()["data"].import_source(
            project_id=project_id,
            file_path=path,
            kind=kind,
            title=title,
            mapping=mapping,
            locale={"decimal": decimal, "date_format": date_format},
            classification=classification,
            sheet=sheet or None,
            wide_to_long_mode=str(wide_to_long).lower() in {"1", "true", "yes", "on"},
        )
    except (ClassificationError, Exception) as exc:
        raise HTTPException(400, str(exc))
    return result


@router.post("/datasets/{dataset_id}/approve")
def approve_dataset(dataset_id: str):
    container()["data"].approve_dataset(dataset_id)
    return {"status": "approved", "dataset_id": dataset_id}


@router.post("/projects/{project_id}/split")
def split_project(project_id: str, holdout_from: str | None = None, validation_from: str | None = None):
    try:
        split = container()["splits"].split_project(project_id, holdout_from=holdout_from, validation_from=validation_from)
        container()["splits"].approve_split(split["split_id"])
        project = container()["projects"].get(project_id)
        n = container()["evidence"].materialize_from_datasets(
            project_id, project["passport"]["scope"]["region"], project["passport"]["scope"]["population"]
        )
        split["evidence_created"] = n
        return split
    except Exception as exc:
        raise HTTPException(400, str(exc))


@router.post("/runs")
def create_run(body: RunIn):
    profile = None
    if body.provider_mode == "LOCAL":
        profile = {
            "id": "local",
            "mode": "LOCAL",
            "provider_kind": "ollama",
            "base_url": body.base_url or "http://127.0.0.1:11434/v1",
            "model_id": body.model_id or "unset",
            "timeout_s": body.timeout_s or 180,
            "prompt_profile": "full",
            "supports_json_schema": True,
            "max_output_tokens": 8192,
            "context_limit": 24576,
        }
    return container()["orch"].create_run(
        body.project_id, mode=body.mode, provider_mode=body.provider_mode, profile=profile
    )


class BackgroundIn(BaseModel):
    scope: str = "full"


def _run_scope(run_id: str, scope: str) -> None:
    c = container()
    orch = c["orch"]
    run = orch.get_run(run_id)
    if scope in {"full", "analysis", "demo"} and run["status"] == "DRAFT":
        orch.approve_data(run_id)
    if scope in {"full", "analysis", "demo"}:
        orch.run_analysis(run_id)
        if orch.get_run(run_id)["status"] == "FAILED":
            return
    if scope in {"full", "generation", "demo"}:
        if orch.get_run(run_id)["status"] == "ANALYSIS":
            orch.run_generation(run_id)
    if scope in {"full", "critique", "demo"}:
        if orch.get_run(run_id)["status"] == "GENERATION":
            orch.run_critique_round(run_id)
    if scope == "demo" and run["provider_mode"] == "MOCK":
        from app.pipeline import run_demo_cycle

        # demo cycle creates its own run; for an existing run finish remaining export steps when possible
        status = orch.get_run(run_id)["status"]
        if status == "CRITIQUE":
            hyps = orch.registry.list_latest(run_id)
            for hyp in hyps:
                if orch.registry.active_blocks(run_id, hyp["hypothesis_id"]):
                    continue
                try:
                    orch.admit_hypothesis(run_id, hyp["hypothesis_id"], hyp["version"])
                except PermissionError:
                    continue
            orch.transition(run_id, "SELECTION", actor="researcher")
        plans = orch.db.execute("SELECT plan_id FROM test_plans WHERE run_id=?", (run_id,))
        if plans and orch.get_run(run_id)["status"] == "SELECTION":
            locked = orch.lock_plan(run_id, plans[0]["plan_id"])
            orch.run_holdout_test(run_id, locked["plan_id"], locked["plan_hash"])
        if orch.get_run(run_id)["status"] in {"TESTING", "NO_TEST_DATA"}:
            orch.transition(run_id, "SYNTHESIS", actor="researcher")
        if orch.get_run(run_id)["status"] == "SYNTHESIS":
            extra = orch._analysis_artifacts(run_id)
            orch.execute_agent(run_id, "A09", "SYNTHESIS", extra_artifacts=extra)
            orch.transition(run_id, "HUMAN_REVIEW", actor="researcher")
            c["reports"].approve_claims(run_id, "researcher")
            orch.transition(run_id, "EDITING", actor="researcher")
            claims = c["reports"].load_claims(run_id)
            brief_row = orch.db.execute_one(
                "SELECT * FROM artifacts WHERE run_id=? AND kind='brief' ORDER BY created_at DESC",
                (run_id,),
            )
            brief_payload = json.loads(brief_row["payload_json"]) if brief_row else {}
            edit = orch.execute_agent(
                run_id,
                "A10",
                "EDITING",
                extra_artifacts=[
                    {"kind": "approved_claims", "artifact_id": "ART-claims", "version": 1, "payload": {"claims": claims}},
                    {"kind": "approved_brief", "artifact_id": "ART-brief", "version": 1, "payload": brief_payload},
                    {"kind": "visualization_data", "artifact_id": "ART-viz", "version": 1, "payload": {"calc_ids": []}},
                ],
            )
            orch.transition(run_id, "FINAL_VERIFY", actor="researcher")
            orch.execute_agent(
                run_id,
                "A08",
                "FINAL_VERIFY",
                extra_artifacts=[
                    {"kind": "claims", "artifact_id": "ART-claims2", "version": 1, "payload": {"claims": claims}},
                    {"kind": "report_draft", "artifact_id": "ART-rep", "version": 1, "payload": (edit.get("output") or {}).get("output") or {}},
                ],
            )
            c["reports"].final_verify(run_id, run["project_id"])
            exported = c["reports"].render_and_export(run_id, run["project_id"])
            if not exported.get("ok", True) or exported.get("error") == "NO_REPORT":
                orch.fail_run(run_id, exported.get("message") or "Нет проекта документа")


@router.get("/runs/{run_id}/progress")
def run_progress(run_id: str):
    from app.orchestration.background import job_status
    from app.ui.progress import build_progress

    try:
        return build_progress(container()["db"], run_id, job_status(run_id))
    except KeyError:
        raise HTTPException(404, "Прогон не найден")


@router.get("/runs/{run_id}/events")
async def run_events(run_id: str):
    from app.orchestration.background import job_status
    from app.ui.progress import build_progress

    async def stream():
        last = None
        for _ in range(240):
            try:
                payload = build_progress(container()["db"], run_id, job_status(run_id))
            except KeyError:
                yield "event: error\ndata: {\"error\":\"Прогон не найден\"}\n\n"
                return
            blob = json.dumps(payload, ensure_ascii=False)
            if blob != last:
                yield f"data: {blob}\n\n"
                last = blob
            job = payload.get("job") or {}
            if job.get("state") in {"done", "error"}:
                yield "event: end\ndata: {}\n\n"
                return
            await asyncio.sleep(1.5)

    return StreamingResponse(stream(), media_type="text/event-stream")


@router.post("/runs/{run_id}/background")
def start_background(run_id: str, body: BackgroundIn):
    from app.orchestration.background import start_job

    try:
        container()["orch"].get_run(run_id)
    except KeyError:
        raise HTTPException(404, "Прогон не найден")
    scope = body.scope if body.scope in {"full", "analysis", "generation", "critique", "demo"} else "full"
    job = start_job(run_id, lambda: _run_scope(run_id, scope), label=scope)
    return {"accepted": True, "job": job}


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    try:
        return container()["orch"].get_run(run_id)
    except KeyError:
        raise HTTPException(404, "Прогон не найден")


@router.post("/runs/{run_id}/approve-data")
def approve_data(run_id: str):
    return container()["orch"].approve_data(run_id)


@router.post("/runs/{run_id}/pause")
def pause_run(run_id: str):
    return container()["orch"].pause(run_id)


@router.post("/runs/{run_id}/resume")
def resume_run(run_id: str):
    return container()["orch"].resume(run_id)


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    return container()["orch"].cancel(run_id)


@router.post("/runs/{run_id}/analysis")
def run_analysis(run_id: str):
    try:
        return container()["orch"].run_analysis(run_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@router.post("/runs/{run_id}/generation")
def run_generation(run_id: str):
    try:
        return container()["orch"].run_generation(run_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@router.post("/runs/{run_id}/critique")
def run_critique(run_id: str):
    try:
        return container()["orch"].run_critique_round(run_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@router.get("/runs/{run_id}/hypotheses")
def list_hypotheses(run_id: str):
    return container()["orch"].registry.ranked(run_id)


@router.post("/runs/{run_id}/hypotheses/admit")
def admit_hypothesis(run_id: str, body: DecisionIn):
    try:
        container()["orch"].admit_hypothesis(run_id, body.hypothesis_id, body.version)
        return {"status": "ADMITTED"}
    except PermissionError as exc:
        raise HTTPException(409, str(exc))


@router.post("/runs/{run_id}/blocks/{review_id}/resolve")
def resolve_block(run_id: str, review_id: str, actor: str = "researcher", actor_role: str = "researcher", reason: str = ""):
    try:
        container()["orch"].registry.resolve_block(review_id, actor, actor_role, reason)
        return {"status": "resolved"}
    except PermissionError as exc:
        raise HTTPException(409, str(exc))


@router.post("/runs/{run_id}/plans/{plan_id}/lock")
def lock_plan(run_id: str, plan_id: str):
    return container()["orch"].lock_plan(run_id, plan_id)


@router.post("/runs/{run_id}/plans/{plan_id}/test")
def test_plan(run_id: str, plan_id: str, plan_hash: str):
    try:
        return container()["orch"].run_holdout_test(run_id, plan_id, plan_hash)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@router.post("/providers/check")
def check_provider(profile: dict[str, Any]):
    gw = container()["orch"].gateway
    model = ModelProfile(
        id=profile.get("id", "p"),
        mode=profile.get("mode", "MOCK"),
        provider_kind=profile.get("provider_kind", "mock"),
        base_url=profile.get("base_url"),
        model_id=profile.get("model_id", "mock-mahd-5.0"),
        secret_ref=profile.get("secret_ref"),
        allowlisted_host=profile.get("allowlisted_host") or ["127.0.0.1", "localhost"],
        supports_json_schema=profile.get("supports_json_schema", False),
    )
    try:
        provider = gw.build_provider(model, allow_external=bool(profile.get("allow_external")))
        return {"connection": provider.check_connection(), "capabilities": provider.capabilities()}
    except ProviderError as exc:
        raise HTTPException(400, str(exc))


@router.get("/runs/{run_id}/audit")
def audit_log(run_id: str, agent_id: str | None = None):
    return container()["audit"].list_events(run_id=run_id, agent_id=agent_id)


@router.post("/runs/{run_id}/export")
def export_run(run_id: str):
    run = container()["orch"].get_run(run_id)
    return container()["reports"].render_and_export(run_id, run["project_id"])


@router.get("/runs/{run_id}/download/{kind}")
def download(run_id: str, kind: str):
    run = container()["orch"].get_run(run_id)
    base = container()["settings"].projects_dir() / run["project_id"] / "exports" / run_id
    mapping = {"docx": "report.docx", "html": "report.html", "json": "report.json", "zip": "research_bundle.zip"}
    if kind not in mapping:
        raise HTTPException(404, "Неизвестный формат")
    path = base / mapping[kind]
    if not path.exists():
        raise HTTPException(404, "Файл ещё не сформирован")
    return FileResponse(path)
