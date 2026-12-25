from __future__ import annotations

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.api.deps import container
from app.paths import ROOT

router = APIRouter()
templates = Jinja2Templates(directory=str(ROOT / "app" / "ui" / "templates"))


def render(request: Request, name: str, **ctx):
    ctx["request"] = request
    return templates.TemplateResponse(request, name, ctx)


def _project_context(c, project, sources, datasets, runs):
    partitions = {"exploratory": 0, "validation": 0, "holdout": 0, "total": 0}
    for row in c["db"].execute(
        "SELECT partition, COUNT(*) AS n FROM evidence WHERE project_id=? GROUP BY partition",
        (project["project_id"],),
    ):
        key = row["partition"] if row["partition"] in partitions else None
        if key:
            partitions[key] = row["n"]
        partitions["total"] += row["n"]
    sample_rows = []
    sample_cols = []
    if datasets:
        rows = c["data"].load_rows(datasets[-1]["dataset_id"])[:8]
        for row in rows:
            payload = row.get("payload") or {}
            sample_rows.append(payload)
            for col in payload:
                if col not in sample_cols and not str(col).startswith("_"):
                    sample_cols.append(col)
        sample_cols = sample_cols[:8]
    profile = None
    if (project.get("passport") or {}).get("profile_id") == "vologda":
        from app.data.profile import load_profile, profile_coverage_report

        profile = profile_coverage_report(load_profile("vologda"))
    return {
        "project": project,
        "sources": sources,
        "datasets": datasets,
        "runs": runs,
        "partitions": partitions,
        "sample_rows": sample_rows,
        "sample_cols": sample_cols,
        "profile": profile,
    }


@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    projects = container()["projects"].list()
    return render(request, "projects.html", projects=projects, title="Проекты")


@router.post("/ui/projects")
def ui_create_project(
    title: str = Form(...),
    question: str = Form(...),
    region: str = Form(...),
    period: str = Form(...),
    criterion: str = Form("описание"),
    source_variant: str = Form("A"),
    profile_id: str = Form(""),
):
    container()["projects"].create(
        {
            "title": title,
            "question": question,
            "criterion": criterion,
            "criterion_status": "draft",
            "scope": {
                "region": region,
                "period": period,
                "population": "агрегат",
                "unit_of_analysis": "регион-период",
                "level": "aggregate",
            },
            "target_material": "аналитическая справка",
            "mode": "M",
            "source_variant": source_variant if source_variant in {"A", "B"} else "A",
            "profile_id": profile_id or None,
        },
        {"source_variant": source_variant if source_variant in {"A", "B"} else "A"},
    )
    return RedirectResponse("/", status_code=303)


@router.get("/ui/projects/{project_id}", response_class=HTMLResponse)
def project_page(request: Request, project_id: str):
    c = container()
    project = c["projects"].get(project_id)
    sources = [dict(r) for r in c["db"].execute("SELECT * FROM sources WHERE project_id=?", (project_id,))]
    datasets = [dict(r) for r in c["db"].execute("SELECT dataset_id, status, kind, quality_report_json FROM datasets WHERE project_id=?", (project_id,))]
    runs = [dict(r) for r in c["db"].execute("SELECT run_id, mode, status, started_at FROM runs WHERE project_id=? ORDER BY started_at DESC", (project_id,))]
    return render(request, "project.html", title=project["title"], preview=None, **_project_context(c, project, sources, datasets, runs))


@router.post("/ui/projects/{project_id}/preview")
async def ui_preview(request: Request, project_id: str, file: UploadFile = File(...)):
    from app.data.importer import preview_file

    settings = container()["settings"]
    dest = settings.data_dir / "uploads"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (file.filename or "upload.bin")
    path.write_bytes(await file.read())
    preview = preview_file(path)
    c = container()
    project = c["projects"].get(project_id)
    sources = [dict(r) for r in c["db"].execute("SELECT * FROM sources WHERE project_id=?", (project_id,))]
    datasets = [dict(r) for r in c["db"].execute("SELECT dataset_id, status, kind, quality_report_json FROM datasets WHERE project_id=?", (project_id,))]
    runs = [dict(r) for r in c["db"].execute("SELECT run_id, mode, status, started_at FROM runs WHERE project_id=? ORDER BY started_at DESC", (project_id,))]
    ctx = _project_context(c, project, sources, datasets, runs)
    ctx.update({"preview": preview, "upload_name": file.filename})
    return render(request, "project.html", title=project["title"], **ctx)


@router.post("/ui/projects/{project_id}/import")
async def ui_import(
    project_id: str,
    file: UploadFile = File(...),
    kind: str = Form("statistics"),
    title: str = Form("Источник"),
    mapping_json: str = Form(...),
    sheet: str = Form(""),
    date_format: str = Form(""),
    classification: str = Form("open_aggregated"),
    wide_to_long: str = Form(""),
    decimal: str = Form("."),
):
    settings = container()["settings"]
    dest = settings.data_dir / "uploads"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (file.filename or "upload.bin")
    path.write_bytes(await file.read())
    import json

    mapping = json.loads(mapping_json)
    container()["data"].import_source(
        project_id=project_id,
        file_path=path,
        kind=kind,
        title=title,
        mapping=mapping,
        locale={"decimal": decimal, "date_format": date_format},
        classification=classification,
        sheet=sheet or None,
        wide_to_long_mode=bool(wide_to_long),
    )
    return RedirectResponse(f"/ui/projects/{project_id}", status_code=303)


@router.post("/ui/datasets/{dataset_id}/approve")
def ui_approve_dataset(dataset_id: str, project_id: str = Form(...)):
    container()["data"].approve_dataset(dataset_id)
    return RedirectResponse(f"/ui/projects/{project_id}", status_code=303)


@router.post("/ui/projects/{project_id}/runs")
def ui_create_run(
    project_id: str,
    mode: str = Form("M"),
    provider_mode: str = Form("MOCK"),
    base_url: str = Form("http://127.0.0.1:11434/v1"),
    model_id: str = Form(""),
    timeout_s: float = Form(180),
):
    profile = None
    if provider_mode == "LOCAL":
        profile = {
            "id": "local",
            "mode": "LOCAL",
            "provider_kind": "ollama",
            "base_url": base_url,
            "model_id": model_id or "unset",
            "timeout_s": timeout_s,
            "prompt_profile": "full",
            "supports_json_schema": True,
            "max_output_tokens": 8192,
            "context_limit": 24576,
        }
    if provider_mode == "EXTERNAL_API":
        profile = {
            "id": "external",
            "mode": "EXTERNAL_API",
            "provider_kind": "openai_chat",
            "base_url": base_url,
            "model_id": model_id or "unset",
            "timeout_s": timeout_s,
            "prompt_profile": "full",
        }
    run = container()["orch"].create_run(project_id, mode=mode, provider_mode=provider_mode, profile=profile)
    return RedirectResponse(f"/ui/runs/{run['run_id']}", status_code=303)


@router.get("/ui/runs/{run_id}", response_class=HTMLResponse)
def run_page(request: Request, run_id: str):
    from app.orchestration.background import job_status
    from app.ui.progress import build_progress

    c = container()
    run = c["orch"].get_run(run_id)
    progress = build_progress(c["db"], run_id, job_status(run_id))
    return render(request, "run.html", run=run, progress=progress, title="Ход анализа")


@router.get("/ui/runs/{run_id}/results", response_class=HTMLResponse)
def results_page(request: Request, run_id: str):
    import json

    c = container()
    run = c["orch"].get_run(run_id)
    hyps = c["orch"].registry.ranked(run_id)
    blocks = c["orch"].registry.active_blocks(run_id)
    report = c["reports"].latest_report(run_id)
    calculations = [dict(r) for r in c["db"].execute("SELECT method_id, status, n, result_json FROM calculations WHERE project_id=? ORDER BY created_at", (run["project_id"],))]
    critiques = []
    for row in c["db"].execute("SELECT review_id, payload_json FROM critiques WHERE run_id=?", (run_id,)):
        critiques.append({"review_id": row["review_id"], "payload": json.loads(row["payload_json"])})
    artifacts = []
    for row in c["db"].execute("SELECT artifact_id, kind, payload_json FROM artifacts WHERE run_id=? ORDER BY created_at", (run_id,)):
        payload = json.loads(row["payload_json"])
        summary = payload.get("status") or payload.get("kind") or row["kind"]
        if isinstance(payload.get("output"), dict):
            summary = f"{payload.get('status')}: " + ", ".join(list(payload["output"].keys())[:4])
        artifacts.append(
            {
                "artifact_id": row["artifact_id"],
                "kind": row["kind"],
                "summary": str(summary),
                "payload_json": row["payload_json"],
            }
        )
    return render(
        request,
        "results.html",
        run=run,
        hyps=hyps,
        blocks=blocks,
        report=report,
        calculations=calculations,
        critiques=critiques,
        artifacts=artifacts,
        title="Результаты и экспорт",
    )


@router.post("/ui/runs/{run_id}/export")
def ui_export(run_id: str):
    c = container()
    run = c["orch"].get_run(run_id)
    c["reports"].render_and_export(run_id, run["project_id"])
    return RedirectResponse(f"/ui/runs/{run_id}/results", status_code=303)


@router.post("/ui/runs/{run_id}/action")
def run_action(run_id: str, action: str = Form(...)):
    orch = container()["orch"]
    if action == "approve_data":
        orch.approve_data(run_id)
    elif action == "analysis":
        orch.run_analysis(run_id)
    elif action == "generation":
        orch.run_generation(run_id)
    elif action == "critique":
        orch.run_critique_round(run_id)
    elif action == "pause":
        orch.pause(run_id)
    elif action == "resume":
        orch.resume(run_id)
    elif action == "cancel":
        orch.cancel(run_id)
    return RedirectResponse(f"/ui/runs/{run_id}", status_code=303)


@router.get("/ui/models", response_class=HTMLResponse)
def models_page(request: Request):
    return render(request, "models.html", title="Модели и агенты")


@router.get("/ui/journal", response_class=HTMLResponse)
def journal_page(request: Request, run_id: str | None = None):
    events = container()["audit"].list_events(run_id=run_id, limit=200)
    return render(request, "journal.html", events=events, title="Журнал")


@router.get("/docs", response_class=HTMLResponse)
def local_docs(request: Request):
    from app.main import app as fastapi_app

    spec = fastapi_app.openapi()
    labels = {
        "/health": "Проверка работоспособности",
        "/api/projects": "Список и создание проектов",
        "/api/projects/{project_id}": "Карточка проекта",
        "/api/projects/{project_id}/clone": "Клонирование проекта",
        "/api/projects/{project_id}/archive": "Архивирование проекта",
        "/api/projects/{project_id}/export": "Экспорт паспорта проекта",
        "/api/projects/{project_id}/import": "Импорт данных",
        "/api/datasets/{dataset_id}/approve": "Утверждение нормализованного набора",
        "/api/projects/{project_id}/split": "Разбиение exploratory/validation/holdout",
        "/api/runs": "Создание прогона",
        "/api/runs/{run_id}": "Состояние прогона",
        "/api/runs/{run_id}/approve-data": "Утверждение данных",
        "/api/runs/{run_id}/pause": "Пауза прогона",
        "/api/runs/{run_id}/resume": "Продолжение прогона",
        "/api/runs/{run_id}/cancel": "Отмена прогона",
        "/api/runs/{run_id}/analysis": "Независимый анализ A01–A04",
        "/api/runs/{run_id}/generation": "Генерация гипотез A05",
        "/api/runs/{run_id}/critique": "Критика A06–A08 и ревизия A05",
        "/api/runs/{run_id}/hypotheses": "Банк гипотез",
        "/api/runs/{run_id}/hypotheses/admit": "Допуск гипотезы исследователем",
        "/api/runs/{run_id}/blocks/{review_id}/resolve": "Документированное снятие BLOCK",
        "/api/runs/{run_id}/plans/{plan_id}/lock": "Заморозка плана",
        "/api/runs/{run_id}/plans/{plan_id}/test": "Проверка по plan_hash",
        "/api/providers/check": "Проверка соединения с моделью",
        "/api/runs/{run_id}/audit": "Журнал прогона",
        "/api/runs/{run_id}/export": "Экспорт материалов",
        "/api/runs/{run_id}/download/{kind}": "Скачивание DOCX/HTML/JSON/ZIP",
        "/": "Список проектов",
        "/ui/projects": "Создание проекта из формы",
        "/ui/projects/{project_id}": "Карточка проекта",
        "/ui/projects/{project_id}/runs": "Создание прогона из формы",
        "/ui/runs/{run_id}": "Экран запуска",
        "/ui/runs/{run_id}/action": "Действие на экране запуска",
        "/ui/models": "Модели и агенты",
        "/ui/journal": "Журнал аудита",
        "/docs": "Локальное описание API",
        "/health": "Проверка работоспособности",
    }
    endpoints = []
    for path, methods in spec.get("paths", {}).items():
        for method, meta in methods.items():
            if method.startswith("x-"):
                continue
            endpoints.append(
                {
                    "method": method.upper(),
                    "path": path,
                    "summary": labels.get(path) or meta.get("summary") or "Операция API",
                }
            )
    return render(request, "docs.html", endpoints=endpoints, title="Описание API")
