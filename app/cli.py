from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.audit.log import AuditLog
from app.data.evidence import EvidenceStore
from app.data.importer import DataManager
from app.data.split import SplitService
from app.db import Database
from app.domain.projects import ProjectService
from app.orchestration.engine import Orchestrator
from app.pipeline import run_demo_cycle
from app.report.builder import ReportBuilder
from app.settings import get_settings


def bootstrap():
    settings = get_settings()
    db = Database(settings.db_path())
    audit = AuditLog(db)
    return settings, db, audit


def cmd_demo(args: argparse.Namespace) -> None:
    settings, db, audit = bootstrap()
    projects = ProjectService(db, audit)
    demo_dir = Path(__file__).resolve().parent.parent / "demo"
    passport = json.loads((demo_dir / "passport.json").read_text(encoding="utf-8"))
    project = projects.create(passport)
    dm = DataManager(db, settings.projects_dir())
    mapping = json.loads((demo_dir / "mapping.json").read_text(encoding="utf-8"))
    imported = dm.import_source(
        project_id=project["project_id"],
        file_path=demo_dir / "statistics.csv",
        kind="statistics",
        title="Учебная статистика",
        mapping=mapping,
        classification="open_aggregated",
    )
    dm.approve_dataset(imported["dataset_id"])
    split = SplitService(db).split_project(project["project_id"], holdout_from="2024-01-01", validation_from="2023-01-01")
    SplitService(db).approve_split(split["split_id"])
    EvidenceStore(db).materialize_from_datasets(
        project["project_id"], passport["scope"]["region"], passport["scope"]["population"]
    )
    orch = Orchestrator(db, audit, settings.data_dir)
    reports = ReportBuilder(db, settings.projects_dir())
    result = run_demo_cycle(orch, reports, project["project_id"])
    print(json.dumps({"project_id": project["project_id"], **result}, ensure_ascii=False, indent=2, default=str))


def cmd_run(args: argparse.Namespace) -> None:
    settings, db, audit = bootstrap()
    orch = Orchestrator(db, audit, settings.data_dir)
    profile = None
    if args.provider == "LOCAL":
        profile = {
            "id": "local-cli",
            "mode": "LOCAL",
            "provider_kind": args.provider_kind,
            "base_url": args.base_url,
            "model_id": args.model,
            "timeout_s": args.timeout,
            "prompt_profile": args.prompt_profile,
            "supports_json_schema": True,
            "max_output_tokens": 8192,
            "context_limit": 24576,
            "max_retries": 2,
        }
    run = orch.create_run(args.project_id, mode=args.mode, provider_mode=args.provider, profile=profile)
    print(json.dumps({"run_id": run["run_id"], "status": run["status"], "profile": run["config"]["profile"]}, ensure_ascii=False, indent=2))
    if args.approve_data:
        orch.approve_data(run["run_id"])
    if args.analyze:
        if orch.get_run(run["run_id"])["status"] == "DRAFT":
            orch.approve_data(run["run_id"])
        result = orch.run_analysis(run["run_id"])
        print(json.dumps({k: (v.get("output") or {}).get("status") if isinstance(v, dict) else v for k, v in result.items()}, ensure_ascii=False, indent=2))


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=args.host or settings.host, port=args.port or settings.port, reload=False)


def _corpus_store(args: argparse.Namespace):
    from app.corpus.store import open_corpus_store

    settings = get_settings()
    sqlite_path = Path(args.sqlite) if getattr(args, "sqlite", None) else settings.data_dir / "corpus.sqlite"
    return open_corpus_store(sqlite_path=sqlite_path, database_url=getattr(args, "database_url", None))


def cmd_corpus_init(args: argparse.Namespace) -> None:
    store = _corpus_store(args)
    store.init_schema()
    print(json.dumps({"ok": True, "backend": store.__class__.__name__}, ensure_ascii=False))


def cmd_corpus_ingest(args: argparse.Namespace) -> None:
    from app.corpus.ingest import ingest_path

    store = _corpus_store(args)
    result = ingest_path(store, Path(args.path), region_id=args.region_id, region_name=args.region_name)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_corpus_preprocess(args: argparse.Namespace) -> None:
    from app.nlp.pipeline import preprocess_region

    store = _corpus_store(args)
    result = preprocess_region(
        store,
        region_id=args.region_id,
        backend_kind=args.backend,
        force=args.force,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_corpus_run(args: argparse.Namespace) -> None:
    from app.corpus.materialize import materialize_corpus_slice

    settings, db, audit = bootstrap()
    projects = ProjectService(db, audit)
    project = projects.get(args.project_id)
    config = dict(project.get("config") or {})
    config["a03_mode"] = args.a03_mode
    config["story_dedup"] = False if args.no_story_dedup else True
    config["validation_sample_size"] = args.validation_sample_size
    config["source_variant"] = "B"
    with db.transaction() as conn:
        conn.execute(
            "UPDATE projects SET config_json=? WHERE project_id=?",
            (json.dumps(config, ensure_ascii=False), args.project_id),
        )
    store = _corpus_store(args)
    slice_info = materialize_corpus_slice(
        store,
        data=DataManager(db, settings.projects_dir()),
        splits=SplitService(db),
        evidence=EvidenceStore(db),
        project_id=args.project_id,
        region_id=args.region_id,
        region_name=(project.get("passport") or {}).get("scope", {}).get("region") or args.region_id,
        date_from=args.date_from,
        date_to=args.date_to,
        model_version=args.model_version,
        publication_ids=getattr(args, "publication_ids", None),
        work_dir=settings.data_dir / "corpus_slices",
    )
    orch = Orchestrator(db, audit, settings.data_dir)
    profile = None
    if args.provider == "LOCAL":
        profile = {
            "id": "local-cli",
            "mode": "LOCAL",
            "provider_kind": getattr(args, "provider_kind", "ollama"),
            "base_url": getattr(args, "base_url", "http://127.0.0.1:11434/v1"),
            "model_id": getattr(args, "model", "qwen3-14b-q5"),
            "timeout_s": getattr(args, "timeout", 180),
            "prompt_profile": getattr(args, "prompt_profile", "full"),
            "supports_json_schema": True,
            "max_output_tokens": 8192,
            "context_limit": 24576,
            "max_retries": 2,
        }
    run = orch.create_run(args.project_id, mode="M", provider_mode=args.provider, profile=profile)
    orch.approve_data(run["run_id"])
    payload = {"run_id": run["run_id"], "slice": slice_info, "a03_mode": args.a03_mode}
    if args.analyze:
        payload["analysis"] = orch.run_analysis(run["run_id"])
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return payload


def cmd_corpus_validate(args: argparse.Namespace) -> None:
    from app.corpus.validate import build_validation_sample, compare_stage_labels

    store = _corpus_store(args)
    sample = build_validation_sample(
        store,
        region_id=args.region_id,
        sample_size=args.sample_size,
        model_version=args.model_version,
        date_from=args.date_from,
        date_to=args.date_to,
    )
    payload: dict[str, Any] = {
        "region_id": sample["region_id"],
        "model_version": sample["model_version"],
        "publications": sample["publications"],
        "annotated": sample["annotated"],
        "sample_size": sample["sample_size"],
        "a03_mode": "targeted",
        "validation_sample_size": args.sample_size,
    }
    if args.labels_json:
        pairs = json.loads(Path(args.labels_json).read_text(encoding="utf-8"))
        payload["metrics"] = compare_stage_labels(pairs)
    if args.analyze:
        if not args.project_id:
            raise SystemExit("Для --analyze нужен --project-id")
        from app.corpus.validate import pair_validation_rows

        run_args = argparse.Namespace(
            project_id=args.project_id,
            region_id=args.region_id,
            date_from=args.date_from,
            date_to=args.date_to,
            a03_mode="targeted",
            no_story_dedup=False,
            validation_sample_size=args.sample_size,
            provider=args.provider,
            provider_kind=args.provider_kind,
            base_url=args.base_url,
            model=args.model,
            timeout=args.timeout,
            prompt_profile=args.prompt_profile,
            sqlite=args.sqlite,
            database_url=args.database_url,
            analyze=True,
            model_version=sample["model_version"],
            publication_ids=[item["publication_id"] for item in sample["sample"]],
        )
        run_payload = cmd_corpus_run(run_args) or {}
        a03 = ((run_payload.get("analysis") or {}).get("A03") or {})
        parsed = a03.get("output") or {}
        coding = ((parsed.get("output") or {}).get("coding") or []) if isinstance(parsed, dict) else []
        pairs = pair_validation_rows(sample["sample"], coding)
        payload["metrics"] = compare_stage_labels(pairs)
        payload["run_id"] = run_payload.get("run_id")
        payload["coded"] = len(coding)
        print(json.dumps({"validation_metrics": payload["metrics"], "coded": payload["coded"], "run_id": payload["run_id"]}, ensure_ascii=False, indent=2))
        return
    payload["sample_ids"] = [item["publication_id"] for item in sample["sample"]]
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="MAHD 5.3")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Запустить демонстрационный проект")
    serve = sub.add_parser("serve", help="Запустить локальный веб-интерфейс")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    run = sub.add_parser("run", help="Создать прогон проекта, в том числе LOCAL/Ollama")
    run.add_argument("--project-id", required=True)
    run.add_argument("--mode", default="M", choices=["S", "U", "I", "M"])
    run.add_argument("--provider", default="MOCK", choices=["MOCK", "LOCAL", "EXTERNAL_API"])
    run.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    run.add_argument("--model", default="my-qwen:latest")
    run.add_argument("--timeout", type=float, default=180)
    run.add_argument("--provider-kind", default="ollama")
    run.add_argument("--prompt-profile", default="full", choices=["full", "compact"])
    run.add_argument("--approve-data", action="store_true")
    run.add_argument("--analyze", action="store_true")
    corpus_init = sub.add_parser("corpus-init", help="Создать постоянную БД корпуса")
    corpus_init.add_argument("--sqlite", default=None)
    corpus_init.add_argument("--database-url", default=None)
    ingest = sub.add_parser("corpus-ingest", help="Загрузить файлы или каталог Око в корпус")
    ingest.add_argument("--path", required=True)
    ingest.add_argument("--region-id", required=True)
    ingest.add_argument("--region-name", default=None)
    ingest.add_argument("--sqlite", default=None)
    ingest.add_argument("--database-url", default=None)
    prep = sub.add_parser("corpus-preprocess", help="Stage 1 NLP по корпусу")
    prep.add_argument("--region-id", required=True)
    prep.add_argument("--backend", default="rule", choices=["rule", "hf"])
    prep.add_argument("--force", action="store_true", help="Пересчитать уже размеченные публикации")
    prep.add_argument("--batch-size", type=int, default=64, help="Размер батча инференса и записи в БД")
    prep.add_argument("--sqlite", default=None)
    prep.add_argument("--database-url", default=None)
    corpus_run = sub.add_parser("corpus-run", help="Запустить MAHD по срезу корпуса")
    corpus_run.add_argument("--project-id", required=True)
    corpus_run.add_argument("--region-id", required=True)
    corpus_run.add_argument("--date-from", default=None)
    corpus_run.add_argument("--date-to", default=None)
    corpus_run.add_argument("--a03-mode", default="targeted", choices=["full", "targeted"])
    corpus_run.add_argument("--story-dedup", action="store_true", default=True)
    corpus_run.add_argument("--no-story-dedup", action="store_true")
    corpus_run.add_argument("--validation-sample-size", type=int, default=400)
    corpus_run.add_argument("--provider", default="MOCK", choices=["MOCK", "LOCAL", "EXTERNAL_API"])
    corpus_run.add_argument("--provider-kind", default="ollama")
    corpus_run.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    corpus_run.add_argument("--model", default="qwen3-14b-q5")
    corpus_run.add_argument("--timeout", type=float, default=180)
    corpus_run.add_argument("--prompt-profile", default="full", choices=["full", "compact"])
    corpus_run.add_argument("--sqlite", default=None)
    corpus_run.add_argument("--database-url", default=None)
    corpus_run.add_argument("--analyze", action="store_true")
    corpus_run.add_argument("--model-version", default=None, help="Версия NLP; по умолчанию берётся последняя разметка")
    validate = sub.add_parser("corpus-validate", help="Стратифицированная выборка и проверка A03")
    validate.add_argument("--region-id", required=True)
    validate.add_argument("--project-id", default=None)
    validate.add_argument("--sample-size", type=int, default=400)
    validate.add_argument("--model-version", default=None, help="Версия NLP; по умолчанию берётся последняя разметка")
    validate.add_argument("--date-from", default=None)
    validate.add_argument("--date-to", default=None)
    validate.add_argument("--labels-json", default=None, help="JSON-пары stage1/stage2 для F1 и kappa")
    validate.add_argument("--provider", default="LOCAL", choices=["MOCK", "LOCAL", "EXTERNAL_API"])
    validate.add_argument("--provider-kind", default="ollama")
    validate.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    validate.add_argument("--model", default="qwen3-14b-q5")
    validate.add_argument("--timeout", type=float, default=180)
    validate.add_argument("--prompt-profile", default="full", choices=["full", "compact"])
    validate.add_argument("--sqlite", default=None)
    validate.add_argument("--database-url", default=None)
    validate.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.cmd == "demo":
        cmd_demo(args)
    elif args.cmd == "serve":
        cmd_serve(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "corpus-init":
        cmd_corpus_init(args)
    elif args.cmd == "corpus-ingest":
        cmd_corpus_ingest(args)
    elif args.cmd == "corpus-preprocess":
        cmd_corpus_preprocess(args)
    elif args.cmd == "corpus-run":
        cmd_corpus_run(args)
    elif args.cmd == "corpus-validate":
        cmd_corpus_validate(args)


if __name__ == "__main__":
    main()
