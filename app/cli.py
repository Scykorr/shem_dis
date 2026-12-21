from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=args.host or settings.host, port=args.port or settings.port, reload=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="MAHD 5.0")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Запустить демонстрационный проект")
    serve = sub.add_parser("serve", help="Запустить локальный веб-интерфейс")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    if args.cmd == "demo":
        cmd_demo(args)
    elif args.cmd == "serve":
        cmd_serve(args)


if __name__ == "__main__":
    main()
