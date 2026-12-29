from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.audit.log import AuditLog
from app.data.evidence import EvidenceStore
from app.data.importer import DataManager
from app.data.split import SplitService
from app.db import Database
from app.domain.projects import ProjectService
from app.orchestration.engine import Orchestrator
from app.report.builder import ReportBuilder

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"


@pytest.fixture()
def env(tmp_path):
    db = Database(tmp_path / "mahd.sqlite")
    audit = AuditLog(db)
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    return {
        "tmp": tmp_path,
        "db": db,
        "audit": audit,
        "projects": ProjectService(db, audit),
        "data": DataManager(db, projects_dir),
        "splits": SplitService(db),
        "evidence": EvidenceStore(db),
        "orch": Orchestrator(db, audit, tmp_path),
        "reports": ReportBuilder(db, projects_dir),
        "projects_dir": projects_dir,
    }


@pytest.fixture()
def demo_project(env):
    passport = json.loads((DEMO / "passport.json").read_text(encoding="utf-8"))
    project = env["projects"].create(passport)
    mapping = json.loads((DEMO / "mapping.json").read_text(encoding="utf-8"))
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=DEMO / "statistics.csv",
        kind="statistics",
        title="Учебная статистика",
        mapping=mapping,
        classification="open_aggregated",
    )
    env["data"].approve_dataset(imported["dataset_id"])
    split = env["splits"].split_project(project["project_id"], holdout_from="2024-01-01", validation_from="2023-01-01")
    env["splits"].approve_split(split["split_id"])
    env["evidence"].materialize_from_datasets(
        project["project_id"], passport["scope"]["region"], passport["scope"]["population"]
    )
    return {"project": project, "imported": imported, "split": split}
