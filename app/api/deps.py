from __future__ import annotations

from functools import lru_cache

from app.audit.log import AuditLog
from app.data.evidence import EvidenceStore
from app.data.importer import DataManager
from app.data.split import SplitService
from app.db import Database
from app.domain.projects import ProjectService
from app.orchestration.engine import Orchestrator
from app.report.builder import ReportBuilder
from app.review.experiment import ExperimentService
from app.settings import get_settings
from app.stats.engine import StatsEngine


@lru_cache(maxsize=1)
def container():
    settings = get_settings()
    db = Database(settings.db_path())
    audit = AuditLog(db)
    return {
        "settings": settings,
        "db": db,
        "audit": audit,
        "projects": ProjectService(db, audit),
        "data": DataManager(db, settings.projects_dir()),
        "splits": SplitService(db),
        "evidence": EvidenceStore(db),
        "orch": Orchestrator(db, audit, settings.data_dir),
        "reports": ReportBuilder(db, settings.projects_dir()),
        "stats": StatsEngine(db),
        "experiment": ExperimentService(db),
    }
