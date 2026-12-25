from __future__ import annotations

import threading
from typing import Any

from app.ids import utcnow

_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def job_status(run_id: str) -> dict[str, Any]:
    with _LOCK:
        return dict(_JOBS.get(run_id) or {"state": "idle", "run_id": run_id})


def start_job(run_id: str, target, *, label: str) -> dict[str, Any]:
    with _LOCK:
        current = _JOBS.get(run_id)
        if current and current.get("state") == "running":
            return dict(current)
        job = {
            "run_id": run_id,
            "state": "running",
            "label": label,
            "started_at": utcnow(),
            "finished_at": None,
            "error": None,
        }
        _JOBS[run_id] = job

    def runner() -> None:
        try:
            target()
            with _LOCK:
                job["state"] = "done"
                job["finished_at"] = utcnow()
        except Exception as exc:
            with _LOCK:
                job["state"] = "error"
                job["error"] = str(exc)
                job["finished_at"] = utcnow()

    thread = threading.Thread(target=runner, name=f"mahd-{run_id}", daemon=True)
    thread.start()
    return dict(job)
