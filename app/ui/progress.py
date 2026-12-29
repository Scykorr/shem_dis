from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from app.db import Database

STAGES = [
    ("IMPORT", "Загрузка данных", {"DRAFT", "DATA_APPROVED"}),
    ("ANALYSIS", "Разбор источников", {"ANALYSIS"}),
    ("GENERATION", "Формулировка гипотез", {"GENERATION"}),
    ("CRITIQUE", "Проверка гипотез", {"CRITIQUE"}),
    ("SELECTION", "Отбор", {"SELECTION", "PLAN_LOCKED"}),
    ("TESTING", "Контрольная проверка", {"TESTING", "NO_TEST_DATA"}),
    ("SYNTHESIS", "Синтез справки", {"SYNTHESIS", "HUMAN_REVIEW"}),
    ("EDITING", "Редактура", {"EDITING"}),
    ("FINAL_VERIFY", "Итоговая сверка", {"FINAL_VERIFY", "APPROVED"}),
    ("EXPORT", "Экспорт", {"EXPORTED"}),
]

STAGE_ORDER = [item[0] for item in STAGES]

AGENTS = {
    "A01": ("Статистик", "Смотрит ряды, динамику и ограничения измерений"),
    "A02": ("Социолог", "Читает опросные агрегаты и границы выборки"),
    "A03": ("Медиааналитик", "Разбирает публикации и повторы сюжетов"),
    "A04": ("Теоретик", "Собирает понятийные основания и механизмы"),
    "A05": ("Генератор гипотез", "Формулирует проверяемые гипотезы"),
    "A06": ("Оппонент", "Ищет альтернативы и слабые места"),
    "A07": ("Методолог", "Оценивает допустимость и план проверки"),
    "A08": ("Верификатор", "Сверяет утверждения с источниками и расчётами"),
    "A09": ("Аналитик синтеза", "Собирает проект справки и реестр выводов"),
    "A10": ("Редактор", "Готовит текст, таблицы и подписи к графикам"),
}

ACTION_LABELS = {
    "project.create": "Создан проект",
    "run.create": "Создан прогон",
    "run.transition": "Смена этапа",
    "DATA_APPROVED": "Данные утверждены",
    "ANALYSIS": "Начат разбор источников",
    "GENERATION": "Начата формулировка гипотез",
    "CRITIQUE": "Начата проверка гипотез",
    "run.pause": "Прогон поставлен на паузу",
    "run.resume": "Прогон продолжен",
    "run.cancel": "Прогон отменён",
    "task.succeeded": "Агент завершил задачу",
    "task.failed": "Агент остановился с ошибкой",
    "task.skipped": "Шаг пропущен: источник не предусмотрен",
    "dataset.import": "Загружен набор данных",
    "dataset.approve": "Набор данных утверждён",
}

STATUS_LABELS = {
    "QUEUED": "Ожидает",
    "RUNNING": "Выполняется",
    "SUCCEEDED": "Завершён",
    "FAILED": "Ошибка",
    "BLOCKED": "Ошибка",
    "SKIPPED_NOT_APPLICABLE": "Пропущен",
    "CANCELLED": "Ошибка",
}


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _duration_ms(start: str | None, end: str | None) -> int | None:
    a = _parse_ts(start)
    b = _parse_ts(end) or datetime.now(timezone.utc)
    if not a:
        return None
    if a.tzinfo is None:
        a = a.replace(tzinfo=timezone.utc)
    if b.tzinfo is None:
        b = b.replace(tzinfo=timezone.utc)
    return max(0, int((b - a).total_seconds() * 1000))


def _stage_for_status(status: str) -> str:
    for stage_id, _label, statuses in STAGES:
        if status in statuses:
            return stage_id
    if status in {"FAILED", "CANCELLED", "PAUSED"}:
        return "ANALYSIS"
    return "IMPORT"


def build_progress(db: Database, run_id: str, job: dict[str, Any] | None = None) -> dict[str, Any]:
    run_row = db.execute_one("SELECT * FROM runs WHERE run_id=?", (run_id,))
    if not run_row:
        raise KeyError(run_id)
    run = dict(run_row)
    config = json.loads(run["config_json"])
    budget = json.loads(run["budget_json"] or "{}")
    profile = config.get("profile") or {}
    tasks = [dict(r) for r in db.execute("SELECT * FROM tasks WHERE run_id=? ORDER BY created_at", (run_id,))]
    attempts = [dict(r) for r in db.execute("SELECT * FROM attempts WHERE run_id=? ORDER BY started_at", (run_id,))]
    events = [dict(r) for r in db.execute(
        "SELECT * FROM audit_events WHERE run_id=? ORDER BY timestamp DESC LIMIT 80",
        (run_id,),
    )]
    hyp_n = db.execute_one("SELECT COUNT(*) AS n FROM hypotheses WHERE run_id=?", (run_id,))["n"]
    art_n = db.execute_one("SELECT COUNT(*) AS n FROM artifacts WHERE run_id=?", (run_id,))["n"]

    current = _stage_for_status(run["status"])
    current_idx = STAGE_ORDER.index(current)
    job_running = (job or {}).get("state") == "running"
    task_running = any(t["status"] == "RUNNING" for t in tasks)
    failed = run["status"] in {"FAILED", "CANCELLED"} or (
        not job_running and not task_running and any(t["status"] == "FAILED" for t in tasks)
    )
    stages = []
    for idx, (stage_id, label, _statuses) in enumerate(STAGES):
        if failed and idx == current_idx:
            state = "error"
        elif idx < current_idx or run["status"] == "EXPORTED":
            state = "done"
        elif idx == current_idx:
            if run["status"] == "DRAFT" and stage_id == "IMPORT":
                state = "waiting"
            elif run["status"] == "DATA_APPROVED" and stage_id == "IMPORT":
                state = "done"
            elif task_running or job_running:
                state = "running"
            elif run["status"] in {"SELECTION", "PLAN_LOCKED", "HUMAN_REVIEW", "APPROVED", "NO_TEST_DATA"}:
                state = "done"
            else:
                state = "waiting" if not tasks else "done"
        else:
            state = "waiting"
        if stage_id == "ANALYSIS" and any(t["agent_id"] == "A03" and t["status"] == "SKIPPED_NOT_APPLICABLE" for t in tasks) and state == "done":
            pass
        stages.append({"id": stage_id, "label": label, "state": state, "state_label": {
            "waiting": "Ожидает",
            "running": "Выполняется",
            "done": "Завершён",
            "skipped": "Пропущен",
            "error": "Ошибка",
        }[state]})

    agents = []
    tokens_in = int(budget.get("input_tokens_used") or 0)
    tokens_out = int(budget.get("output_tokens_used") or 0)
    for agent_id, (name, role) in AGENTS.items():
        agent_tasks = [t for t in tasks if t["agent_id"] == agent_id]
        latest = agent_tasks[-1] if agent_tasks else None
        agent_attempts = [a for a in attempts if latest and a["task_id"] == latest["task_id"]]
        usage_in = 0
        usage_out = 0
        for attempt in agent_attempts:
            usage = json.loads(attempt["usage_json"] or "{}") if attempt.get("usage_json") else {}
            usage_in += int(usage.get("input_tokens") or 0)
            usage_out += int(usage.get("output_tokens") or 0)
        status = latest["status"] if latest else "QUEUED"
        if not latest:
            state = "waiting"
        elif status == "RUNNING":
            state = "running"
        elif status == "SKIPPED_NOT_APPLICABLE":
            state = "skipped"
        elif status in {"FAILED", "BLOCKED", "CANCELLED"}:
            state = "error"
        elif status == "SUCCEEDED":
            state = "done"
        else:
            state = "waiting"
        duration = None
        if agent_attempts:
            duration = _duration_ms(agent_attempts[0]["started_at"], agent_attempts[-1].get("finished_at"))
        agents.append(
            {
                "id": agent_id,
                "name": name,
                "role": role,
                "state": state,
                "state_label": {
                    "waiting": "Ожидает",
                    "running": "Выполняется",
                    "done": "Завершён",
                    "skipped": "Пропущен",
                    "error": "Ошибка",
                }[state],
                "attempts": len(agent_attempts),
                "batches": len(agent_attempts) if agent_id == "A03" and len(agent_attempts) > 1 else None,
                "duration_ms": duration,
                "tokens_in": usage_in,
                "tokens_out": usage_out,
                "error": (latest or {}).get("error"),
                "phase": (latest or {}).get("phase"),
            }
        )

    started = run.get("started_at")
    finished = run.get("finished_at")
    if not finished and not task_running and not job_running:
        finished = (job or {}).get("finished_at") or (tasks[-1]["updated_at"] if tasks else started)
    elapsed_ms = _duration_ms(started, finished)
    done_stages = sum(1 for s in stages if s["state"] in {"done", "skipped"})
    percent = int(round(100 * done_stages / len(stages)))
    if run["status"] == "EXPORTED":
        percent = 100

    feed = []
    for event in events:
        details = json.loads(event.get("details_json") or "{}")
        action = event["action"]
        label = ACTION_LABELS.get(action) or ACTION_LABELS.get(event.get("reason") or "", action)
        if action == "run.transition" and event.get("reason"):
            reason = event["reason"]
            target = reason.split("->")[-1] if "->" in reason else reason
            label = "Этап: " + ACTION_LABELS.get(target, reason)
        if action == "task.skipped":
            label = "Медиааналитик пропущен: для этого варианта источников корпус не используется"
        agent = details.get("agent_id")
        if agent and agent in AGENTS:
            label = f"{AGENTS[agent][0]} ({agent}): {label}"
        feed.append(
            {
                "timestamp": event["timestamp"],
                "actor": event["actor"],
                "action": action,
                "label": label,
                "reason": event.get("reason") or details.get("error"),
            }
        )

    return {
        "run_id": run_id,
        "project_id": run["project_id"],
        "status": run["status"],
        "stage": current,
        "stage_label": next(label for sid, label, _ in STAGES if sid == current),
        "percent": percent,
        "elapsed_ms": elapsed_ms,
        "started_at": started,
        "provider": run["provider_mode"],
        "model": profile.get("model_id") or run["provider_mode"],
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "artifacts": art_n,
        "hypotheses": hyp_n,
        "stages": stages,
        "agents": agents,
        "events": feed,
        "job": job or {"state": "idle"},
    }
