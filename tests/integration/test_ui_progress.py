from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.main import app


def test_ui_home_static_and_offline():
    client = TestClient(app)
    home = client.get("/")
    assert home.status_code == 200
    assert "Проекты" in home.text
    assert "Вологодская область" in home.text
    assert "https://" not in home.text.lower()
    css = client.get("/static/app.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200
    assert "progress-bar" in css.text or ".progress" in css.text
    assert js.status_code == 200
    assert "EventSource" in js.text
    assert "cdn" not in js.text.lower()


def test_progress_and_background_run():
    client = TestClient(app)
    created = client.post(
        "/api/projects",
        json={"title": "UI проект", "question": "Вопрос?", "region": "Учебный регион", "period": "2024"},
    )
    project_id = created.json()["project_id"]
    run = client.post("/api/runs", json={"project_id": project_id, "mode": "M", "provider_mode": "MOCK"})
    run_id = run.json()["run_id"]
    progress = client.get(f"/api/runs/{run_id}/progress")
    assert progress.status_code == 200
    body = progress.json()
    assert body["run_id"] == run_id
    assert body["stages"]
    assert body["agents"]
    assert "tokens_in" in body and "tokens_out" in body
    assert "events" in body
    page = client.get(f"/ui/runs/{run_id}")
    assert page.status_code == 200
    assert "Ход анализа" in page.text
    assert "Запустить анализ" in page.text

    started = client.post(f"/api/runs/{run_id}/background", json={"scope": "analysis"})
    assert started.status_code == 200
    assert started.json()["accepted"] is True
    deadline = time.time() + 20
    state = "running"
    while time.time() < deadline:
        job = client.get(f"/api/runs/{run_id}/progress").json()["job"]
        state = job.get("state")
        if state in {"done", "error"}:
            break
        time.sleep(0.2)
    assert state in {"done", "error"}
    results = client.get(f"/ui/runs/{run_id}/results")
    assert results.status_code == 200
    assert "Результаты и экспорт" in results.text
