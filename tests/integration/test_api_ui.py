from fastapi.testclient import TestClient

from app.main import app


def test_health_and_ui_russian():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    home = client.get("/")
    assert home.status_code == 200
    assert "Проекты" in home.text
    lowered = home.text.lower()
    assert "https://" not in lowered
    assert "cdnjs" not in lowered
    assert "googleapis" not in lowered
    models = client.get("/ui/models")
    assert "Модели и агенты" in models.text
    docs = client.get("/openapi.json")
    assert docs.status_code == 200
    local_docs = client.get("/docs")
    assert local_docs.status_code == 200
    assert "cdn.jsdelivr.net" not in local_docs.text
    assert "Описание API" in local_docs.text or "Локальное описание API" in local_docs.text
    created = client.post(
        "/api/projects",
        json={
            "title": "API проект",
            "question": "Вопрос?",
            "region": "Учебный регион",
            "period": "2024",
        },
    )
    assert created.status_code == 200
    assert created.json()["project_id"]
