import json
from io import BytesIO

from fastapi.testclient import TestClient
from openpyxl import Workbook

from app.main import app


def test_import_api_sheet_classification_and_ui():
    client = TestClient(app)
    created = client.post(
        "/api/projects",
        json={"title": "Импорт UI", "question": "Вопрос?", "region": "Учебный регион", "period": "2024"},
    )
    project_id = created.json()["project_id"]
    page = client.get(f"/ui/projects/{project_id}")
    assert page.status_code == 200
    assert "Классификация" in page.text
    assert "Развернуть широкую таблицу" in page.text

    wb = Workbook()
    ws = wb.active
    ws.title = "data"
    ws.append(["period_start", "period_end", "value", "unit", "indicator_code", "indicator_name", "region", "periodicity", "version", "source", "locator"])
    ws.append(["2024-01-01 00:00:00", "2024-01-31 00:00:00", 1, "ед.", "U1", "Показатель", "Учебный регион", "month", "1", "s", "1"])
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    mapping = {
        "indicator_code": "indicator_code",
        "indicator_name": "indicator_name",
        "value": "value",
        "unit": "unit",
        "region": "region",
        "period_start": "period_start",
        "period_end": "period_end",
        "periodicity": "periodicity",
        "version": "version",
        "source": "source",
        "locator": "locator",
    }
    bad = client.post(
        f"/api/projects/{project_id}/import",
        files={"file": ("t.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        data={"kind": "statistics", "title": "t", "mapping_json": json.dumps(mapping), "classification": "secret-level"},
    )
    assert bad.status_code == 400

    buf.seek(0)
    ok = client.post(
        f"/api/projects/{project_id}/import",
        files={"file": ("t.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        data={
            "kind": "statistics",
            "title": "t",
            "mapping_json": json.dumps(mapping),
            "classification": "restricted",
            "sheet": "data",
            "date_format": "",
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["n_rows"] == 1
    assert ok.json()["quality"]["classification"] == "restricted"
