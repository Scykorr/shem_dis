from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook

from app.data.locale import parse_date
from app.providers.http_client import extract_json_object


def test_parse_excel_datetime_and_iso():
    assert parse_date("2020-01-01 00:00:00") == "2020-01-01"
    assert parse_date("2020-01-01T00:00:00") == "2020-01-01"
    assert parse_date("2020-01-01T00:00:00.000Z") == "2020-01-01"
    assert parse_date(datetime(2020, 1, 1, 0, 0, 0)) == "2020-01-01"
    assert parse_date("2024-02") == "2024-02-01"
    assert parse_date(pd.Timestamp("2026-06-01 00:00:00")) == "2026-06-01"


def test_extract_json_from_think_and_fence():
    text = "<think>plan</think>\n```json\n{\"status\":\"OK\",\"n\":1}\n```"
    assert extract_json_object(text)["status"] == "OK"


def _write_annual_xlsx(path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Годовые данные"
    ws.append(["variable", "reference_start", "reference_end", "value", "unit", "record_id"])
    ws.append(["income_pc", datetime(2020, 1, 1), datetime(2020, 12, 31), 10, "руб.", "A001"])
    ws.append(["poverty", datetime(2021, 1, 1), datetime(2021, 12, 31), 12.5, "%", "A002"])
    wb.save(path)


def test_import_excel_datetime_rows(env, tmp_path):
    path = tmp_path / "annual.xlsx"
    _write_annual_xlsx(path)
    project = env["projects"].create(
        {
            "title": "t",
            "question": "q",
            "criterion": "c",
            "criterion_status": "draft",
            "scope": {
                "region": "Учебный регион",
                "period": "2020-2021",
                "population": "agg",
                "unit_of_analysis": "u",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
        }
    )
    mapping = {
        "indicator_code": "variable",
        "indicator_name": "variable",
        "value": "value",
        "unit": "unit",
        "region": {"$const": "Учебный регион"},
        "period_start": "reference_start",
        "period_end": "reference_end",
        "periodicity": {"$const": "year"},
        "version": {"$const": "1"},
        "source": {"$const": "synthetic"},
        "locator": "record_id",
    }
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="statistics",
        title="annual",
        mapping=mapping,
        sheet="Годовые данные",
        classification="open_aggregated",
    )
    assert imported["n_rows"] == 2
    assert imported["quality"]["n_excluded"] == 0
    rows = env["data"].load_rows(imported["dataset_id"])
    assert rows[0]["payload"]["period_start"] == "2020-01-01"
    assert rows[0]["payload"]["region"] == "Учебный регион"


def test_wide_to_long_and_hyperlink(env, tmp_path):
    path = tmp_path / "wide.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Исходные"
    ws.append(["period", "region", "wage_nom_rub", "cpi_mom_idx"])
    ws.append(["2024-01", "Учебный регион", 100, 101.2])
    ws.append(["2024-02", "Учебный регион", 110, 100.4])
    media = wb.create_sheet("Основная выгрузка")
    media.append(["id", "text", "url"])
    cell = media.cell(2, 3, "ССЫЛКА")
    media.cell(2, 1, "M1")
    media.cell(2, 2, "текст без персональных контактов")
    cell.hyperlink = "https://example.local/story/1"
    wb.save(path)

    project = env["projects"].create(
        {
            "title": "t",
            "question": "q",
            "criterion": "c",
            "criterion_status": "draft",
            "scope": {
                "region": "Учебный регион",
                "period": "2024",
                "population": "agg",
                "unit_of_analysis": "u",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
        }
    )
    mapping = {
        "indicator_code": "indicator_code",
        "indicator_name": "indicator_name",
        "value": "value",
        "unit": {"$const": "ед."},
        "region": "region",
        "period_start": "period_start",
        "period_end": "period_end",
        "periodicity": "periodicity",
        "version": "version",
        "source": "source",
        "locator": "locator",
    }
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="statistics",
        title="wide",
        mapping=mapping,
        sheet="Исходные",
        wide_to_long_mode=True,
    )
    assert imported["n_rows"] == 4
    codes = {r["payload"]["indicator_code"] for r in env["data"].load_rows(imported["dataset_id"])}
    assert codes == {"wage_nom_rub", "cpi_mom_idx"}

    media_map = {"text": "text", "locator": "id", "source_url": "url", "origin_group": "id"}
    media_imp = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="media",
        title="media",
        mapping=media_map,
        sheet="Основная выгрузка",
        classification="restricted",
    )
    rows = env["data"].load_rows(media_imp["dataset_id"])
    assert rows[0]["payload"]["source_url"] == "https://example.local/story/1"


def test_media_pii_warning(env, tmp_path):
    path = tmp_path / "media.csv"
    path.write_text("id,text\n1,пишите на test.user@example.com или +7 900 111-22-33\n", encoding="utf-8")
    project = env["projects"].create(
        {
            "title": "t",
            "question": "q",
            "criterion": "c",
            "criterion_status": "draft",
            "scope": {
                "region": "R",
                "period": "2024",
                "population": "agg",
                "unit_of_analysis": "u",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
        }
    )
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="media",
        title="pii",
        mapping={"text": "text", "locator": "id"},
        classification="open_aggregated",
    )
    assert imported["quality"]["pii"]["pii_detected"] is True
    assert "email" in imported["quality"]["pii"]["pii_types"]
