from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.stats.engine import StatsEngine
from app.stats.media_frequency import compute_media_frequency


def _project(env, variant: str = "B"):
    return env["projects"].create(
        {
            "title": "media",
            "question": "Как менялась медийная повестка?",
            "criterion": "описание",
            "criterion_status": "approved",
            "scope": {
                "region": "Вологодская область",
                "period": "2024",
                "population": "корпус",
                "unit_of_analysis": "публикация",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
            "source_variant": variant,
        },
        {"source_variant": variant, "profile_id": "vologda_20261222_draft"},
    )


def _media_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"evidence_id": "E-1", "origin_group": "S1", "period": "2024-01-01", "rubric": "Здравоохранение", "media_source": "Газета", "partition": "exploratory", "tone": None, "theme": None},
            {"evidence_id": "E-2", "origin_group": "S1", "period": "2024-01-01", "rubric": "Здравоохранение", "media_source": "Газета", "partition": "exploratory", "tone": None, "theme": None},
            {"evidence_id": "E-3", "origin_group": "S2", "period": "2024-01-02", "rubric": "Образование и культура", "media_source": "ТВ", "partition": "exploratory", "tone": None, "theme": None},
            {"evidence_id": "E-4", "origin_group": "S3", "period": "2024-01-02", "rubric": "Здравоохранение", "media_source": "ТВ", "partition": "exploratory", "tone": None, "theme": None},
            {"evidence_id": "E-hold", "origin_group": "S9", "period": "2024-06-01", "rubric": "Бюджет", "media_source": "Сайт", "partition": "holdout", "tone": None, "theme": None},
        ]
    )


def test_media_ingest_preserves_rubric_story_and_source(env, tmp_path):
    project = _project(env)
    path = tmp_path / "oko_sample.csv"
    path.write_text(
        "Дата публикации,Источник,Тип события,Принадлежность рубрикам,ID сюжета,Количество дублей,Канал / Группа / Автор,Направленность,Регионы РФ,text,locator\n"
        "2024-01-15,Местные вести,Новость,Здравоохранение; Поликлиники,STORY-1,2,Редакция,нейтральная,Вологодская область,Открыли кабинет,oko:2\n"
        "2024-01-16,Местные вести,Новость,,STORY-1,2,Редакция,,Вологодская область,Повтор сюжета,oko:3\n",
        encoding="utf-8",
    )
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="media",
        title="oko",
        mapping={"text": "text", "locator": "locator"},
        classification="restricted",
    )
    rows = env["data"].load_rows(imported["dataset_id"])
    first = rows[0]["payload"]
    assert first["rubric"] == "Здравоохранение"
    assert first["media_source"] == "Местные вести"
    assert first["channel"] == "Редакция"
    assert first["origin_group"] == "STORY-1"
    assert first["source_tonality"] == "нейтральная"
    assert rows[0]["origin_group"] == "STORY-1"
    assert rows[1]["payload"]["rubric"] == "Новость"
    env["data"].approve_dataset(imported["dataset_id"])
    split = env["splits"].split_project(project["project_id"])
    env["splits"].approve_split(split["split_id"])
    env["evidence"].materialize_from_datasets(project["project_id"], "Вологодская область", "корпус")
    evidence = env["evidence"].list_for_packet(project["project_id"], kinds=["media"], limit=10)
    assert {item["origin_group"] for item in evidence} == {"STORY-1"}
    assert all(item["period"].startswith("2024-01") for item in evidence)


def test_media_frequency_dedup_tables_coverage_and_holdout(env):
    project = _project(env)
    engine = StatsEngine(env["db"])
    coding = [
        {"evidence_id": "E-1", "theme": "медицина", "tone": "NEGATIVE"},
        {"evidence_id": "E-2", "theme": "медицина", "tone": "NEGATIVE"},
        {"evidence_id": "E-3", "theme": "школа", "tone": "NEUTRAL"},
    ]
    calc = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="media_frequency",
        frame=_media_frame(),
        params={"stage": "post_a03", "coding": coding},
        dataset_hash="h",
        partition_used="exploratory",
    )
    assert calc["status"] == "SUCCEEDED"
    summary = calc["result"]["summary"]
    assert summary["publications_count"] == 4
    assert summary["unique_stories_count"] == 3
    assert summary["coded_count"] == 3
    assert summary["total_count"] == 4
    assert summary["coverage_pct"] == 75.0
    assert summary["peak_period"]["period"] == "2024-01-01"
    periods = [item["period"] for item in calc["result"]["by_period"]]
    assert periods == ["2024-01-01", "2024-01-02"]
    assert calc["result"]["by_period"][0]["unique_stories_count"] == 1
    rubrics = {item["name"]: item for item in calc["result"]["by_rubric"]}
    assert rubrics["Здравоохранение"]["publications_count"] == 3
    assert rubrics["Здравоохранение"]["unique_stories_count"] == 2
    tones = {item["tone"]: item["publications_count"] for item in calc["result"]["by_tone"]}
    assert tones["NEGATIVE"] == 2
    assert tones["UNASSIGNED"] == 1
    assert calc["result"]["rubric_x_tone"]
    assert calc["result"]["period_x_tone"]
    assert calc["result"]["time_series"][0]["media_publications"] == 2
    holdout_ids = {item.get("period") for item in calc["result"]["by_period"]}
    assert "2024-06-01" not in holdout_ids

    isolated, n, _, status = compute_media_frequency(_media_frame(), params={}, partition_used="exploratory")
    assert status == "SUCCEEDED"
    assert n == 4
    assert isolated["summary"]["coded_count"] == 0
    holdout, n_hold, _, status_hold = compute_media_frequency(_media_frame(), params={}, partition_used="holdout")
    assert status_hold == "SUCCEEDED"
    assert n_hold == 1
    assert holdout["summary"]["publications_count"] == 1


def test_media_frequency_registered_before_and_after_a03(env, tmp_path):
    project = _project(env, "B")
    path = tmp_path / "media.csv"
    path.write_text(
        "Дата публикации,Источник,Принадлежность рубрикам,ID сюжета,text,locator\n"
        "2024-02-01,Газета,Здравоохранение,S1,Текст один,m:1\n"
        "2024-02-01,Газета,Здравоохранение,S1,Текст повтор,m:2\n"
        "2024-02-02,ТВ,Образование и культура,S2,Текст два,m:3\n",
        encoding="utf-8",
    )
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="media",
        title="media",
        mapping={"text": "text", "locator": "locator"},
        classification="restricted",
    )
    env["data"].approve_dataset(imported["dataset_id"])
    split = env["splits"].split_project(project["project_id"])
    env["splits"].approve_split(split["split_id"])
    env["evidence"].materialize_from_datasets(project["project_id"], "Вологодская область", "корпус")
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].run_analysis(run["run_id"])
    calcs = env["db"].execute(
        "SELECT calc_id, params_json, result_json, status FROM calculations WHERE run_id=? AND method_id='media_frequency' ORDER BY created_at",
        (run["run_id"],),
    )
    stages = [json.loads(row["params_json"])["stage"] for row in calcs]
    assert "pre_a03" in stages
    assert "post_a03" in stages
    post = next(row for row in calcs if json.loads(row["params_json"])["stage"] == "post_a03")
    result = json.loads(post["result_json"])
    assert result["summary"]["publications_count"] == 3
    assert result["summary"]["unique_stories_count"] == 2
    assert result["summary"]["coded_count"] == 3
    a04 = env["orch"].packets.build(
        project=env["projects"].get(project["project_id"]),
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A04",
        phase="ANALYSIS",
        task_id="t-a04",
    )
    a04_media = [item for item in a04["calculations"] if item["method_id"] == "media_frequency"]
    assert len(a04_media) == 1
    assert (a04_media[0].get("params") or {}).get("stage") == "post_a03"
    assert "by_period" in (a04_media[0].get("result") or {})
    a09 = env["orch"].packets.build(
        project=env["projects"].get(project["project_id"]),
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A09",
        phase="SYNTHESIS",
        task_id="t-a09",
    )
    assert any(item["method_id"] == "media_frequency" for item in a09["calculations"])


def test_media_frequency_export_charts_and_report(env, tmp_path):
    project = _project(env, "B")
    path = tmp_path / "media.csv"
    path.write_text(
        "Дата публикации,Источник,Принадлежность рубрикам,ID сюжета,text,locator\n"
        "2024-03-01,Газета,Здравоохранение,S1,Текст один,m:1\n"
        "2024-03-02,ТВ,Образование и культура,S2,Текст два,m:2\n",
        encoding="utf-8",
    )
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="media",
        title="media",
        mapping={"text": "text", "locator": "locator"},
        classification="restricted",
    )
    env["data"].approve_dataset(imported["dataset_id"])
    split = env["splits"].split_project(project["project_id"])
    env["splits"].approve_split(split["split_id"])
    env["evidence"].materialize_from_datasets(project["project_id"], "Вологодская область", "корпус")
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].run_analysis(run["run_id"])
    env["db"].execute(
        """
        INSERT INTO reports(report_id, run_id, version, payload_json, state, report_hash, exported_paths_json, created_at)
        VALUES ('REP-media', ?, 1, ?, 'DRAFT', 'h', NULL, '2026-01-01')
        """,
        (
            run["run_id"],
            json.dumps(
                {
                    "report_draft": {
                        "title": "Справка",
                        "sections": [{"heading": "Выводы", "paragraphs": [{"text": "Черновик", "claim_ids": []}]}],
                    },
                    "figures": [],
                },
                ensure_ascii=False,
            ),
        ),
    )
    exported = env["reports"].render_and_export(run["run_id"], project["project_id"])
    md = Path(exported["dir"]) / "report.md"
    text = md.read_text(encoding="utf-8")
    assert "Частотный анализ медиапубликаций" in text
    assert "не является измерением общественного мнения" in text
    pngs = list((Path(exported["dir"]) / "figures").glob("media_*.png"))
    assert pngs
    assert all(item.stat().st_size > 0 for item in pngs)
