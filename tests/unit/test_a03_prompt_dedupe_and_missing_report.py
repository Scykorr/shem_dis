from __future__ import annotations

import json
from pathlib import Path

from app.agents.contracts import ContractLibrary
from app.orchestration.packets import _scope_calculations
from app.providers.base import ProviderError

ROOT = Path(__file__).resolve().parents[2]


def test_a03_prompt_requires_coding_for_every_publication_including_neutral():
    text = (ROOT / "contracts" / "prompts" / "A03.txt").read_text(encoding="utf-8")
    root = (ROOT / "prompts" / "A03.txt").read_text(encoding="utf-8")
    assert text == root
    assert "Для каждой публикации пакета обязательно верни отдельную запись coding" in text
    assert "NO_TARGET" in text
    assert "NO_EVALUATION" in text
    assert "не подменяй на NEUTRAL" in text or "не сведены к NEUTRAL" in text
    assert "5.3-tax.2" in text
    compiled = ContractLibrary().compile_prompt("A03", "full")
    assert "Пустой coding недопустим" in compiled["system_instruction"]
    assert "NO_EVALUATION" in compiled["system_instruction"]


def test_scope_calculations_dedupes_prompt_copy_and_keeps_sqlite_full(env, demo_project):
    full = {
        "calc_id": "CALC-media",
        "method_id": "media_frequency",
        "params": {"stage": "post_a03", "coding": [{"evidence_id": "E-1"}]},
        "result": {
            "summary": {"publications_count": 2, "unique_stories_count": 1},
            "by_period": [{"period": "2024-01-01", "publications_count": 2, "tone_counts": {"NEUTRAL": 2}}],
            "by_rubric": [{"name": "Здравоохранение", "publications_count": 2}],
            "by_tone": [{"tone": "NEUTRAL", "publications_count": 2}],
            "by_source": [{"name": "Газета", "publications_count": 2}],
            "time_series": [{"period": "2024-01-01", "media_publications": 2}],
            "period_x_tone": [{"period": "2024-01-01", "tone_counts": {"NEUTRAL": 2}}],
        },
    }
    stored = json.dumps(full["result"], ensure_ascii=False)
    for agent in ("A05", "A07", "A10"):
        scoped = _scope_calculations([full], 40, agent)
        media = [item for item in scoped if item["method_id"] == "media_frequency"]
        assert len(media) == 1
        result = media[0]["result"]
        assert "by_period" in result
        assert "by_rubric" in result
        assert "time_series" not in result
        assert "period_x_tone" not in result
        assert "coding" not in (media[0].get("params") or {})
    assert "time_series" in json.loads(stored)
    assert "period_x_tone" in json.loads(stored)
    assert full["result"]["time_series"]


def test_render_and_export_missing_report_is_graceful(env, demo_project):
    run = env["orch"].create_run(demo_project["project"]["project_id"], provider_mode="MOCK")
    exported = env["reports"].render_and_export(run["run_id"], demo_project["project"]["project_id"])
    assert exported["ok"] is False
    assert exported["error"] == "NO_REPORT"
    assert exported["dir"] is None


def test_a03_failure_marks_run_failed_and_keeps_checkpoints(env, tmp_path):
    project = env["projects"].create(
        {
            "title": "media",
            "question": "одобрение губернатора",
            "criterion": "описание",
            "criterion_status": "approved",
            "scope": {
                "region": "R",
                "period": "2024",
                "population": "корпус",
                "unit_of_analysis": "публикация",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
            "source_variant": "B",
        },
        {"source_variant": "B"},
    )
    path = tmp_path / "media.csv"
    path.write_text(
        "Дата публикации,Источник,Принадлежность рубрикам,ID сюжета,text,locator\n"
        "2024-01-01,Газета,Происшествия,S1,Пожар в районе,m:1\n"
        "2024-01-01,Газета,Погода,S2,Снегопад,m:2\n",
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
    env["evidence"].materialize_from_datasets(project["project_id"], "R", "корпус")
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])

    original = env["orch"].gateway.generate_structured
    calls = {"n": 0}

    def boom(**kwargs):
        if kwargs["envelope"].get("agent_id") == "A03":
            calls["n"] += 1
            if calls["n"] > 1:
                raise ProviderError("A03 refused empty coding", "INVALID", retryable=False)
        return original(**kwargs)

    env["orch"].gateway.generate_structured = boom
    # force two batches by shrinking output budget for this run profile
    run_row = env["orch"].get_run(run["run_id"])
    run_row["config"]["profile"]["max_output_tokens"] = 900
    env["orch"].db.execute(
        "UPDATE runs SET config_json=? WHERE run_id=?",
        (json.dumps(run_row["config"], ensure_ascii=False), run["run_id"]),
    )
    result = env["orch"].run_analysis(run["run_id"])
    assert result["A03"]["status"] == "FAILED"
    assert env["orch"].get_run(run["run_id"])["status"] == "FAILED"
    exported = env["reports"].render_and_export(run["run_id"], project["project_id"])
    assert exported["error"] == "NO_REPORT"
    checkpoints = env["db"].execute(
        "SELECT checkpoint_id FROM a03_batch_checkpoints WHERE run_id=?",
        (run["run_id"],),
    )
    assert checkpoints
