from __future__ import annotations

import json

import pandas as pd
import pytest
from scipy import stats

from app.data.evidence import format_tabular_excerpt
from app.agents.validator import ApplicationValidationError
from app.providers.gateway import BudgetExceeded
from app.stats.engine import StatsEngine


def _project_payload():
    return {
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
        "mode": "S",
    }


def test_tabular_excerpt_includes_indicator_and_unit(env, demo_project):
    project = demo_project["project"]
    rows = env["evidence"].list_for_packet(project["project_id"], kinds=["statistics"], limit=40)
    assert rows
    labeled = [item for item in rows if isinstance(item["excerpt_or_value"], str)]
    assert labeled
    sample = labeled[0]
    assert "Учебный показатель" in sample["excerpt_or_value"]
    assert "ед." in sample["excerpt_or_value"]
    assert sample["period"]
    assert sample["excerpt_or_value"] != "10"
    stored = env["db"].execute(
        "SELECT excerpt_or_value, period FROM evidence WHERE project_id=? AND kind='statistics'",
        (project["project_id"],),
    )
    assert any("Учебный показатель:" in (row["excerpt_or_value"] or "") for row in stored)
    payload = json.loads(
        env["db"].execute(
            "SELECT payload_json FROM dataset_rows WHERE dataset_id=?",
            (demo_project["imported"]["dataset_id"],),
        )[0]["payload_json"]
    )
    assert payload["value"] not in (None, "")
    float(payload["value"])

    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    packet = env["orch"].packets.build(
        project=env["projects"].get(project["project_id"]),
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A01",
        phase="ANALYSIS",
        task_id="t-label",
    )
    item = packet["evidence"][0]
    assert isinstance(item["excerpt_or_value"], str)
    assert "Учебный показатель:" in item["excerpt_or_value"]
    assert item["period"]
    env["orch"].library.validate("A01", "input", packet)

    assert format_tabular_excerpt({"indicator_name": "Одобрение", "unit": "%"}, 53) == "Одобрение: 53 %"
    assert format_tabular_excerpt({"metric": "бедность"}, "12.8") == "бедность: 12.8"


def test_local_default_output_token_limit_and_budget_exceeded_marks_failed(env, demo_project):
    project_id = demo_project["project"]["project_id"]
    local = env["orch"].create_run(project_id, provider_mode="LOCAL")
    mock = env["orch"].create_run(project_id, provider_mode="MOCK")
    override = env["orch"].create_run(
        project_id,
        provider_mode="LOCAL",
        budget={
            "output_tokens_limit": 12345,
            "output_tokens_used": 0,
            "input_tokens_used": 0,
            "remaining_tokens": 12345,
        },
    )
    assert local["budget"]["output_tokens_limit"] == 1_000_000
    assert mock["budget"]["output_tokens_limit"] == 200_000
    assert override["budget"]["output_tokens_limit"] == 12345

    env["db"].execute(
        """
        INSERT INTO sources(source_id, project_id, kind, title, provenance, source_hash, license_or_access, original_path, classification, created_at)
        VALUES ('S-media-budget', ?, 'media', 'oko', 'test', 'hash', 'open', 'oko.xlsx', 'open_aggregated', '2026-01-01')
        """,
        (project_id,),
    )
    env["db"].execute(
        """
        INSERT INTO evidence(
            evidence_id, project_id, source_id, dataset_id, locator, excerpt_or_value,
            unit, region, period, population, evidence_status, origin_group, partition,
            limitations_json, kind
        ) VALUES ('E-media-budget', ?, 'S-media-budget', NULL, 'oko:1', 'статья', NULL, ?, '2024-01', 'корпус', 'TEXT_CLAIM', 'G-1', 'exploratory', ?, 'media')
        """,
        (project_id, demo_project["project"]["passport"]["scope"]["region"], json.dumps(["тест"], ensure_ascii=False)),
    )

    run = env["orch"].create_run(project_id, provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    env["orch"].execute_agent(run["run_id"], "A01", "ANALYSIS")
    used_after_a01 = env["orch"].get_run(run["run_id"])["budget"]["output_tokens_used"]
    assert used_after_a01 > 0

    def boom(**kwargs):
        kwargs["budget"]["output_tokens_used"] = (kwargs["budget"].get("output_tokens_used") or 0) + 17
        raise BudgetExceeded("Достигнут бюджет запуска")

    env["orch"].gateway.generate_structured = boom
    with pytest.raises((BudgetExceeded, ApplicationValidationError)):
        env["orch"].execute_agent(run["run_id"], "A03", "ANALYSIS")

    task = env["db"].execute_one(
        "SELECT status, error FROM tasks WHERE run_id=? AND agent_id='A03' ORDER BY created_at DESC",
        (run["run_id"],),
    )
    assert task["status"] == "FAILED"
    assert "бюджет" in (task["error"] or "").lower()
    saved = env["orch"].get_run(run["run_id"])["budget"]
    assert saved["output_tokens_used"] >= used_after_a01 + 17
    assert saved["output_tokens_limit"] == 200_000


def test_pearson_long_format_two_indicators(env):
    engine = StatsEngine(env["db"])
    project = env["projects"].create(_project_payload())
    frame = pd.DataFrame(
        {
            "period": ["2020", "2021", "2022", "2023", "2024", "2020", "2021", "2022", "2023", "2024"],
            "indicator_name": ["бедность"] * 5 + ["одобрение"] * 5,
            "indicator_code": ["POV"] * 5 + ["APR"] * 5,
            "value": [12.8, 10.1, 7.4, 5.0, 3.2, 61.0, 58.0, 55.0, 53.0, 43.0],
            "partition": ["exploratory"] * 10,
        }
    )
    calc = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="pearson",
        frame=frame,
        params={"indicator_a": "POV", "indicator_b": "APR"},
        dataset_hash="h",
        partition_used="exploratory",
    )
    left = frame[frame["indicator_code"] == "POV"]["value"].tolist()
    right = frame[frame["indicator_code"] == "APR"]["value"].tolist()
    coef, pvalue = stats.pearsonr(left, right)
    assert calc["status"] == "SUCCEEDED"
    assert calc["n"] == 5
    assert abs(calc["result"]["coefficient"] - float(coef)) < 1e-9
    assert abs(calc["result"]["p_value"] - float(pvalue)) < 1e-9

    auto = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="spearman",
        frame=frame,
        params={},
        dataset_hash="h",
        partition_used="exploratory",
    )
    assert auto["status"] == "SUCCEEDED"
    assert auto["n"] == 5

    short = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="pearson",
        frame=frame[frame["period"].isin(["2020", "2021"])],
        params={"series_a": "бедность", "series_b": "одобрение"},
        dataset_hash="h",
        partition_used="exploratory",
    )
    assert short["status"] == "FAILED"
    assert "пересекающихся периодов" in " ".join(short["warnings"])
