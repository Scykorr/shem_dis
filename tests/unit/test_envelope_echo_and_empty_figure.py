from __future__ import annotations

import pandas as pd
import pytest

from app.agents.contracts import ContractLibrary
from app.agents.validator import ApplicationValidationError, pin_envelope_ids, validate_output_application
from app.providers.mock_brain import generate_mock_output
from app.report.figures import render_figure


def test_direct_validator_still_rejects_mismatched_task_id(env, demo_project):
    orch = env["orch"]
    run = orch.create_run(demo_project["project"]["project_id"])
    orch.approve_data(run["run_id"])
    orch.transition(run["run_id"], "ANALYSIS")
    envelope = orch.packets.build(
        project=env["projects"].get(demo_project["project"]["project_id"]),
        run=orch.get_run(run["run_id"]),
        agent_id="A01",
        phase="ANALYSIS",
        task_id="TASK-real",
    )
    parsed = generate_mock_output(envelope)
    parsed["task_id"] = "TASK-001"
    with pytest.raises(ApplicationValidationError) as exc:
        validate_output_application(ContractLibrary(), envelope, parsed)
    assert "task_id" in str(exc.value)


def test_orchestrator_pins_echoed_task_id(env, demo_project, monkeypatch):
    orch = env["orch"]
    project_id = demo_project["project"]["project_id"]
    run = orch.create_run(project_id)
    orch.approve_data(run["run_id"])
    orch.run_analysis(run["run_id"])
    orch.run_generation(run["run_id"])
    # generation already succeeded with mock; craft a fresh run for pinned echo
    run = orch.create_run(project_id)
    orch.approve_data(run["run_id"])
    orch.run_analysis(run["run_id"])

    original = orch.gateway.generate_structured

    def mismatched(**kwargs):
        response, parsed = original(**kwargs)
        if kwargs["envelope"]["agent_id"] == "A05":
            parsed["task_id"] = "TASK-001"
            parsed["run_id"] = "RUN-typo"
        return response, parsed

    monkeypatch.setattr(orch.gateway, "generate_structured", mismatched)
    result = orch.run_generation(run["run_id"])
    assert result["output"]["task_id"] == result["input"]["task_id"]
    assert result["output"]["run_id"] == run["run_id"]
    assert result["output"]["agent_id"] == "A05"


def test_pin_envelope_ids_records_note():
    envelope = {"schema_version": "5.1-reg.1", "agent_id": "A09", "run_id": "RUN-1", "task_id": "TASK-9"}
    parsed = {"schema_version": "5.1-reg.1", "agent_id": "A09", "run_id": "RUN-1", "task_id": "TASK-001"}
    notes = pin_envelope_ids(envelope, parsed)
    assert parsed["task_id"] == "TASK-9"
    assert notes


def test_empty_dataframe_figure_writes_placeholder(tmp_path):
    spec = {
        "figure_id": "FIG-001",
        "title": "Пустая таблица",
        "chart_type": "table",
        "caption": "нет строк",
        "alt_text": "пустая таблица",
    }
    rendered = render_figure(spec, pd.DataFrame(), tmp_path)
    png = tmp_path / "FIG-001.png"
    csv = tmp_path / "FIG-001.csv"
    assert png.exists() and png.stat().st_size > 0
    assert csv.exists()
    assert rendered["figure_id"] == "FIG-001"
