from __future__ import annotations

import json

from app.orchestration.a03_batch import plan_a03_batches
from app.providers.base import ProviderError


def _project(env):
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
            "source_variant": "B",
        },
        {"source_variant": "B"},
    )


def _load_media(env, tmp_path, n: int = 12):
    project = _project(env)
    path = tmp_path / "media.csv"
    lines = ["Дата публикации,Источник,Принадлежность рубрикам,ID сюжета,text,locator"]
    for i in range(n):
        lines.append(f"2024-04-{(i % 9) + 1:02d},Газета,Здравоохранение,S{i},Текст публикации {i},m:{i}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    return project


def test_media_frequency_scoped_out_of_a01_a02_and_a03_batches(env, tmp_path):
    project = _load_media(env, tmp_path, n=6)
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    env["orch"]._register_media_frequency(env["orch"].get_run(run["run_id"]), stage="pre_a03")
    project_row = env["projects"].get(project["project_id"])
    run_row = env["orch"].get_run(run["run_id"])
    for agent in ("A01", "A02"):
        packet = env["orch"].packets.build(
            project=project_row,
            run=run_row,
            agent_id=agent,
            phase="ANALYSIS",
            task_id=f"t-{agent}",
        )
        assert all(item["method_id"] != "media_frequency" for item in packet["calculations"])

    captured = []
    original = env["orch"].gateway.generate_structured

    def probe(**kwargs):
        captured.append(kwargs["envelope"])
        return original(**kwargs)

    env["orch"].gateway.generate_structured = probe
    env["orch"].execute_agent(run["run_id"], "A03", "ANALYSIS")
    a03_packets = [item for item in captured if item.get("agent_id") == "A03"]
    assert a03_packets
    for packet in a03_packets:
        media = [item for item in packet.get("calculations") or [] if item.get("method_id") == "media_frequency"]
        assert len(media) <= 1
        if media:
            blob = json.dumps(media[0].get("result") or {}, ensure_ascii=False)
            assert "by_period" not in blob
            assert "by_rubric" not in blob
            assert len(blob.encode("utf-8")) < 500
            assert "publications_count" in blob


def test_a03_batch_checkpoints_resume_after_interruption(env, tmp_path):
    project = _load_media(env, tmp_path, n=12)
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    profile = env["orch"]._profile(env["orch"].get_run(run["run_id"]))
    envelope = env["orch"].packets.build(
        project=env["projects"].get(project["project_id"]),
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A03",
        phase="ANALYSIS",
        task_id="t-plan",
    )
    batches = plan_a03_batches(envelope, profile, env["orch"].library)
    assert len(batches) > 1

    original = env["orch"].gateway.generate_structured
    calls = {"n": 0}

    def flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ProviderError("simulated A03 interruption", "TIMEOUT", retryable=False)
        return original(**kwargs)

    env["orch"].gateway.generate_structured = flaky
    try:
        env["orch"].execute_agent(run["run_id"], "A03", "ANALYSIS")
        raised = False
    except Exception:
        raised = True
    assert raised
    checkpoints = env["db"].execute(
        "SELECT evidence_ids_hash, payload_json FROM a03_batch_checkpoints WHERE run_id=?",
        (run["run_id"],),
    )
    assert len(checkpoints) == 1
    task = env["db"].execute_one(
        "SELECT status FROM tasks WHERE run_id=? AND agent_id='A03' ORDER BY created_at DESC",
        (run["run_id"],),
    )
    assert task["status"] == "FAILED"

    resumed_calls = {"n": 0}

    def resume_probe(**kwargs):
        resumed_calls["n"] += 1
        return original(**kwargs)

    env["orch"].gateway.generate_structured = resume_probe
    result = env["orch"].execute_agent(run["run_id"], "A03", "ANALYSIS")
    assert resumed_calls["n"] == len(batches) - 1
    merged = result["output"]
    coded = {row["evidence_id"] for row in (merged.get("output") or {}).get("coding") or []}
    assert len(coded) == 12
    post = env["db"].execute(
        "SELECT params_json, result_json, status FROM calculations WHERE run_id=? AND method_id='media_frequency'",
        (run["run_id"],),
    )
    post_rows = [row for row in post if json.loads(row["params_json"]).get("stage") == "post_a03"]
    assert post_rows
    assert json.loads(post_rows[-1]["result_json"])["summary"]["coded_count"] == 12

    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    baseline_project = _load_media(env, baseline_dir, n=12)
    baseline = env["orch"].create_run(baseline_project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(baseline["run_id"])
    env["orch"].transition(baseline["run_id"], "ANALYSIS")
    env["orch"].gateway.generate_structured = original
    uninterrupted = env["orch"].execute_agent(baseline["run_id"], "A03", "ANALYSIS")
    resumed_coding = sorted(
        (row["evidence_id"], row["tone"], row["theme"])
        for row in (merged.get("output") or {}).get("coding") or []
    )
    baseline_coding = sorted(
        (row["evidence_id"], row["tone"], row["theme"])
        for row in ((uninterrupted["output"].get("output") or {}).get("coding") or [])
    )
    assert len(resumed_coding) == len(baseline_coding) == 12
    assert {tone for _, tone, _ in resumed_coding} == {tone for _, tone, _ in baseline_coding}
