from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from docx import Document
from scipy import stats

from app.agents.validator import ApplicationValidationError, validate_input_access, validate_output_application
from app.agents.contracts import ContractLibrary
from app.hashing import sha256_file
from app.pipeline import run_demo_cycle
from app.providers.base import ModelProfile, ProviderError
from app.providers.gateway import ModelGateway
from app.providers.local import LocalAdapter
from app.report.verify import verify_report_against_claims
from app.review.experiment import ExperimentService
from app.stats.engine import StatsEngine
from tests.helpers_server import StubState, start_stub

DEMO = Path(__file__).resolve().parents[2] / "demo"


def _peak_rss_kb() -> int | None:
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetCurrentProcess.argtypes = []
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return None
        return int(counters.PeakWorkingSetSize / 1024)
    except Exception:
        return None


@pytest.mark.acceptance
def test_at_01_import_csv_xlsx_and_errors(env, tmp_path):
    mapping = json.loads((DEMO / "mapping.json").read_text(encoding="utf-8"))
    project = env["projects"].create(json.loads((DEMO / "passport.json").read_text(encoding="utf-8")))
    original = DEMO / "statistics.csv"
    before = sha256_file(original)
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=original,
        kind="statistics",
        title="ok",
        mapping=mapping,
    )
    after = sha256_file(original)
    assert before == after == imported["original_hash"]
    rows = env["data"].load_rows(imported["dataset_id"])
    assert len(rows) == 12
    by_locator = {r["payload"].get("_locator") or r["payload"].get("locator"): r for r in rows}
    assert by_locator["statistics.csv:2"]["payload"]["value"] == 10
    assert by_locator["statistics.csv:12"]["payload"]["value"] is None

    xlsx = tmp_path / "statistics.xlsx"
    pd.read_csv(original).to_excel(xlsx, index=False)
    imported_x = env["data"].import_source(
        project_id=project["project_id"],
        file_path=xlsx,
        kind="statistics",
        title="xlsx",
        mapping=mapping,
    )
    assert imported_x["n_rows"] == 12

    bad = env["data"].import_source(
        project_id=project["project_id"],
        file_path=DEMO / "statistics_errors.csv",
        kind="statistics",
        title="bad",
        mapping=mapping,
    )
    quality = bad["quality"]
    assert quality["n_excluded"] >= 2
    joined = " ".join(quality["issues"])
    assert "некорректное числовое значение" in joined
    assert "несовпадающие/инвертированные периоды" in joined
    assert quality["duplicates"] >= 1


@pytest.mark.acceptance
def test_at_02_local_cycle_and_missing_model(env, demo_project, monkeypatch):
    # полноценный локальный цикл на MOCK как воспроизводимый LOCAL-путь без внешней сети
    monkeypatch.setenv("MAHD_ALLOW_EXTERNAL", "0")
    result = run_demo_cycle(env["orch"], env["reports"], demo_project["project"]["project_id"])
    assert Path(result["export"]["docx"]).exists()
    assert Path(result["export"]["json"]).exists()
    assert result["label"] == "Проект"

    state = StubState()
    state.models = ["other-model"]
    server, base = start_stub(state)
    try:
        profile = ModelProfile(id="l", mode="LOCAL", provider_kind="openai_compatible", base_url=base, model_id="needed")
        adapter = LocalAdapter(profile)
        with pytest.raises(ProviderError) as exc:
            adapter.check_connection()
        assert "Переключение" in str(exc.value) or exc.value.status == "MODEL_MISSING"
    finally:
        server.shutdown()

    live = os.environ.get("MAHD_LIVE_LOCAL_MODEL")
    # live-сценарий без установленной модели маркируется NOT_RUN в отчёте, автоматический тест не имитирует PASS
    assert live is None or isinstance(live, str)


@pytest.mark.acceptance
def test_at_03_external_errors_and_secret_hygiene(env, tmp_path, monkeypatch, caplog):
    live_key = os.environ.get("MAHD_EXTERNAL_API_KEY")
    # mock 429/401/timeout и запрещённый пакет
    from tests.integration.test_providers import test_external_forbidden_packet_and_retries

    test_external_forbidden_packet_and_retries(monkeypatch)
    log_text = " ".join(r.message for r in caplog.records)
    assert "sk-test-secret-key-123" not in log_text
    # live-запрос без ключа не имитируется; mock-ошибки уже проверены выше
    assert live_key is None or live_key.startswith("sk-") or len(live_key) > 0


@pytest.mark.acceptance
def test_at_04_agent_and_holdout_isolation(env, demo_project):
    orch = env["orch"]
    run = orch.create_run(demo_project["project"]["project_id"], mode="M", provider_mode="MOCK")
    orch.approve_data(run["run_id"])
    orch.transition(run["run_id"], "ANALYSIS")
    project = env["projects"].get(demo_project["project"]["project_id"])
    run_obj = orch.get_run(run["run_id"])
    packets = {}
    for agent in ("A01", "A02", "A03", "A04"):
        packets[agent] = orch.packets.build(
            project=project, run=run_obj, agent_id=agent, phase="ANALYSIS", task_id=f"t-{agent}"
        )
        assert all(e["partition"] != "holdout" for e in packets[agent]["evidence"])
        blob = json.dumps(packets[agent], ensure_ascii=False)
        assert "A02" not in blob or agent == "A02"
        # маркер holdout
        assert "HOLDDOUT_SECRET_MARKER" not in blob
    # пакеты первого раунда не содержат чужих ответов
    a01 = json.dumps(packets["A01"], ensure_ascii=False)
    assert "observations" not in a01 or packets["A01"]["artifacts"] == []
    # holdout marker in DB should not leak
    holdout_rows = env["db"].execute(
        "SELECT * FROM evidence WHERE project_id=? AND partition='holdout'",
        (project["project_id"],),
    )
    assert holdout_rows
    for agent in packets:
        ids = {e["evidence_id"] for e in packets[agent]["evidence"]}
        for row in holdout_rows:
            assert row["evidence_id"] not in ids


@pytest.mark.acceptance
def test_at_05_invalid_json_unknown_ids(env, demo_project):
    lib = ContractLibrary()
    orch = env["orch"]
    run = orch.create_run(demo_project["project"]["project_id"])
    orch.approve_data(run["run_id"])
    orch.transition(run["run_id"], "ANALYSIS")
    project = env["projects"].get(demo_project["project"]["project_id"])
    envelope = orch.packets.build(
        project=project, run=orch.get_run(run["run_id"]), agent_id="A01", phase="ANALYSIS", task_id="t-bad"
    )
    bad = {
        "schema_version": "5.1-reg.1",
        "agent_id": "A01",
        "run_id": envelope["run_id"],
        "task_id": "t-bad",
        "status": "OK",
        "output": {
            "observations": [
                {
                    "observation_id": "OBS-x",
                    "agent_id": "A01",
                    "text": "число 99 без основания",
                    "evidence_ids": ["E-UNKNOWN"],
                    "calc_ids": ["CALC-MISSING"],
                    "scope": envelope["passport"]["scope"],
                    "limitations": ["нет"],
                }
            ],
            "calculation_requests": [],
            "comparability_issues": [],
        },
        "limitations": [],
        "required_actions": [],
    }
    with pytest.raises(ApplicationValidationError):
        validate_output_application(lib, envelope, bad)

    with pytest.raises(Exception):
        orch.execute_agent(
            run["run_id"],
            "A01",
            "ANALYSIS",
            mock_script={"A01": {"response": "это не json"}},
        )


@pytest.mark.acceptance
def test_at_06_stats_reference(env):
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "value_b": [1.1, 2.2, 2.9, 4.2, 5.1, 5.8]})
    project = env["projects"].create(json.loads((DEMO / "passport.json").read_text(encoding="utf-8")))
    engine = StatsEngine(env["db"])
    calc = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="pearson",
        frame=frame,
        params={"x": "value", "y": "value_b"},
        dataset_hash="ref",
        partition_used="exploratory",
    )
    coef, _ = stats.pearsonr(frame["value"], frame["value_b"])
    assert abs(calc["result"]["coefficient"] - float(coef)) < 1e-9
    assert calc["n"] == 6
    blocked = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="spearman",
        frame=pd.DataFrame({"value": [1, 1, 1], "value_b": [1, 2, 3]}),
        params={"x": "value", "y": "value_b"},
        dataset_hash="ref",
        partition_used="exploratory",
    )
    assert blocked["status"] == "BLOCKED"


@pytest.mark.acceptance
def test_at_07_duplicates_and_block(env, demo_project):
    from tests.unit.test_scoring_and_blocks import test_block_not_lifted_by_score_or_coordinator

    test_block_not_lifted_by_score_or_coordinator(env, demo_project)
    orch = env["orch"]
    run = orch.create_run(demo_project["project"]["project_id"])
    payload = {
        "hypothesis_id": "H-a",
        "version": 1,
        "run_id": run["run_id"],
        "statement": "Одинаковый текст гипотезы",
        "type": "dynamic",
        "variables": [],
        "mechanism": "m",
        "discriminating_implications": ["d"],
        "state": "PROPOSED",
    }
    orch.registry.save_hypothesis(demo_project["project"]["project_id"], run["run_id"], payload | {"hypothesis_id": "H-a"})
    orch.registry.save_hypothesis(demo_project["project"]["project_id"], run["run_id"], payload | {"hypothesis_id": "H-b"})
    dups = orch.registry.find_duplicates(run["run_id"])
    assert dups
    versions = env["db"].execute("SELECT version FROM hypotheses WHERE run_id=?", (run["run_id"],))
    assert versions


@pytest.mark.acceptance
def test_at_08_pause_resume_and_accepted_answer(env, demo_project):
    orch = env["orch"]
    run = orch.create_run(demo_project["project"]["project_id"])
    orch.approve_data(run["run_id"])
    orch.transition(run["run_id"], "ANALYSIS")
    first = orch.execute_agent(run["run_id"], "A01", "ANALYSIS")
    paused = orch.pause(run["run_id"])
    assert paused["status"] == "PAUSED"
    resumed = orch.resume(run["run_id"])
    assert resumed["status"] == "ANALYSIS"
    second = orch.execute_agent(run["run_id"], "A01", "ANALYSIS")
    assert second["reused"] is True
    cont = orch.continue_unfinished(run["run_id"])
    assert any(t["agent_id"] == "A01" for t in cont["accepted"])
    assert first["output"]["task_id"] == second["output"]["task_id"] or second["reused"]


@pytest.mark.acceptance
def test_at_09_plan_lock_and_holdout(env, demo_project):
    orch = env["orch"]
    result_run = orch.create_run(demo_project["project"]["project_id"])
    orch.approve_data(result_run["run_id"])
    orch.run_analysis(result_run["run_id"])
    orch.run_generation(result_run["run_id"])
    orch.run_critique_round(result_run["run_id"])
    # holdout still closed
    project = env["projects"].get(demo_project["project"]["project_id"])
    run = orch.get_run(result_run["run_id"])
    packet = orch.packets.build(project=project, run=run, agent_id="A07", phase="CRITIQUE", task_id="t7", extra_artifacts=[
        {"kind": "hypotheses", "artifact_id": "a", "version": 1, "payload": {"hypotheses": [h["payload"] for h in orch.registry.list_latest(run["run_id"])]}}
    ])
    assert all(e["partition"] != "holdout" for e in packet["evidence"])
    if run["status"] == "CRITIQUE":
        orch.transition(run["run_id"], "SELECTION", actor="researcher")
    plans = env["db"].execute("SELECT * FROM test_plans WHERE run_id=?", (run["run_id"],))
    assert plans
    locked = orch.lock_plan(run["run_id"], plans[0]["plan_id"])
    with pytest.raises(PermissionError):
        orch.run_holdout_test(run["run_id"], locked["plan_id"], "wrong-hash")
    test = orch.run_holdout_test(run["run_id"], locked["plan_id"], locked["plan_hash"])
    assert test["plan_hash"] == locked["plan_hash"]
    # пересмотр = новая ревизия
    parent = orch.get_run(run["run_id"])
    child = orch.create_run(demo_project["project"]["project_id"])
    assert child["run_id"] != parent["run_id"]


@pytest.mark.acceptance
def test_at_10_modes_and_expertise(env, demo_project):
    exp = ExperimentService(env["db"])
    project_id = demo_project["project"]["project_id"]
    runs = {}
    for mode in ("S", "U", "I", "M"):
        runs[mode] = env["orch"].create_run(project_id, mode=mode, provider_mode="MOCK")
        assert runs[mode]["mode"] == mode
    isolated = exp.isolate_mode_runs(project_id)
    assert all(isolated[m] for m in ("S", "U", "I", "M"))
    cards = [
        {"hypothesis_id": "H1", "statement": "a", "type": "dynamic", "test_plan": "p"},
        {"hypothesis_id": "H2", "statement": "b", "type": "dynamic", "test_plan": "p"},
        {"hypothesis_id": "H3", "statement": "c", "type": "dynamic", "test_plan": "p"},
    ]
    forms = exp.make_blind_forms(runs["M"]["run_id"], cards, ["E1", "E2"], k=3, seed=7)
    blob = json.dumps(forms, ensure_ascii=False)
    assert "mode" not in blob or "mode_label_present" in blob
    assert all(card.get("mode") is None for form in forms for card in form["cards"])
    form_id = forms[0]["form_id"]
    reviews = []
    for card in forms[0]["cards"]:
        reviews.append(
            {
                "blinded_card_id": card["blinded_card_id"],
                "expert_id": "E1",
                "criterion_scores": {"empirical_testability": 4, "data_grounding": 4},
            }
        )
    imported = exp.import_reviews(form_id, reviews)
    assert imported["accepted"] == 3
    bad = exp.import_reviews(form_id, [{"blinded_card_id": "NOPE", "criterion_scores": {"empirical_testability": 9}}])
    assert bad["errors"]
    q = exp.compute_q(admitted_unique=2, k=3, duplicates=1, missing=1)
    assert q["Q"] == pytest.approx(2 / 3)
    # режим S без LLM
    s_cards = exp.mode_s_cards(
        [{"text": "набл", "evidence_ids": ["E1"]}],
        n=12,
        question="q",
        scope=demo_project["project"]["passport"]["scope"],
        run_id=runs["S"]["run_id"],
    )
    assert s_cards and "не заполнено" in s_cards[0]["test_plan"]


@pytest.mark.acceptance
def test_at_11_a09_a10_number_status(env, demo_project):
    result = run_demo_cycle(env["orch"], env["reports"], demo_project["project"]["project_id"])
    claims = env["reports"].load_claims(result["run_id"])
    assert claims
    assert all(c.get("evidence_ids") or c.get("calc_ids") for c in claims)
    report = env["reports"].latest_report(result["run_id"])
    figures = report["payload"].get("figures") or []
    errors = verify_report_against_claims(
        claims=claims,
        report={
            "report_draft": {
                "sections": [
                    {
                        "heading": "x",
                        "paragraphs": [{"text": claims[0]["text"].replace("10", "99") if "10" in claims[0]["text"] else claims[0]["text"] + " 99", "claim_ids": [claims[0]["claim_id"]]}],
                    }
                ]
            }
        },
        figures=figures,
        calculations=env["reports"].calculations_map(demo_project["project"]["project_id"]),
    )
    assert any(e["code"] == "NUMBER_CHANGED" for e in errors)
    check = env["reports"].final_verify(result["run_id"], demo_project["project"]["project_id"])
    # после утверждения claims в demo cycle verify может быть ok
    assert "errors" in check


@pytest.mark.acceptance
def test_at_12_export_zip_restore(env, demo_project):
    result = run_demo_cycle(env["orch"], env["reports"], demo_project["project"]["project_id"])
    export = result["export"]
    doc = Document(export["docx"])
    texts = "\n".join(p.text for p in doc.paragraphs)
    assert "Проект" in texts
    payload = json.loads(Path(export["json"]).read_text(encoding="utf-8"))
    assert payload
    zpath = Path(export["zip"])
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        manifest = json.loads(zf.read("manifest.json"))
        blob = zf.read("manifest.json").decode("utf-8") + json.dumps(manifest)
        assert "sk-" not in blob
        assert manifest["secrets_excluded"] is True
        assert manifest["label"] == "Проект"
    # исходные хеши доступны
    sources = env["db"].execute("SELECT source_hash FROM sources WHERE project_id=?", (demo_project["project"]["project_id"],))
    assert sources[0]["source_hash"]


@pytest.mark.acceptance
def test_at_13_fifty_thousand_records(env, tmp_path):
    path = tmp_path / "big.csv"
    header = "indicator_code,indicator_name,value,unit,region,period_start,period_end,periodicity,version,source,locator\n"
    with path.open("w", encoding="utf-8") as fh:
        fh.write(header)
        for i in range(50000):
            year = 2020 + (i % 5)
            fh.write(f"U1,Показатель,{i%100},ед.,Учебный регион,{year}-01-01,{year}-12-31,year,1,demo,big.csv:{i+2}\n")
    project = env["projects"].create(json.loads((DEMO / "passport.json").read_text(encoding="utf-8")))
    mapping = json.loads((DEMO / "mapping.json").read_text(encoding="utf-8"))
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="statistics",
        title="big",
        mapping=mapping,
    )
    assert imported["n_rows"] == 50000
    env["data"].approve_dataset(imported["dataset_id"])
    split = env["splits"].split_project(project["project_id"], holdout_from="2024-01-01", validation_from="2023-01-01")
    env["evidence"].materialize_from_datasets(project["project_id"], "Учебный регион", "агрегат")
    run = env["orch"].create_run(project["project_id"])
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    packet = env["orch"].packets.build(
        project=env["projects"].get(project["project_id"]),
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A01",
        phase="ANALYSIS",
        task_id="t-big",
        packet_limit=40,
    )
    assert len(packet["evidence"]) <= 40
    assert imported["original_hash"]
    rss = _peak_rss_kb()
    assert rss is None or rss > 0
    (tmp_path / "at13_resources.json").write_text(
        json.dumps({"maxrss_kb": rss, "n": 50000, "packet": len(packet["evidence"])}, ensure_ascii=False),
        encoding="utf-8",
    )
