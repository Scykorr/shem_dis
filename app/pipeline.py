from __future__ import annotations

import json
from typing import Any

from app.orchestration.engine import Orchestrator
from app.report.builder import ReportBuilder


def run_demo_cycle(orch: Orchestrator, reports: ReportBuilder, project_id: str) -> dict[str, Any]:
    run = orch.create_run(project_id, mode="M", provider_mode="MOCK")
    run_id = run["run_id"]
    orch.approve_data(run_id)
    analysis = orch.run_analysis(run_id)
    generation = orch.run_generation(run_id)
    critique = orch.run_critique_round(run_id)
    hyps = orch.registry.list_latest(run_id)
    admitted = []
    for hyp in hyps:
        blocks = orch.registry.active_blocks(run_id, hyp["hypothesis_id"])
        if blocks:
            continue
        try:
            orch.admit_hypothesis(run_id, hyp["hypothesis_id"], hyp["version"])
            admitted.append(hyp["hypothesis_id"])
        except PermissionError:
            continue
    if orch.get_run(run_id)["status"] == "CRITIQUE":
        orch.transition(run_id, "SELECTION", actor="researcher")
    plans = orch.db.execute("SELECT plan_id, plan_hash FROM test_plans WHERE run_id=?", (run_id,))
    test = None
    if plans:
        locked = orch.lock_plan(run_id, plans[0]["plan_id"])
        test = orch.run_holdout_test(run_id, locked["plan_id"], locked["plan_hash"])
    status = orch.get_run(run_id)["status"]
    if status in {"TESTING", "NO_TEST_DATA"}:
        orch.transition(run_id, "SYNTHESIS", actor="researcher")
    extra = orch._analysis_artifacts(run_id)
    tests = orch.db.execute("SELECT payload_json FROM test_results WHERE run_id=?", (run_id,))
    extra.append(
        {
            "kind": "test_results",
            "artifact_id": "ART-tests",
            "version": 1,
            "payload": {"items": [json.loads(r["payload_json"]) for r in tests]},
        }
    )
    synth = orch.execute_agent(
        run_id,
        "A09",
        "SYNTHESIS",
        extra_artifacts=extra,
    )
    if (synth.get("output") or {}).get("status") == "BLOCKED":
        raise RuntimeError("A09 вернул BLOCKED: " + "; ".join((synth.get("output") or {}).get("limitations") or []))
    orch.transition(run_id, "HUMAN_REVIEW", actor="researcher")
    reports.approve_claims(run_id, "researcher")
    orch.transition(run_id, "EDITING", actor="researcher")
    claims = reports.load_claims(run_id)
    brief_row = orch.db.execute_one(
        "SELECT * FROM artifacts WHERE run_id=? AND kind='brief' ORDER BY created_at DESC", (run_id,)
    )
    brief_payload = json.loads(brief_row["payload_json"]) if brief_row else {}
    edit = orch.execute_agent(
        run_id,
        "A10",
        "EDITING",
        extra_artifacts=[
            {"kind": "approved_claims", "artifact_id": "ART-claims", "version": 1, "payload": {"claims": claims}},
            {"kind": "approved_brief", "artifact_id": "ART-brief", "version": 1, "payload": brief_payload},
            {"kind": "visualization_data", "artifact_id": "ART-viz", "version": 1, "payload": {"calc_ids": []}},
        ],
    )
    if (edit.get("output") or {}).get("status") == "BLOCKED":
        raise RuntimeError("A10 вернул BLOCKED: " + "; ".join((edit.get("output") or {}).get("limitations") or []))
    orch.transition(run_id, "FINAL_VERIFY", actor="researcher")
    orch.execute_agent(
        run_id,
        "A08",
        "FINAL_VERIFY",
        extra_artifacts=[
            {"kind": "claims", "artifact_id": "ART-claims2", "version": 1, "payload": {"claims": claims}},
            {"kind": "report_draft", "artifact_id": "ART-rep", "version": 1, "payload": edit["output"].get("output") or {}},
        ],
    )
    verify = reports.final_verify(run_id, project_id)
    exported = reports.render_and_export(run_id, project_id)
    return {
        "run_id": run_id,
        "analysis": {k: bool(v.get("output") or v.get("error")) for k, v in analysis.items()},
        "generation": generation.get("output", {}).get("status"),
        "critique": list(critique),
        "admitted": admitted,
        "test": test,
        "synthesis": synth.get("output", {}).get("status"),
        "editing": edit.get("output", {}).get("status"),
        "verify": verify,
        "export": exported,
        "status": orch.get_run(run_id)["status"],
        "label": exported["label"],
    }
