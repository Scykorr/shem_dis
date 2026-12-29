from __future__ import annotations

from app.domain.scoring import compute_s
from app.agents.registry import HypothesisRegistry


def test_score_none_if_missing():
    assert compute_s({"empirical_testability": 3}) is None
    s = compute_s(
        {
            "empirical_testability": 5,
            "data_grounding": 5,
            "sociological_relevance": 5,
            "theoretical_grounding": 5,
            "novelty": 5,
            "practical_usefulness": 5,
        }
    )
    assert s == 100


def test_block_not_lifted_by_score_or_coordinator(env, demo_project):
    registry = HypothesisRegistry(env["db"])
    run = env["orch"].create_run(demo_project["project"]["project_id"])
    hyp = {
        "hypothesis_id": "H-1",
        "version": 1,
        "run_id": run["run_id"],
        "parent_version": None,
        "type": "associative",
        "question": "q",
        "statement": "текст",
        "region": "R",
        "period": "2024",
        "unit_of_analysis": "u",
        "level": "aggregate",
        "variables": [{"name": "x", "role": "dependent", "measure": "m"}],
        "mechanism": "m",
        "evidence_for": [],
        "evidence_against": [],
        "alternatives": ["a"],
        "discriminating_implications": ["d"],
        "test_plan": "p",
        "falsification_condition": "f",
        "inconclusive_condition": "i",
        "data_requirements": ["d"],
        "limitations": ["l"],
        "state": "PROPOSED",
        "duplicate_of": None,
        "created_by": "A05",
    }
    registry.save_hypothesis(demo_project["project"]["project_id"], run["run_id"], hyp)
    registry.save_critique(
        run["run_id"],
        {
            "review_id": "REV-1",
            "hypothesis_id": "H-1",
            "version": 1,
            "reviewer_role": "A07",
            "findings": [
                {
                    "criterion": "level",
                    "severity": "BLOCK",
                    "explanation": "неверный уровень",
                    "evidence_ids": [],
                    "calc_ids": [],
                    "required_action": "переформулировать",
                    "discriminating_implications": ["нужно индивидуальное измерение"],
                }
            ],
            "recommendation": "REJECT_METHOD",
        },
    )
    registry.apply_score(
        run["run_id"],
        {
            "hypothesis_id": "H-1",
            "version": 1,
            "empirical_testability": 5,
            "data_grounding": 5,
            "sociological_relevance": 5,
            "theoretical_grounding": 5,
            "novelty": 5,
            "practical_usefulness": 5,
            "rationale": "высокий балл",
        },
    )
    try:
        registry.admit(run["run_id"], "H-1", 1, actor="A11")
        assert False, "BLOCK должен сохраниться"
    except PermissionError:
        pass
    try:
        registry.resolve_block("REV-1", actor="A11", actor_role="A11", reason="попытка координатора")
        assert False
    except PermissionError:
        pass
    registry.resolve_block("REV-1", actor="researcher", actor_role="researcher", reason="документированное решение")
    registry.admit(run["run_id"], "H-1", 1, actor="researcher")
