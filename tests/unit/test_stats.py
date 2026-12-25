from __future__ import annotations

import pandas as pd
from scipy import stats

from app.stats.engine import StatsEngine, holm_adjust


def test_pearson_matches_scipy(env):
    frame = pd.DataFrame({"value": [1, 2, 3, 4, 5], "value_b": [2, 1, 4, 3, 6]})
    engine = StatsEngine(env["db"])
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
            "mode": "S",
        }
    )
    calc = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="pearson",
        frame=frame,
        params={"x": "value", "y": "value_b"},
        dataset_hash="h",
        partition_used="exploratory",
    )
    coef, p = stats.pearsonr(frame["value"], frame["value_b"])
    assert calc["status"] == "SUCCEEDED"
    assert abs(calc["result"]["coefficient"] - float(coef)) < 1e-9
    assert calc["n"] == 5


def test_constant_and_small_n_blocked(env):
    engine = StatsEngine(env["db"])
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
            "mode": "S",
        }
    )
    const = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="pearson",
        frame=pd.DataFrame({"value": [1, 1, 1, 1], "value_b": [2, 3, 4, 5]}),
        params={"x": "value", "y": "value_b"},
        dataset_hash="h",
        partition_used="exploratory",
    )
    small = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="pearson",
        frame=pd.DataFrame({"value": [1, 2], "value_b": [2, 3]}),
        params={"x": "value", "y": "value_b"},
        dataset_hash="h",
        partition_used="exploratory",
    )
    missing = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="descriptive",
        frame=pd.DataFrame({"value": [None, None]}),
        params={"column": "value"},
        dataset_hash="h",
        partition_used="exploratory",
    )
    assert const["status"] == "BLOCKED"
    assert small["status"] == "BLOCKED"
    assert missing["status"] == "BLOCKED"


def test_holm():
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert all(0 <= x <= 1 for x in adj)
    assert adj[0] <= adj[1]
