from __future__ import annotations

import pandas as pd

from app.stats.engine import StatsEngine, bh_adjust, holm_adjust, normalize_multiplicity_method
from app.stats.extended_methods import panel_analysis, regional_positioning, target_attainment
from app.stats.survey_methods import survey_share


def _project(env):
    return env["projects"].create(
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


def test_survey_share_excludes_non_substantive_and_happy(env):
    frame = pd.DataFrame(
        {
            "code": [1, 1, 2, 97, 99, 1],
            "value": [10, 10, 20, 0, 0, 10],
        }
    )
    result, n, warnings, status = survey_share(frame, {"target_code": 1})
    assert status == "SUCCEEDED"
    assert n == 4
    assert result["share_pct"] == 75.0
    assert any("97" in w for w in warnings)

    missing_target = survey_share(frame, {})
    assert missing_target[3] == "NO_TARGET"


def test_survey_share_no_target_code_in_base(env):
    frame = pd.DataFrame({"code": [2, 3, 4], "value": [1, 1, 1]})
    result, n, _, status = survey_share(frame, {"target_code": 1})
    assert status == "NO_TARGET"
    assert result["share_pct"] == 0.0


def test_target_attainment_no_target():
    frame = pd.DataFrame({"value": [50.0]})
    _, _, _, status = target_attainment(frame, {})
    assert status == "NO_TARGET"


def test_panel_blocked_single_period():
    frame = pd.DataFrame(
        {
            "region": ["a", "b", "a", "b"],
            "period": ["2024", "2024", "2024", "2024"],
            "value": [1, 2, 3, 4],
        }
    )
    _, _, _, status = panel_analysis(frame, {})
    assert status == "BLOCKED"


def test_regional_positioning_single_region():
    frame = pd.DataFrame({"region": ["Вологда", "Вологда"], "value": [40, 44]})
    result, _, _, status = regional_positioning(frame, {})
    assert status == "SUCCEEDED"
    assert result["mode"] == "descriptive_single_region"


def test_multiplicity_aliases_and_bh_vs_holm():
    assert normalize_multiplicity_method("Holm") == "holm"
    assert normalize_multiplicity_method("BH") == "bh"
    assert normalize_multiplicity_method("benjamini_hochberg") == "bh"
    p = [0.01, 0.04, 0.03]
    holm = holm_adjust(p)
    bh = bh_adjust(p)
    assert holm != bh
    assert all(0 <= x <= 1 for x in holm + bh)


def test_engine_survey_and_extended_methods(env):
    engine = StatsEngine(env["db"])
    project = _project(env)
    frame = pd.DataFrame(
        {
            "code": [1, 2, 3, 1],
            "group": ["g1", "g1", "g2", "g2"],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    calc = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="survey_polarization",
        frame=frame,
        params={"low_codes": [1], "high_codes": [3]},
        dataset_hash="h",
        partition_used="exploratory",
        exploratory=False,
    )
    assert calc["status"] == "SUCCEEDED"
    assert "extremity_index" in calc["result"]

    anomaly = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="anomaly_detection",
        frame=pd.DataFrame({"value": [1, 2, 2, 3, 100]}),
        params={"method": "iqr"},
        dataset_hash="h2",
        partition_used="exploratory",
        exploratory=False,
    )
    assert anomaly["status"] == "SUCCEEDED"
    assert anomaly["result"]["anomaly_count"] >= 1

    mult = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="multiplicity_adjust",
        frame=frame,
        params={"p_values": [0.01, 0.05], "method": "BH"},
        dataset_hash="h3",
        partition_used="exploratory",
        exploratory=False,
    )
    assert mult["status"] == "SUCCEEDED"
    assert mult["result"]["method"] == "bh"


def test_media_agreement_via_engine(env):
    engine = StatsEngine(env["db"])
    project = _project(env)
    frame = pd.DataFrame(
        {
            "tone": ["POSITIVE", "NEGATIVE", "POSITIVE"],
            "general_sentiment": ["POSITIVE", "POSITIVE", "POSITIVE"],
        }
    )
    calc = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="media_agreement",
        frame=frame,
        params={},
        dataset_hash="hm",
        partition_used="exploratory",
        exploratory=False,
    )
    assert calc["status"] == "SUCCEEDED"
    assert calc["result"]["agreement_count"] == 2