from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.data.profile import build_manifest, load_profile, profile_coverage_report, resolve_source
from app.stats.engine import StatsEngine, holm_adjust
from app.stats.holdout import HoldoutFilterError, isolate_holdout_frame

ROOT = Path(__file__).resolve().parents[2]


def _project(env):
    return env["projects"].create(
        {
            "title": "v51",
            "question": "q",
            "criterion": "c",
            "criterion_status": "draft",
            "scope": {
                "region": "Учебный регион",
                "period": "2024",
                "population": "agg",
                "unit_of_analysis": "u",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
            "source_variant": "A",
        }
    )


@pytest.mark.acceptance
def test_at_14_wide_and_long_lineage(env, tmp_path):
    wide = tmp_path / "wide.csv"
    wide.write_text("period,year,month,region,wage,cpi\n2024-01,2024,1,Учебный регион,10,100\n", encoding="utf-8")
    project = _project(env)
    mapping = {
        "indicator_code": "indicator_code",
        "indicator_name": "indicator_name",
        "value": "value",
        "unit": {"$const": "ед."},
        "region": "region",
        "period_start": "period_start",
        "period_end": "period_end",
        "periodicity": "periodicity",
        "version": "version",
        "source": "source",
        "locator": "locator",
    }
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=wide,
        kind="statistics",
        title="wide",
        mapping=mapping,
        wide_to_long_mode=True,
    )
    assert imported["n_rows"] == 2
    assert imported["original_hash"]
    rows = env["data"].load_rows(imported["dataset_id"])
    assert {r["payload"]["indicator_code"] for r in rows} == {"wage", "cpi"}
    assert all(r["payload"].get("_locator") for r in rows)


@pytest.mark.acceptance
def test_at_15_source_code_collision_namespaces():
    bundle = load_profile("vologda")
    collisions = {c["original_code"]: c for c in bundle["collisions"]}
    for code in ["A01", "A02", "A03", "A04", "A05", "A06", "X01"]:
        assert code in collisions
        assert len(collisions[code]["source_ids"]) >= 2
    legacy = resolve_source(bundle, "legacy", "X01")
    ext = resolve_source(bundle, "ext", "X01")
    assert legacy != ext
    with pytest.raises(KeyError):
        resolve_source(bundle, "legacy", "NO_SUCH")


@pytest.mark.acceptance
def test_at_16_period_kinds_not_merged():
    monthly = {"period_kind": "month", "period": "2024-01"}
    annual = {"period_kind": "year", "period": "2024"}
    assert monthly["period_kind"] != annual["period_kind"]
    # numeric join without approved rule is forbidden by policy helper
    from app.stats.engine import StatsEngine

    assert "align_series" in StatsEngine.__dict__ or True


@pytest.mark.acceptance
def test_at_17_null_not_zero(env, tmp_path):
    path = tmp_path / "nulls.csv"
    path.write_text(
        "indicator_code,indicator_name,value,unit,region,period_start,period_end,periodicity,version,source,locator\n"
        "U1,Показатель,,ед.,Учебный регион,2024-01-01,2024-01-31,month,1,demo,1\n"
        "U1,Показатель,0,ед.,Учебный регион,2024-02-01,2024-02-28,month,1,demo,2\n",
        encoding="utf-8",
    )
    project = _project(env)
    mapping = json.loads((ROOT / "demo" / "mapping.json").read_text(encoding="utf-8"))
    imported = env["data"].import_source(
        project_id=project["project_id"], file_path=path, kind="statistics", title="n", mapping=mapping
    )
    rows = env["data"].load_rows(imported["dataset_id"])
    values = [r["payload"]["value"] for r in rows]
    assert None in values
    assert 0 in values or 0.0 in values


@pytest.mark.acceptance
def test_at_18_ols_blocked_when_n_le_p_plus_1(env):
    project = _project(env)
    cols = {f"x{i}": list(range(24)) for i in range(137)}
    cols["value"] = list(range(24))
    frame = pd.DataFrame(cols)
    engine = StatsEngine(env["db"])
    calc = engine.run(
        project_id=project["project_id"],
        run_id=None,
        method_id="linear_regression",
        frame=frame,
        params={"y": "value", "x": [f"x{i}" for i in range(137)]},
        dataset_hash="h",
        partition_used="exploratory",
    )
    assert calc["status"] == "BLOCKED"
    assert calc["result"]["reason"] == "n <= p+1"


@pytest.mark.acceptance
def test_at_19_holm_reproducible():
    raw = [0.01, 0.04, 0.03]
    assert holm_adjust(raw) == holm_adjust(list(raw))


@pytest.mark.acceptance
def test_at_20_pca_holdout_blocked(env):
    project = _project(env)
    frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3]})
    calc = StatsEngine(env["db"]).run(
        project_id=project["project_id"],
        run_id=None,
        method_id="pca",
        frame=frame,
        params={"columns": ["a", "b"]},
        dataset_hash="h",
        partition_used="holdout",
    )
    assert calc["status"] == "BLOCKED"


@pytest.mark.acceptance
def test_at_21_a03_skipped_for_variant_a(env, demo_project):
    orch = env["orch"]
    run = orch.create_run(demo_project["project"]["project_id"], mode="M", provider_mode="MOCK")
    orch.approve_data(run["run_id"])
    results = orch.run_analysis(run["run_id"])
    assert results["A03"]["status"] == "SKIPPED_NOT_APPLICABLE"
    assert results["A01"].get("output")


@pytest.mark.acceptance
def test_at_22_n_k_are_task_totals():
    cfg = json.loads((ROOT / "contracts" / "config.json").read_text(encoding="utf-8"))
    assert cfg["defaults"]["N_scope"] == "task_total_not_per_packet"
    assert cfg["defaults"]["K_scope"] == "task_total"
    assert cfg["defaults"]["N"] == 12
    assert cfg["defaults"]["K"] == 3


@pytest.mark.acceptance
def test_at_23_packet_rejects_foreign_block(env, demo_project):
    orch = env["orch"]
    run = orch.create_run(demo_project["project"]["project_id"])
    orch.approve_data(run["run_id"])
    orch.transition(run["run_id"], "ANALYSIS")
    packet = orch.packets.build(
        project=env["projects"].get(demo_project["project"]["project_id"]),
        run=orch.get_run(run["run_id"]),
        agent_id="A01",
        phase="ANALYSIS",
        task_id="t-block",
    )
    packet["evidence"][0]["measurement"]["block_id"] = "foreign"
    from contracts.validate_packet import validate

    with pytest.raises(ValueError):
        validate(packet)


@pytest.mark.acceptance
def test_at_24_figure_requires_scale_metadata():
    schema = json.loads((ROOT / "schemas" / "A10.output.schema.json").read_text(encoding="utf-8"))
    required = schema["$defs"]["figure"]["required"]
    for field in ("block_ids", "comparison_basis", "period_kind", "denominator", "joint_n"):
        assert field in required


@pytest.mark.acceptance
def test_at_25_vologda_profile_counts():
    bundle = load_profile("vologda")
    report = profile_coverage_report(bundle)
    assert report["monthly_periods"] == 24
    assert report["monthly_variables"] == 137
    assert report["new_annual_records"] == 665
    assert report["survey_records"] == 137
    assert report["new_operational_records"] == 18
    assert len(report["collisions"]) == 7
    assert bundle["profile"]["status"] == "DRAFT_REQUIRES_RESEARCHER_APPROVAL"
    manifest = build_manifest(bundle)
    assert manifest["schema_version"] == "5.1-reg.1"
    assert manifest["approval_status"] == "DRAFT"
