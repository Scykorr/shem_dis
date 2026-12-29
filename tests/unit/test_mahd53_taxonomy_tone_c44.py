from __future__ import annotations

from app.corpus.validate import compare_stage_labels, pair_validation_rows
from app.nlp.rubrics import RUBRIC_BY_ID, RUBRICS, TAXONOMY_VERSION, canonical_rubric, snap_a03_coding_rubrics


def test_taxonomy_5_3_tax_2_has_r01_r14():
    assert TAXONOMY_VERSION == "5.3-tax.2"
    assert [item.id for item in RUBRICS] == [f"R{i:02d}" for i in range(1, 15)]
    assert RUBRICS[0].name == "Доверие к власти и управление"
    assert RUBRICS[12].is_kpi is False
    assert RUBRICS[13].is_kpi is False
    assert canonical_rubric("R05") == "Поддержка участников СВО"
    assert RUBRIC_BY_ID["R13"].code == "incidents"


def test_snap_sets_primary_rubric_from_russian_name():
    parsed = snap_a03_coding_rubrics(
        {"output": {"coding": [{"rubric": "Образование и таланты молодёжи", "theme": "школа"}]}}
    )
    row = parsed["output"]["coding"][0]
    assert row["rubric"] == "Образование и таланты молодёжи"
    assert row["primary_rubric"] == "R06"


def test_c44_same_construct_tone_is_comparable():
    pairs = [
        {
            "truth": "POSITIVE",
            "pred": "POSITIVE",
            "construct_a": "target_tone",
            "construct_b": "target_tone",
            "a03_rubric": "R01",
            "stage1_rubric": "Доверие к власти и управление",
        }
    ]
    metrics = compare_stage_labels(pairs, reference_kind="independent_expert")
    assert metrics["construct_mismatch"] is False
    assert metrics["tone"]["accuracy"] == 1.0
    assert metrics["reference_kind"] == "independent_expert"
    assert metrics["rubric"]["accuracy"] == 1.0


def test_pair_validation_rows_tag_cross_construct():
    pairs = pair_validation_rows(
        [{"publication_id": "P1", "general_sentiment": "NEGATIVE", "rubric": "Погода, быт и прочие новости"}],
        [{"evidence_id": "E-1", "locator": "P1", "tone": "NO_TARGET", "rubric": "Погода, быт и прочие новости"}],
    )
    assert pairs[0]["construct_a"] == "target_tone"
    assert pairs[0]["construct_b"] == "general_sentiment"
    metrics = compare_stage_labels(pairs)
    assert metrics["tone"]["status"] == "NOT_COMPARABLE_CONSTRUCT"
