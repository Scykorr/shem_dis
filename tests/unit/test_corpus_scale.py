from __future__ import annotations

import json
from pathlib import Path

from app.corpus.ddl import postgres_month_partition_sql, postgres_region_partition_sql, postgres_schema_sql, postgres_slice_query
from app.corpus.ingest import dedupe_key, ingest_path
from app.corpus.store import SqliteCorpusStore
from app.nlp.backends import RuleBasedBackend
from app.nlp.pipeline import preprocess_region
from app.orchestration.a03_scale import dedupe_stories, propagate_story_coding, select_targeted_evidence
from app.stats.engine import StatsEngine
from app.stats.media_frequency import compute_media_frequency
from app.stats.validation import classification_metrics, cohens_kappa, stratified_sample
import pandas as pd


def test_sqlite_corpus_ingest_dedupes_title_and_date(tmp_path):
    store = SqliteCorpusStore(tmp_path / "corpus.sqlite")
    path = tmp_path / "oko.csv"
    path.write_text(
        "Дата публикации,Источник,ID сюжета,Заголовок,Текст,Ссылка\n"
        "2024-01-01,Газета,S1,Пожар,Пожар в районе,https://example.local/1\n"
        "2024-01-01,Газета,S1,Пожар,Пожар в районе,https://example.local/1\n"
        "2024-01-02,Газета,S2,Погода,Снегопад,https://example.local/2\n",
        encoding="utf-8",
    )
    result = ingest_path(store, path, region_id="vologda", region_name="Вологодская область")
    assert result["inserted"] == 2
    assert result["duplicates"] == 1
    rows = store.list_publications("vologda")
    assert len(rows) == 2
    assert rows[0]["url"] == "https://example.local/1"
    assert dedupe_key("Пожар", "2024-01-01") == dedupe_key("пожар", "2024-01-01")
    mode = store.connect().execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"


def test_postgres_ddl_partitioning_and_slice_query():
    sql = postgres_schema_sql()
    assert "PARTITION BY LIST (region_id)" in sql
    assert "PARTITION BY RANGE (published_month)" in sql
    assert "JSONB" in sql
    assert "corpus_media_frequency_monthly" in sql
    assert "LEFT JOIN LATERAL" in sql
    from app.corpus.store import POSTGRES_NLP_UPSERT_SQL
    assert "ON CONFLICT (publication_id, model_version) DO UPDATE SET" in POSTGRES_NLP_UPSERT_SQL
    assert "rubric_confidence = EXCLUDED.rubric_confidence" in POSTGRES_NLP_UPSERT_SQL
    assert "sentiment_confidence = EXCLUDED.sentiment_confidence" in POSTGRES_NLP_UPSERT_SQL
    assert "target_entities = EXCLUDED.target_entities" in POSTGRES_NLP_UPSERT_SQL
    region_sql = postgres_region_partition_sql("vologda")
    month_sql = postgres_month_partition_sql("vologda", "2024-01")
    assert "FOR VALUES IN ('vologda')" in region_sql
    assert "FROM ('2024-01-01') TO ('2024-02-01')" in month_sql
    query = postgres_slice_query()
    assert "region_id = %s" in query
    assert "published_at" in query


def test_rule_nlp_separates_general_sentiment_and_target_mention(tmp_path):
    store = SqliteCorpusStore(tmp_path / "corpus.sqlite")
    path = tmp_path / "oko.csv"
    path.write_text(
        "Дата публикации,Источник,ID сюжета,Заголовок,Текст\n"
        "2024-01-01,Газета,S1,Пожар,Пожар на складе без оценки власти\n"
        "2024-01-02,Газета,S2,Губернатор,Губернатор поддержал ремонт школы\n",
        encoding="utf-8",
    )
    ingest_path(store, path, region_id="vologda")
    result = preprocess_region(store, region_id="vologda", target_keywords=["губернатор"])
    assert result["processed"] == 2
    rows = store.list_publications("vologda")
    anns = {item["publication_id"]: item for item in store.list_nlp_annotations([r["publication_id"] for r in rows], "rule-based-v3")}
    fire = next(row for row in rows if "Пожар" in (row["title"] or ""))
    gov = next(row for row in rows if "Губернатор" in (row["title"] or ""))
    assert anns[fire["publication_id"]]["general_sentiment"] == "NEGATIVE"
    assert anns[fire["publication_id"]]["mentions_target"] is False
    assert anns[fire["publication_id"]]["rubric"] == "Происшествия, ЧС и криминал"
    assert anns[gov["publication_id"]]["mentions_target"] is True
    assert anns[gov["publication_id"]]["rubric"] == "Доверие к власти и управление"
    backend = RuleBasedBackend()
    annotated = backend.annotate("Губернатор поддержал проект", target_keywords=["губернатор"])
    assert annotated["general_sentiment"] in {"POSITIVE", "NEGATIVE", "NEUTRAL"}
    assert "target_tone" not in annotated


def test_media_frequency_keeps_general_sentiment_apart_from_target_tone():
    frame = pd.DataFrame(
        [
            {"evidence_id": "E-1", "origin_group": "S1", "period": "2024-01-01", "rubric": "Происшествия", "partition": "exploratory", "general_sentiment": "NEGATIVE", "tone": "NEUTRAL"},
            {"evidence_id": "E-2", "origin_group": "S2", "period": "2024-01-02", "rubric": "Власть", "partition": "exploratory", "general_sentiment": "POSITIVE", "tone": "POSITIVE"},
        ]
    )
    result, n, _, status = compute_media_frequency(frame, params={"stage": "post_a03"}, partition_used="exploratory")
    assert status == "SUCCEEDED"
    assert n == 2
    general = {item["name"]: item["publications_count"] for item in result["by_general_sentiment"]}
    target = {item["tone"]: item["publications_count"] for item in result["by_target_tone"]}
    assert general["NEGATIVE"] == 1
    assert target["NEUTRAL"] == 1
    assert "general_sentiment" in result["sentiment_distinction"]
    assert "target_tone" in result["sentiment_distinction"]


def test_stratified_sample_and_validation_metrics():
    rows = []
    for i in range(12):
        rows.append({"evidence_id": f"E-{i:02d}", "period": f"2024-0{(i % 3) + 1}", "rubric": "A" if i % 2 == 0 else "B"})
    sample = stratified_sample(rows, sample_size=6)
    assert len(sample) == 6
    assert len({item["evidence_id"] for item in sample}) == 6
    metrics = classification_metrics(["POSITIVE", "NEGATIVE", "NEUTRAL", "NEUTRAL"], ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE"])
    assert metrics["accuracy"] == 0.75
    assert 0 <= metrics["macro_f1"] <= 1
    assert "confusion_matrix" in metrics
    assert cohens_kappa(["A", "A", "B"], ["A", "A", "B"]) == 1.0


def test_story_dedup_propagation_and_targeted_selection():
    shared = "Губернатор открыл школу в районе и встретился с жителями"
    evidence = [
        {"evidence_id": "E-1", "origin_group": "S1", "excerpt_or_value": shared, "period": "2024-01-01", "locator": "loc-e1"},
        {"evidence_id": "E-2", "origin_group": "S1", "excerpt_or_value": shared + ".", "period": "2024-01-02", "locator": "loc-e2"},
        {"evidence_id": "E-3", "origin_group": "S2", "excerpt_or_value": "другой сюжет", "period": "2024-02-01", "locator": "loc-e3"},
    ]
    reps, members = dedupe_stories(evidence)
    assert len(reps) == 2
    assert members["E-2"] == ["E-1", "E-2"] or set(members["E-2"]) == {"E-1", "E-2"}
    coding = [
        {
            "evidence_id": "E-2",
            "origin_group": "S1",
            "theme": "тема",
            "tone": "NO_EVALUATION",
            "rubric": "Доверие к власти и управление",
            "primary_rubric": "R01",
            "target": "губернатор",
            "locator": "loc-e2",
            "rationale": "предмет упомянут без оценки",
        }
    ]
    propagated = propagate_story_coding(coding, members, {item["evidence_id"]: item for item in evidence})
    ids = {row["evidence_id"] for row in propagated}
    assert ids == {"E-1", "E-2"}
    copied = next(row for row in propagated if row["evidence_id"] == "E-1")
    assert copied.get("propagated_from_story") is True
    assert copied.get("canonical_publication_id") == "E-2"
    assert copied.get("audit_id")
    assert "E-2" in copied["rationale"]
    assert copied["locator"] == "loc-e1"
    assert copied["tone"] == "NO_EVALUATION"
    assert copied["theme"] == "тема"
    assert copied["rubric"] == "Доверие к власти и управление"
    representative = next(row for row in propagated if row["evidence_id"] == "E-2")
    assert representative["locator"] == "loc-e2"
    assert representative.get("propagated_from_story") is False
    selected = select_targeted_evidence(
        evidence,
        {"E-1": {"mentions_target": False, "rubric": "A"}, "E-2": {"mentions_target": True, "rubric": "A"}, "E-3": {"mentions_target": False, "rubric": "B"}},
        sample_size=1,
    )
    assert any(item["evidence_id"] == "E-2" for item in selected)


def test_story_dedup_skips_materially_different_member_text():
    evidence = [
        {"evidence_id": "E-1", "origin_group": "S1", "excerpt_or_value": "короткий иной текст", "period": "2024-01-01", "locator": "loc-e1"},
        {
            "evidence_id": "E-2",
            "origin_group": "S1",
            "excerpt_or_value": "совершенно другая длинная публикация про ремонт дорог и мостов",
            "period": "2024-01-02",
            "locator": "loc-e2",
        },
    ]
    _reps, members = dedupe_stories(evidence)
    coding = [
        {
            "evidence_id": "E-2",
            "origin_group": "S1",
            "theme": "дороги",
            "tone": "NEUTRAL",
            "rubric": "Дороги и общественный транспорт",
            "target": "губернатор",
            "locator": "loc-e2",
            "rationale": "нет оценки",
        }
    ]
    propagated = propagate_story_coding(coding, members, {item["evidence_id"]: item for item in evidence})
    skipped = next(row for row in propagated if row["evidence_id"] == "E-1")
    assert skipped.get("requires_direct_coding") is True
    assert skipped.get("tone") == "NOT_CODED"
    assert skipped.get("propagated_from_story") is False
    assert skipped.get("locator") == "loc-e1"
    assert skipped.get("audit_id")


def test_story_dedup_a03_resume_keeps_checkpoints(env, tmp_path):
    project = env["projects"].create(
        {
            "title": "media",
            "question": "губернатор",
            "criterion": "описание",
            "criterion_status": "approved",
            "scope": {"region": "R", "period": "2024", "population": "корпус", "unit_of_analysis": "публикация", "level": "aggregate"},
            "target_material": "справка",
            "mode": "M",
            "source_variant": "B",
        },
        {"source_variant": "B", "a03_mode": "targeted", "story_dedup": True, "validation_sample_size": 10},
    )
    path = tmp_path / "media.csv"
    path.write_text(
        "Дата публикации,Источник,Принадлежность рубрикам,ID сюжета,text,locator\n"
        "2024-01-01,Газета,Власть,S1,Губернатор открыл школу,m:1\n"
        "2024-01-02,Газета,Власть,S1,Губернатор открыл школу повтор,m:2\n"
        "2024-01-03,Газета,Погода,S2,Снегопад,m:3\n",
        encoding="utf-8",
    )
    imported = env["data"].import_source(
        project_id=project["project_id"],
        file_path=path,
        kind="media",
        title="media",
        mapping={"text": "text", "locator": "locator", "origin_group": "ID сюжета"},
        classification="restricted",
    )
    env["data"].approve_dataset(imported["dataset_id"])
    split = env["splits"].split_project(project["project_id"])
    env["splits"].approve_split(split["split_id"])
    env["evidence"].materialize_from_datasets(project["project_id"], "R", "корпус")
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["orch"].approve_data(run["run_id"])
    env["orch"].transition(run["run_id"], "ANALYSIS")
    result = env["orch"].execute_agent(run["run_id"], "A03", "ANALYSIS")
    coding = (result["output"].get("output") or {}).get("coding") or []
    assert len(coding) == 3
    assert any("перенесено с представителя сюжета" in (row.get("rationale") or "") for row in coding)
    assert "story_representative_id" not in coding[0]
    assert any(row.get("propagated_from_story") is True for row in coding)
    assert all(row.get("audit_id") for row in coding)
    assert all(row.get("canonical_publication_id") for row in coding)
    evidence_rows = env["db"].execute(
        "SELECT evidence_id, locator FROM evidence WHERE project_id=?",
        (project["project_id"],),
    )
    locator_by_id = {row["evidence_id"]: row["locator"] for row in evidence_rows}
    for row in coding:
        assert row["locator"] == locator_by_id[row["evidence_id"]]
    usage = env["orch"].get_run(run["run_id"]).get("usage") or {}
    assert usage.get("a03_scale", {}).get("unique_stories_coded") == 2
    assert usage.get("a03_scale", {}).get("publications_count") == 3
    checkpoints = env["db"].execute("SELECT checkpoint_id FROM a03_batch_checkpoints WHERE run_id=?", (run["run_id"],))
    assert checkpoints


def test_annotation_validation_registered_in_stats_engine(env):
    project = env["projects"].create(
        {
            "title": "t",
            "question": "q",
            "criterion": "c",
            "criterion_status": "draft",
            "scope": {"region": "R", "period": "2024", "population": "agg", "unit_of_analysis": "u", "level": "aggregate"},
            "target_material": "справка",
            "mode": "S",
        }
    )
    calc = StatsEngine(env["db"]).run(
        project_id=project["project_id"],
        run_id=None,
        method_id="annotation_validation",
        frame=pd.DataFrame({"value": [1]}),
        params={"pairs": [{"stage1": "NEGATIVE", "stage2": "NEUTRAL"}, {"stage1": "POSITIVE", "stage2": "POSITIVE"}]},
        dataset_hash="h",
        partition_used="exploratory",
    )
    assert calc["status"] == "SUCCEEDED"
    assert calc["result"]["n"] == 2
    assert "cohens_kappa" in calc["result"]
