from __future__ import annotations

import numpy as np

from app.corpus.ingest import ingest_path
from app.corpus.store import SqliteCorpusStore
from app.nlp.backends import RuleBasedBackend, score_rubric_embeddings
from app.nlp.preprocess import preprocess_region
from app.nlp.rubrics import RUBRICS, classify_rubric_by_keywords, decree_indicator_coverage


SAMPLES = {
    "Доверие к власти и управление": "Губернатор отчитался о работе правительства региона",
    "Демография и здравоохранение": "В поликлинике открыли новый кабинет врача",
    "Доходы населения и бедность": "Выросла заработная плата и снизилась бедность",
    "Физическая культура и спорт": "На стадионе прошли массовые спортивные соревнования",
    "Поддержка участников СВО": "Семьям участников СВО назначили дополнительные выплаты",
    "Образование и таланты молодёжи": "Школьники победили на региональной олимпиаде",
    "Добровольчество и воспитание": "Волонтёры провели акцию патриотического воспитания",
    "Жильё, строительство и среда (ЖКХ)": "Начался капремонт и благоустройство дворов ЖКХ",
    "Дороги и общественный транспорт": "Отремонтировали дороги и обновили автобусные маршруты",
    "Экология и окружающая среда": "Ликвидировали свалку и снизили загрязнение воздуха",
    "Инвестиции, экономика и МСП": "В регион привлекли инвестиции и поддержали малый бизнес МСП",
    "Цифровая зрелость и цифровизация": "Цифровизация госуслуг ускорила получение справок онлайн",
    "Происшествия, ЧС и криминал": "На трассе произошло ДТП, есть пострадавшие",
    "Погода, быт и прочие новости": "Завтра ожидается снег и сильный ветер",
}


def test_decree_taxonomy_covers_all_21_indicators_and_14_rubrics():
    assert len(RUBRICS) == 14
    assert decree_indicator_coverage() == set(range(1, 22))
    assert sum(1 for item in RUBRICS if item.is_kpi) == 12
    assert sum(1 for item in RUBRICS if not item.is_kpi) == 2
    for item in RUBRICS:
        assert item.code and item.name and item.prototype_text and item.keywords


def test_rule_backend_classifies_all_14_rubrics_and_empty_text():
    backend = RuleBasedBackend()
    for name, text in SAMPLES.items():
        annotated = backend.annotate(text, target_keywords=["губернатор"])
        assert annotated["rubric"] == name
        assert 0.0 <= annotated["rubric_confidence"] <= 1.0
        assert "target_tone" not in annotated
    empty = backend.annotate("   ", target_keywords=["губернатор"])
    assert empty["rubric"] == "Не указана"
    assert classify_rubric_by_keywords("ДТП на мосту")[0] == "Происшествия, ЧС и криминал"


def test_embedding_similarity_picks_rubric_with_mocked_vectors():
    dim = 14
    prototypes = np.eye(dim)
    # first text aligns with rubric 0, second with rubric 12 (incidents)
    texts = np.zeros((2, dim))
    texts[0, 0] = 1.0
    texts[1, 12] = 1.0
    scored = score_rubric_embeddings(texts, prototypes, ["нейтральный текст", "нейтральный текст"])
    assert scored[0]["rubric"] == RUBRICS[0].name
    assert scored[1]["rubric"] == RUBRICS[12].name
    assert all(0.0 <= item["rubric_confidence"] <= 1.0 for item in scored)
    boosted = score_rubric_embeddings(np.zeros((1, dim)), prototypes, ["ДТП на трассе"])
    assert boosted[0]["rubric"] == "Происшествия, ЧС и криминал"


def test_preprocess_writes_decree_rubric_and_force_reprocesses(tmp_path):
    store = SqliteCorpusStore(tmp_path / "corpus.sqlite")
    path = tmp_path / "oko.csv"
    path.write_text(
        "Дата публикации,Источник,ID сюжета,Заголовок,Текст,Принадлежность рубрикам\n"
        "2024-01-01,Газета,S1,ДТП,На трассе произошло ДТП,Происшествия\n",
        encoding="utf-8",
    )
    ingest_path(store, path, region_id="vologda")
    first = preprocess_region(store, region_id="vologda")
    assert first["processed"] == 1
    second = preprocess_region(store, region_id="vologda")
    assert second["processed"] == 0
    assert second["skipped"] == 1
    forced = preprocess_region(store, region_id="vologda", force=True)
    assert forced["processed"] == 1
    row = store.list_publications("vologda")[0]
    assert row["rubric_source"] == "Происшествия"
    ann = store.list_nlp_annotations([row["publication_id"]], "rule-based-v2")[0]
    assert ann["rubric"] == "Происшествия, ЧС и криминал"


VOLOGDA_REGRESSIONS = (
    ("Как защитить лес от пожара теперь знают школьники из Вытегры", "Образование и таланты молодёжи"),
    ("В Вологде представили эскиз памятника основателю города", "Погода, быт и прочие новости"),
    ("ДТП с автобусом", "Происшествия, ЧС и криминал"),
    ("Мужчина погиб под колесами поезда", "Происшествия, ЧС и криминал"),
    ("Жительница лишилась крупной суммы, поверив мошенникам", "Происшествия, ЧС и криминал"),
    ("Неизвестные «заминировали» детскую поликлинику", "Происшествия, ЧС и криминал"),
    ("Участнику СВО вручили медаль, ветерану назначили реабилитацию", "Поддержка участников СВО"),
)


def test_vologda_regression_cases_use_domain_guards():
    backend = RuleBasedBackend()
    for text, expected in VOLOGDA_REGRESSIONS:
        annotated = backend.annotate(text, target_keywords=["губернатор"])
        assert annotated["rubric"] == expected, text
        if expected != "Поддержка участников СВО":
            assert annotated["rubric"] != "Поддержка участников СВО"


def test_embedding_guards_override_wrong_zero_shot_winners():
    dim = 14
    prototypes = np.eye(dim)
    svo_idx = 4
    roads_idx = 8
    digital_idx = 11
    weather_idx = 13
    texts = np.zeros((4, dim))
    texts[0, svo_idx] = 1.0
    texts[1, roads_idx] = 1.0
    texts[2, digital_idx] = 1.0
    texts[3, weather_idx] = 1.0
    scored = score_rubric_embeddings(
        texts,
        prototypes,
        [
            "Как защитить лес от пожара теперь знают школьники из Вытегры",
            "ДТП с автобусом",
            "Жительница лишилась крупной суммы, поверив мошенникам",
            "Неизвестные «заминировали» детскую поликлинику",
        ],
    )
    assert scored[0]["rubric"] != "Поддержка участников СВО"
    assert scored[1]["rubric"] == "Происшествия, ЧС и криминал"
    assert scored[2]["rubric"] == "Происшествия, ЧС и криминал"
    assert scored[3]["rubric"] == "Происшествия, ЧС и криминал"
    svo = score_rubric_embeddings(np.eye(1, dim, svo_idx), prototypes, ["Участнику СВО вручили медаль"])
    assert svo[0]["rubric"] == "Поддержка участников СВО"


def test_e5_prefixes_are_applied_for_queries_and_passages():
    from app.nlp.backends import DEFAULT_RUBRIC_MODEL, HuggingFaceBackend, e5_prefixed_texts

    assert DEFAULT_RUBRIC_MODEL == "intfloat/multilingual-e5-base"
    assert e5_prefixed_texts(["ДТП с автобусом"], query=True) == ["query: ДТП с автобусом"]
    assert e5_prefixed_texts(["описание рубрики"], query=False) == ["passage: описание рубрики"]
    backend = HuggingFaceBackend.__new__(HuggingFaceBackend)
    backend.rubric_model = DEFAULT_RUBRIC_MODEL
    assert backend.prepare_embed_texts(["текст публикации"], query=True) == ["query: текст публикации"]
    assert backend.prepare_embed_texts(["прототип рубрики"], query=False) == ["passage: прототип рубрики"]


def test_sqlite_batch_upsert_and_latest_model_version(tmp_path):
    store = SqliteCorpusStore(tmp_path / "corpus.sqlite")
    path = tmp_path / "oko.csv"
    path.write_text(
        "Дата публикации,Источник,ID сюжета,Заголовок,Текст\n"
        "2024-01-01,Газета,S1,ДТП,ДТП с автобусом\n"
        "2024-01-02,Газета,S2,СВО,Участнику СВО вручили медаль\n",
        encoding="utf-8",
    )
    ingest_path(store, path, region_id="vologda")
    rows = store.list_publications("vologda")
    first = [
        {
            "annotation_id": f"NLP-old-{index}",
            "publication_id": row["publication_id"],
            "region_id": "vologda",
            "model_version": "hf:old+cointegrated/rubert-tiny2",
            "rubric": "Погода, быт и прочие новости",
            "rubric_confidence": 0.2,
            "general_sentiment": "NEUTRAL",
            "sentiment_confidence": 0.2,
            "mentions_target": False,
            "target_entities": [],
            "processed_at": "2026-01-01T00:00:00Z",
        }
        for index, row in enumerate(rows)
    ]
    assert store.save_nlp_annotations_batch(first) == 2
    second = preprocess_region(store, region_id="vologda", batch_size=1)
    assert second["processed"] == 2
    latest = {
        item["publication_id"]: item
        for item in store.list_latest_nlp_annotations([row["publication_id"] for row in rows])
    }
    assert all(item["model_version"] == "rule-based-v2" for item in latest.values())
    forced = preprocess_region(store, region_id="vologda", force=True, batch_size=2)
    assert forced["processed"] == 2
    updated = store.list_nlp_annotations([rows[0]["publication_id"]], "rule-based-v2")
    assert len(updated) == 1
    assert updated[0]["rubric"] == "Происшествия, ЧС и криминал"
