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
    ann = store.list_nlp_annotations([row["publication_id"]], "rule-based-v1")[0]
    assert ann["rubric"] == "Происшествия, ЧС и криминал"
