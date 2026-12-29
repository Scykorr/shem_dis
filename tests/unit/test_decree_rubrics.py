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
    ann = store.list_nlp_annotations([row["publication_id"]], "rule-based-v3")[0]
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


NEGATIVE_INCIDENT_HEADLINES = (
    "Как защитить лес от пожара теперь знают школьники из Вытегры",
    "Начальник УМВД России по Вологодской области представил отчет депутатам Законодательного Собрания",
    "Самый ценный груз",
    "Денежное дерево",
)
POSITIVE_INCIDENT_HEADLINES = (
    "Жительница лишилась крупной суммы, поверив мошенникам",
    "В ДТП с автобусом пострадали пассажиры",
    "Пешеход упал под автобус",
    "Мужчина погиб под колёсами поезда",
    "Неизвестные „заминировали“ детскую поликлинику и два детсада в Великом Устюге",
    "С 22 августа ищут Александра Макковеева, родственники просят помощи",
)
NEGATIVE_SVO_HEADLINES = (
    "Фестиваль кружева „Vita Lace“ пройдет летом в Вологде",
    "В Вологде открылся фестиваль чая",
    "Выставка о казаках открылась в музее",
    "Исторические реконструкторы показали бой XIX века",
    "Сторонники «Единой России» провели встречу с жителями",
)
POSITIVE_SVO_HEADLINES = (
    "На Вологодчине учредили памятный знак „За участие в специальной военной операции“",
    "Гуманитарный груз отправили в зону СВО",
    "Участнику СВО вручили медаль",
)


def test_incident_priority_is_title_scoped_and_covers_regressions():
    from app.nlp.rubrics import has_incident_priority, has_svo_anchor

    body_noise = (
        "В тексте статьи упоминаются пожар, суд, полиция, уголовное дело и штраф, "
        "но сама публикация не является оперативной сводкой."
    )
    for title in NEGATIVE_INCIDENT_HEADLINES:
        assert has_incident_priority(body_noise, title=title) is False, title
        annotated = RuleBasedBackend().annotate(body_noise, target_keywords=["губернатор"], title=title)
        assert annotated["rubric"] != "Происшествия, ЧС и криминал", title
    for title in POSITIVE_INCIDENT_HEADLINES:
        assert has_incident_priority(title, title=title) is True, title
        annotated = RuleBasedBackend().annotate(title, target_keywords=["губернатор"], title=title)
        assert annotated["rubric"] == "Происшествия, ЧС и криминал", title
    for title in NEGATIVE_SVO_HEADLINES:
        assert has_svo_anchor(title) is False, title
        annotated = RuleBasedBackend().annotate(title, target_keywords=["губернатор"], title=title)
        assert annotated["rubric"] != "Поддержка участников СВО", title
    for title in POSITIVE_SVO_HEADLINES:
        assert has_svo_anchor(title) is True, title
        annotated = RuleBasedBackend().annotate(title, target_keywords=["губернатор"], title=title)
        assert annotated["rubric"] == "Поддержка участников СВО", title
    assert has_incident_priority("Как защитить лес от пожара теперь знают школьники из Вытегры") is False


def test_r3_closes_fraud_election_and_bare_svo_leaks():
    from app.nlp.rubrics import has_svo_anchor

    backend = RuleBasedBackend()
    fraud = backend.annotate(
        "Суд арестовал обвиняемого по уголовному делу о мошенничестве",
        target_keywords=["губернатор"],
        title="Суд арестовал обвиняемого по уголовному делу о мошенничестве",
    )
    assert fraud["rubric"] == "Происшествия, ЧС и криминал"
    shooting = backend.annotate(
        "Неизвестные устроили расстрел пассажирского транспорта",
        target_keywords=["губернатор"],
        title="Расстрел транспорта в Вологде",
    )
    assert shooting["rubric"] == "Происшествия, ЧС и криминал"
    election = backend.annotate(
        "В регионе началось голосование на выборах депутатов",
        target_keywords=["губернатор"],
        title="Началось голосование на выборах",
    )
    assert election["rubric"] == "Доверие к власти и управление"
    assert has_svo_anchor("В сводке дня коротко упомянули СВО среди прочих тем") is False
    bare = backend.annotate(
        "В сводке дня коротко упомянули СВО среди прочих тем",
        target_keywords=["губернатор"],
        title="Сводка дня",
    )
    assert bare["rubric"] != "Поддержка участников СВО"
    support = backend.annotate(
        "Семьям участников СВО назначили дополнительные выплаты",
        target_keywords=["губернатор"],
        title="Семьям участников СВО назначили выплаты",
    )
    assert support["rubric"] == "Поддержка участников СВО"


def test_a03_schema_requires_closed_rubric_and_validation_splits_metrics():
    from app.agents.contracts import ContractLibrary
    from app.corpus.validate import compare_stage_labels, pair_validation_rows
    from app.nlp.rubrics import RUBRIC_NAMES, snap_a03_coding_rubrics

    schema = ContractLibrary().schema("A03", "output")
    coding = schema["properties"]["output"]["anyOf"][0]["properties"]["coding"]["items"]
    assert "rubric" in coding["required"]
    assert coding["properties"]["rubric"]["enum"] == list(RUBRIC_NAMES)
    snapped = snap_a03_coding_rubrics(
        {"output": {"coding": [{"theme": "Доверие к власти и управление", "rubric": "доверие к власти и управление"}]}}
    )
    assert snapped["output"]["coding"][0]["rubric"] == "Доверие к власти и управление"
    pairs = pair_validation_rows(
        [{"publication_id": "P1", "general_sentiment": "POSITIVE", "rubric": "Поддержка участников СВО"}],
        [{"evidence_id": "E-1", "locator": "P1", "tone": "POSITIVE", "rubric": "Поддержка участников СВО", "theme": "встреча"}],
    )
    metrics = compare_stage_labels(pairs)
    # C44: general_sentiment vs target_tone are different constructs — not a primary κ/F1.
    assert metrics["construct_mismatch"] is True
    assert metrics["tone"]["status"] == "NOT_COMPARABLE_CONSTRUCT"
    assert metrics["tone"]["construct_mismatch"] is True
    assert metrics["reference_kind"] == "llm_reference"
    assert metrics["tone_cross_construct_diagnostic"]["accuracy"] == 1.0
    assert metrics["rubric"]["accuracy"] == 1.0
    assert metrics["rubric"]["cohens_kappa"] == 1.0
    assert coding["properties"]["tone"]["enum"][-1] == "NOT_CODED"
    assert "NO_EVALUATION" in coding["properties"]["tone"]["enum"]


def test_hf_model_version_includes_r3_ruleset():
    from app.nlp.backends import RULESET_VERSION
    from app.nlp.hf_backend import HuggingFaceBackend

    backend = HuggingFaceBackend.__new__(HuggingFaceBackend)
    backend.model_version = (
        "hf:seara/rubert-tiny2-russian-sentiment+intfloat/multilingual-e5-base+" + RULESET_VERSION
    )
    assert RULESET_VERSION == "r3"
    assert backend.model_version.endswith("+r3")
    assert "intfloat/multilingual-e5-base" in backend.model_version


def test_corpus_validate_selects_latest_or_requested_model_version(tmp_path):
    from app.corpus.validate import build_validation_sample

    store = SqliteCorpusStore(tmp_path / "corpus.sqlite")
    path = tmp_path / "oko.csv"
    path.write_text(
        "Дата публикации,Источник,ID сюжета,Заголовок,Текст\n"
        "2024-01-01,Газета,S1,ДТП,ДТП с автобусом\n"
        "2024-02-01,Газета,S2,СВО,Участнику СВО вручили медаль\n",
        encoding="utf-8",
    )
    ingest_path(store, path, region_id="vologda")
    preprocess_region(store, region_id="vologda")
    latest = build_validation_sample(store, region_id="vologda", sample_size=400)
    assert latest["model_version"] == "rule-based-v3"
    assert latest["sample_size"] == 2
    requested = build_validation_sample(
        store,
        region_id="vologda",
        sample_size=400,
        model_version="rule-based-v3",
    )
    assert requested["model_version"] == "rule-based-v3"
    assert requested["annotated"] == 2


def test_build_validation_sample_accepts_datetime_published_at(tmp_path):
    from datetime import datetime

    from app.corpus.validate import build_validation_sample

    store = SqliteCorpusStore(tmp_path / "corpus.sqlite")
    path = tmp_path / "oko.csv"
    path.write_text(
        "Дата публикации,Источник,ID сюжета,Заголовок,Текст\n"
        "2024-01-15,Газета,S1,ДТП,ДТП с автобусом\n",
        encoding="utf-8",
    )
    ingest_path(store, path, region_id="vologda")
    preprocess_region(store, region_id="vologda")
    original = store.list_publications

    def _with_datetime(region_id, *, date_from=None, date_to=None):
        rows = original(region_id, date_from=date_from, date_to=date_to)
        for row in rows:
            row["published_at"] = datetime(2024, 1, 15, 12, 30, 0)
        return rows

    store.list_publications = _with_datetime  # type: ignore[method-assign]
    sample = build_validation_sample(store, region_id="vologda", sample_size=400)
    assert sample["sample_size"] == 1
    assert sample["sample"][0]["period"] == "2024-01"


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
    assert all(item["model_version"] == "rule-based-v3" for item in latest.values())
    forced = preprocess_region(store, region_id="vologda", force=True, batch_size=2)
    assert forced["processed"] == 2
    updated = store.list_nlp_annotations([rows[0]["publication_id"]], "rule-based-v3")
    assert len(updated) == 1
    assert updated[0]["rubric"] == "Происшествия, ЧС и криминал"
