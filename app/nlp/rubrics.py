from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = r"0-9a-zа-яё"


@dataclass(frozen=True)
class Rubric:
    code: str
    name: str
    decree_indicators: tuple[int, ...]
    is_kpi: bool
    prototype_text: str
    keywords: tuple[str, ...]


RUBRICS: tuple[Rubric, ...] = (
    Rubric(
        code="trust_governance",
        name="Доверие к власти и управление",
        decree_indicators=(1,),
        is_kpi=True,
        prototype_text=(
            "Оценка работы губернатора, правительства области и органов власти: "
            "доверие жителей, кадровые назначения, отчёты чиновников, обращения граждан "
            "и качество государственного управления. Не происшествия и не выплаты участникам СВО."
        ),
        keywords=(
            "губернатор", "правительств", "администрац", "власт", "довери", "чиновник",
            "исполнительн", "госуправлен", "обращен", "региональн власт",
        ),
    ),
    Rubric(
        code="demography_health",
        name="Демография и здравоохранение",
        decree_indicators=(2, 3, 4),
        is_kpi=True,
        prototype_text=(
            "Рождаемость, смертность, продолжительность жизни и работа медицины: "
            "поликлиники, больницы, врачи, лекарства, диспансеризация и доступность лечения. "
            "Плановая работа здравоохранения, без криминала и угроз взрыва."
        ),
        keywords=(
            "рождаем", "смертн", "демограф", "здравоохран", "больниц", "поликлиник",
            "врач", "медицин", "лекарств", "диспансер", "пациент", "госпитал",
        ),
    ),
    Rubric(
        code="income_poverty",
        name="Доходы населения и бедность",
        decree_indicators=(5, 18),
        is_kpi=True,
        prototype_text=(
            "Зарплаты, пенсии, пособия, прожиточный минимум, уровень бедности "
            "и доходы семей. Социальная поддержка малоимущих, без сообщений о кражах и мошенничестве."
        ),
        keywords=(
            "доход", "зарплат", "заработн", "пенси", "бедност", "прожиточн",
            "малоимущ", "пособи", "стоимост жизн", "инфляц",
        ),
    ),
    Rubric(
        code="sport",
        name="Физическая культура и спорт",
        decree_indicators=(6,),
        is_kpi=True,
        prototype_text=(
            "Массовый спорт, тренировки, стадионы, спортивные школы, ГТО, матчи и соревнования. "
            "Новости о занятиях физкультурой, без дорожных аварий."
        ),
        keywords=("спорт", "физкультур", "стадион", "гто", "соревнован", "чемпионат", "тренир"),
    ),
    Rubric(
        code="svo_support",
        name="Поддержка участников СВО",
        decree_indicators=(7,),
        is_kpi=True,
        prototype_text=(
            "Меры поддержки участников специальной военной операции и их семей: выплаты, "
            "медали, реабилитация ветеранов боевых действий, помощь мобилизованным и контрактникам, "
            "гуманитарные грузы бойцам. Только тексты, где прямо говорится о СВО или ветеранах боевых действий."
        ),
        keywords=(
            "участник сво", "ветеран сво", "боец сво", "мобилизован", "контрактник",
            "защитник отечеств", "ветеран боев", "специальн военн",
        ),
    ),
    Rubric(
        code="education_talent",
        name="Образование и таланты молодёжи",
        decree_indicators=(8, 9),
        is_kpi=True,
        prototype_text=(
            "Школы, колледжи, вузы, учителя, уроки, олимпиады и поддержка талантливых детей. "
            "Учебные занятия и профилактические уроки для школьников, включая занятия о безопасности."
        ),
        keywords=("школ", "образован", "учител", "вуз", "колледж", "ученик", "олимпиад", "талант", "студент", "школьник"),
    ),
    Rubric(
        code="volunteering_upbringing",
        name="Добровольчество и воспитание",
        decree_indicators=(10, 11),
        is_kpi=True,
        prototype_text=(
            "Волонтёры, добровольческие акции, наставничество, патриотическое воспитание "
            "и молодёжные общественные инициативы. Не выплаты участникам СВО и не криминальные сводки."
        ),
        keywords=("волонт", "доброволь", "воспитан", "патриот", "наставнич", "молодежн политик"),
    ),
    Rubric(
        code="housing_utilities",
        name="Жильё, строительство и среда (ЖКХ)",
        decree_indicators=(12, 13, 14),
        is_kpi=True,
        prototype_text=(
            "Строительство жилья, расселение аварийных домов, капремонт, отопление, вода, "
            "управляющие компании, благоустройство дворов и городская среда. Плановые работы ЖКХ, без пожаров и ЧС."
        ),
        keywords=(
            "жиль", "строител", "новострой", "аварийн жил", "жкх", "коммунал",
            "благоустрой", "отоплен", "капремонт", "управляющ компан", "двор",
        ),
    ),
    Rubric(
        code="roads_transport",
        name="Дороги и общественный транспорт",
        decree_indicators=(15, 16),
        is_kpi=True,
        prototype_text=(
            "Ремонт дорог, асфальт, качество дорожной сети, расписание автобусов, маршруты "
            "и работа общественного транспорта. Плановое содержание дорог и перевозок, без ДТП и гибели людей."
        ),
        keywords=("дорог", "асфальт", "транспорт", "автобус", "маршрут", "троллейбус", "трамва", "пробк"),
    ),
    Rubric(
        code="ecology",
        name="Экология и окружающая среда",
        decree_indicators=(17,),
        is_kpi=True,
        prototype_text=(
            "Загрязнение воздуха и воды, свалки, отходы, выбросы, очистные сооружения "
            "и охрана природы. Экологические программы региона, без оперативных сводок о пожарах."
        ),
        keywords=("эколог", "загрязн", "свалк", "отход", "выброс", "очистн", "природ", "воздух"),
    ),
    Rubric(
        code="investment_economy",
        name="Инвестиции, экономика и МСП",
        decree_indicators=(19, 20),
        is_kpi=True,
        prototype_text=(
            "Инвестиционные проекты, промышленность, заводы, налоги, рабочие места "
            "и поддержка малого и среднего бизнеса. Экономика региона, без банковского мошенничества."
        ),
        keywords=("инвест", "экономик", "промышлен", "мсп", "бизнес", "предпринимат", "завод", "налог"),
    ),
    Rubric(
        code="digital",
        name="Цифровая зрелость и цифровизация",
        decree_indicators=(21,),
        is_kpi=True,
        prototype_text=(
            "Цифровизация госуслуг, порталы, электронные сервисы, связь, интернет и информационные системы региона. "
            "Развитие цифровой инфраструктуры, без телефонного и банковского мошенничества."
        ),
        keywords=("цифров", "госуслуг", "интернет", "связь", "онлайн", "портал", "информацион систем"),
    ),
    Rubric(
        code="incidents",
        name="Происшествия, ЧС и криминал",
        decree_indicators=(),
        is_kpi=False,
        prototype_text=(
            "Оперативные происшествия: ДТП, наезды, гибель людей, пожары, взрывы, минирование, "
            "эвакуация, паводок, кражи, грабежи, мошенники, задержания полицией, уголовные дела и приговоры суда."
        ),
        keywords=(
            "дтп", "пожар", "чс", "авария", "аварии", "аварию", "преступ", "криминал", "убийств", "краж", "взрыв",
            "происшеств", "мошенник", "аферист", "заминир", "погиб", "сбил", "наехал", "столкнул",
        ),
    ),
    Rubric(
        code="weather_other",
        name="Погода, быт и прочие новости",
        decree_indicators=(),
        is_kpi=False,
        prototype_text=(
            "Прогноз погоды, снег, дождь, мороз, бытовые объявления, афиша, праздники "
            "и культурные заметки, которые не описывают KPI власти, происшествия или поддержку участников СВО."
        ),
        keywords=("погод", "снег", "дожд", "мороз", "ветер", "праздник", "афиш", "быт", "выходн"),
    ),
)

EMPTY_RUBRIC = "Не указана"
DEFAULT_BACKGROUND = "Погода, быт и прочие новости"
SVO_RUBRIC = "Поддержка участников СВО"
INCIDENT_RUBRIC = "Происшествия, ЧС и криминал"
RUBRIC_BY_NAME = {item.name: item for item in RUBRICS}
RUBRIC_NAMES = tuple(item.name for item in RUBRICS)
RUBRIC_INDEX = {item.name: index for index, item in enumerate(RUBRICS)}

_PREVENTION_CUES = ("как защитить", "защитить лес", "профилактик", "меры безопасности", "урок безопасности")
_EDUCATION_CUES = ("школьник", "школ", "ученик", "учител", "урок", "заняти", "студент")
_HARD_INCIDENT_MARKERS = (
    "дтп", "погиб", "заминир", "мошенник", "аферист", "убийств", "краж", "грабеж", "грабёж",
    "столкнул", "сбил", "наехал", "под колес", "загорел", "взрыв", "эвакуац", "паводок",
    "суд приговорил", "полиция задержала", "следственный комитет",
)


def decree_indicator_coverage() -> set[int]:
    covered: set[int] = set()
    for item in RUBRICS:
        covered.update(item.decree_indicators)
    return covered


def _normalize(text: str) -> str:
    return (text or "").strip().lower().replace("ё", "е")


def _has_short_token(blob: str, token: str) -> bool:
    return re.search(rf"(?<![{_WORD}]){re.escape(token)}(?![{_WORD}])", blob) is not None


def _contains(blob: str, marker: str) -> bool:
    marker = marker.replace("ё", "е")
    if marker == "ветер":
        return re.search(rf"(?<![{_WORD}])ветер(?!ан)", blob) is not None
    if " " in marker or len(marker) >= 4:
        return re.search(rf"(?<![{_WORD}]){re.escape(marker)}", blob) is not None
    return _has_short_token(blob, marker)


def has_svo_anchor(text: str) -> bool:
    blob = _normalize(text)
    if not blob:
        return False
    if _has_short_token(blob, "сво"):
        return True
    if "специальн" in blob and "военн" in blob:
        return True
    if "участник" in blob and ("боев" in blob and "действ" in blob):
        return True
    if "защитник" in blob and "отечеств" in blob:
        return True
    if "мобилизован" in blob or "контрактник" in blob:
        return True
    if "гуманитарн" in blob and any(token in blob for token in ("фронт", "бойц", "донбасс")):
        return True
    if "ветеран" in blob and "боев" in blob:
        return True
    if "бойц" in blob and any(token in blob for token in ("фронт", "военн", "донбасс")):
        return True
    return False


def has_incident_priority(text: str) -> bool:
    blob = _normalize(text)
    if not blob:
        return False
    markers = (
        "дтп", "авария", "аварии", "аварию", "столкнул", "сбил", "наехал", "погиб", "пожар", "загорел",
        "убийств", "краж", "грабеж", "грабёж", "мошенник", "аферист", "заминир",
        "эвакуац", "уголовн", "взрыв", "паводок", "чс", "происшеств",
        "суд приговорил", "полиция задержала", "следственный комитет",
        "под колесами",
    )
    hit = any(_contains(blob, marker) for marker in markers)
    if "лишил" in blob and any(token in blob for token in ("сумм", "денег", "рубл")):
        hit = True
    if "прокуратур" in blob and any(token in blob for token in ("проверк", "дело")):
        hit = True
    if not hit:
        return False
    prevention = any(cue in blob for cue in _PREVENTION_CUES)
    education = any(cue in blob for cue in _EDUCATION_CUES)
    hard = any(_contains(blob, marker) for marker in _HARD_INCIDENT_MARKERS)
    if prevention and education and not hard:
        return False
    return True


def apply_domain_guards_to_scores(scores, text: str):
    import numpy as np

    guarded = np.asarray(scores, dtype=float).copy()
    svo_idx = RUBRIC_INDEX[SVO_RUBRIC]
    incident_idx = RUBRIC_INDEX[INCIDENT_RUBRIC]
    if not has_svo_anchor(text):
        guarded[svo_idx] = -1e9
    if has_incident_priority(text):
        guarded[incident_idx] = float(np.max(guarded)) + 0.25
    return guarded


def classify_rubric_by_keywords(text: str) -> tuple[str, float]:
    blob = _normalize(text)
    if not blob:
        return EMPTY_RUBRIC, 0.0
    if has_incident_priority(blob):
        return INCIDENT_RUBRIC, 0.9
    best_name = DEFAULT_BACKGROUND
    best_hits = 0
    best_is_kpi = True
    svo_ok = has_svo_anchor(blob)
    prevention = any(cue in blob for cue in _PREVENTION_CUES) and any(cue in blob for cue in _EDUCATION_CUES)
    for rubric in RUBRICS:
        if rubric.name == SVO_RUBRIC and not svo_ok:
            continue
        hits = 0
        for keyword in rubric.keywords:
            if prevention and rubric.name == INCIDENT_RUBRIC and keyword in {"пожар", "чс"}:
                continue
            if _contains(blob, keyword):
                hits += 1
        if rubric.name == SVO_RUBRIC and svo_ok:
            hits = max(hits, 1)
        better = hits > best_hits or (hits == best_hits and hits > 0 and best_is_kpi and not rubric.is_kpi)
        if better:
            best_hits = hits
            best_name = rubric.name
            best_is_kpi = rubric.is_kpi
    if best_hits == 0:
        return DEFAULT_BACKGROUND, 0.35
    confidence = min(1.0, 0.45 + 0.15 * best_hits)
    return best_name, confidence


def keyword_boosts(text: str) -> list[float]:
    blob = _normalize(text)
    boosts = []
    svo_ok = has_svo_anchor(blob)
    incident = has_incident_priority(blob)
    prevention = any(cue in blob for cue in _PREVENTION_CUES) and any(cue in blob for cue in _EDUCATION_CUES)
    for rubric in RUBRICS:
        if rubric.name == SVO_RUBRIC and not svo_ok:
            boosts.append(0.0)
            continue
        hits = 0
        for keyword in rubric.keywords:
            if prevention and rubric.name == INCIDENT_RUBRIC and keyword in {"пожар", "чс"}:
                continue
            if _contains(blob, keyword):
                hits += 1
        boost = min(0.18, 0.06 * hits)
        if rubric.name == INCIDENT_RUBRIC and incident:
            boost = max(boost, 0.35)
        if rubric.name == SVO_RUBRIC and svo_ok:
            boost = max(boost, 0.12)
        boosts.append(boost)
    return boosts
