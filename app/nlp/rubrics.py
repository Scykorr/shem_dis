from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_WORD = r"0-9a-zа-яё"


@dataclass(frozen=True)
class Rubric:
    id: str
    code: str
    name: str
    decree_indicators: tuple[int, ...]
    is_kpi: bool
    prototype_text: str
    keywords: tuple[str, ...]


TAXONOMY_VERSION = "5.3-tax.2"
UNCLASSIFIED = "UNCLASSIFIED"


RUBRICS: tuple[Rubric, ...] = (
    Rubric(
        id="R01",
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
            "выбор", "голосован", "избират", "избирком",
        ),
    ),
    Rubric(
        id="R02",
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
        id="R03",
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
        id="R04",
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
        id="R05",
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
        id="R06",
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
        id="R07",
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
        id="R08",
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
        id="R09",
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
        id="R10",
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
        id="R11",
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
        id="R12",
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
        id="R13",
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
            "мошенничеств", "расстрел",
        ),
    ),
    Rubric(
        id="R14",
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
RUBRIC_BY_ID = {item.id: item for item in RUBRICS}
RUBRIC_BY_CODE = {item.code: item for item in RUBRICS}
RUBRIC_IDS = tuple(item.id for item in RUBRICS)


def rubric_id_for_name(name: str | None) -> str | None:
    item = RUBRIC_BY_NAME.get(str(name or "").strip())
    return item.id if item else None


def rubric_name_for_id(rubric_id: str | None) -> str | None:
    item = RUBRIC_BY_ID.get(str(rubric_id or "").strip())
    return item.name if item else None


def resolve_primary_rubric(value: Any, *, allow_unclassified: bool = True) -> str | None:
    """Return canonical Russian name, or UNCLASSIFIED when allowed and value marks empty/failed text."""
    text = str(value or "").strip()
    if not text:
        return UNCLASSIFIED if allow_unclassified else None
    upper = text.upper().replace(" ", "_")
    if upper in {UNCLASSIFIED, "EMPTY", "NONE", "NULL"}:
        return UNCLASSIFIED if allow_unclassified else None
    if text in RUBRIC_BY_ID:
        return RUBRIC_BY_ID[text].name
    if text in RUBRIC_BY_CODE:
        return RUBRIC_BY_CODE[text].name
    return canonical_rubric(text)


LEAD_CHARS = 250
_PREVENTION_CUES = ("как защитить", "защитить лес", "профилактик", "меры безопасности", "урок безопасности")
_EDUCATION_CUES = ("школьник", "школ", "ученик", "учител", "урок", "заняти", "студент")
_EXCLUSION_PATTERNS = (
    re.compile(r"как\s+защитить"),
    re.compile(r"представил\w*\s+отчет"),
    re.compile(r"отчет\w*\s+о\s+(работе|деятельности)"),
    re.compile(r"начальник\w*\s+умвд"),
    re.compile(r"законодательн\w+\s+собран"),
    re.compile(r"самый\s+ценный\s+груз"),
    re.compile(r"гуманитарн\w*\s+(груз|колонн|конво)"),
    re.compile(r"денежное\s+дерево"),
    re.compile(r"доход\w*\s+от\s+лес"),
)
_TITLE_INCIDENT_PATTERNS = (
    re.compile(r"(?<![0-9a-zа-яё])дтп(?![0-9a-zа-яё])"),
    re.compile(r"столкнул"),
    re.compile(r"(?<![0-9a-zа-яё])сбил"),
    re.compile(r"наехал"),
    re.compile(r"упал\w*\s+под"),
    re.compile(r"под\s+колес"),
    re.compile(r"погиб"),
    re.compile(r"заминир"),
    re.compile(r"лжеминир"),
    re.compile(r"сообщени\w*\s+о\s+минирован"),
    re.compile(r"мошенник"),
    re.compile(r"аферист"),
    re.compile(r"мошенничеств"),
    re.compile(r"лишил\w*.{0,40}(сумм|денег|рубл)"),
    re.compile(r"пропал\w*\s+без\s+вести"),
    re.compile(r"поиск\w*\s+пропавш"),
    re.compile(r"убийств"),
    re.compile(r"(?<![0-9a-zа-яё])краж"),
    re.compile(r"грабеж"),
    re.compile(r"загорел"),
    re.compile(r"(?<![0-9a-zа-яё])пожар(?!н)"),
    re.compile(r"(?<![0-9a-zа-яё])взрыв"),
    re.compile(r"паводок"),
    re.compile(r"арест"),
    re.compile(r"арестован"),
    re.compile(r"задержан"),
    re.compile(r"уголовн"),
    re.compile(r"возбуд\w*\s+дел"),
    re.compile(r"расстрел"),
    re.compile(r"обстрел"),
    re.compile(r"приговор"),
    re.compile(r"осужден"),
)
_LEAD_INCIDENT_PATTERNS = (
    re.compile(r"(?<![0-9a-zа-яё])дтп(?![0-9a-zа-яё])"),
    re.compile(r"столкнул"),
    re.compile(r"(?<![0-9a-zа-яё])сбил"),
    re.compile(r"наехал"),
    re.compile(r"упал\w*\s+под"),
    re.compile(r"под\s+колес"),
    re.compile(r"погиб"),
    re.compile(r"заминир"),
    re.compile(r"лжеминир"),
    re.compile(r"сообщени\w*\s+о\s+минирован"),
    re.compile(r"мошенник"),
    re.compile(r"аферист"),
    re.compile(r"мошенничеств"),
    re.compile(r"лишил\w*.{0,40}(сумм|денег|рубл)"),
    re.compile(r"пропал\w*\s+без\s+вести"),
    re.compile(r"поиск\w*\s+пропавш"),
    re.compile(r"арест"),
    re.compile(r"арестован"),
    re.compile(r"задержан"),
    re.compile(r"уголовн"),
    re.compile(r"возбуд\w*\s+дел"),
    re.compile(r"расстрел"),
    re.compile(r"обстрел"),
)
_MISSING_PERSON_NAME = re.compile(r"ищут\s+[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+")
_HARD_TITLE_EVENT = (
    re.compile(r"(?<![0-9a-zа-яё])дтп(?![0-9a-zа-яё])"),
    re.compile(r"погиб"),
    re.compile(r"заминир"),
    re.compile(r"лжеминир"),
    re.compile(r"мошенник"),
    re.compile(r"мошенничеств"),
    re.compile(r"пропал\w*\s+без\s+вести"),
    re.compile(r"арест"),
    re.compile(r"расстрел"),
)
_SVO_PATTERNS = (
    re.compile(r"(?<![0-9a-zа-яё])сво(?![0-9a-zа-яё])"),
    re.compile(r"спецоперац"),
    re.compile(r"специальн\w*\s+военн\w*\s+операц"),
    re.compile(r"участник\w*\s+сво(?![0-9a-zа-яё])"),
    re.compile(r"ветеран\w*\s+сво(?![0-9a-zа-яё])"),
    re.compile(r"в\s+зону\s+сво(?![0-9a-zа-яё])"),
    re.compile(r"мобилизованн"),
    re.compile(r"фонд\w*\s+[«\"„]?защитники\s+отечества"),
)
_SVO_SUPPORT_CUES = (
    "участ",
    "ветеран",
    "боец",
    "бойц",
    "мобилиз",
    "контрактник",
    "защитник отечеств",
    "поддерж",
    "помощ",
    "выплат",
    "льгот",
    "реабилитац",
    "семь",
    "медал",
    "награ",
    "памятн знак",
    "гуманитар",
    "груз",
    "зона сво",
    "военной операц",
    "спецоперац",
    "военнослужащ",
)
_ELECTION_PATTERNS = (
    re.compile(r"(?<![0-9a-zа-яё])выбор"),
    re.compile(r"голосован"),
    re.compile(r"избират"),
    re.compile(r"избирком"),
    re.compile(r"бюллетен"),
    re.compile(r"кандидат\w*\s+в\s+депутат"),
)
TRUST_RUBRIC = "Доверие к власти и управление"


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


def split_title_and_lead(text: str, title: str | None = None) -> tuple[str, str, str]:
    body = (text or "").strip()
    title_text = (title or "").strip()
    if not title_text:
        title_text = body if len(body) <= LEAD_CHARS else body[:180]
    lead = body[:LEAD_CHARS] if body else title_text
    if title_text and title_text not in body:
        combined = f"{title_text}. {body}".strip()
    else:
        combined = body or title_text
    return title_text, lead, combined


def has_svo_anchor(text: str) -> bool:
    raw = text or ""
    if not raw.strip():
        return False
    blob = _normalize(raw)
    mentioned = bool(re.search(r"\bСВО\b", raw)) or any(pattern.search(blob) for pattern in _SVO_PATTERNS)
    if not mentioned:
        return False
    return any(cue in blob for cue in _SVO_SUPPORT_CUES)


def has_election_priority(text: str, title: str | None = None) -> bool:
    title_text, lead, _combined = split_title_and_lead(text, title)
    scope = _normalize(f"{title_text} {lead}")
    if not scope.strip():
        return False
    if has_incident_priority(text, title=title):
        return False
    return _matches_any(scope, _ELECTION_PATTERNS)


def _matches_any(blob: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(blob) for pattern in patterns)


def _title_excluded(title_blob: str) -> bool:
    if _matches_any(title_blob, _HARD_TITLE_EVENT):
        return False
    if any(cue in title_blob for cue in _PREVENTION_CUES) and any(cue in title_blob for cue in _EDUCATION_CUES):
        return True
    return _matches_any(title_blob, _EXCLUSION_PATTERNS)


def has_incident_priority(text: str, title: str | None = None) -> bool:
    title_text, lead, _combined = split_title_and_lead(text, title)
    title_raw = title_text
    title_blob = _normalize(title_text)
    lead_blob = _normalize(lead)
    if not title_blob and not lead_blob:
        return False
    if _title_excluded(title_blob):
        return False
    if _MISSING_PERSON_NAME.search(title_raw) or _MISSING_PERSON_NAME.search(lead[:LEAD_CHARS]):
        return True
    if _matches_any(title_blob, _TITLE_INCIDENT_PATTERNS):
        return True
    if title_blob and lead_blob and lead_blob != title_blob and _matches_any(lead_blob, _LEAD_INCIDENT_PATTERNS):
        return True
    if not title and _matches_any(lead_blob, _LEAD_INCIDENT_PATTERNS):
        return True
    return False


def apply_domain_guards_to_scores(scores, text: str, title: str | None = None):
    import numpy as np

    guarded = np.asarray(scores, dtype=float).copy()
    svo_idx = RUBRIC_INDEX[SVO_RUBRIC]
    incident_idx = RUBRIC_INDEX[INCIDENT_RUBRIC]
    _title, _lead, combined = split_title_and_lead(text, title)
    if not has_svo_anchor(combined):
        guarded[svo_idx] = -1e9
    if has_incident_priority(text, title=title):
        guarded[incident_idx] = float(np.max(guarded)) + 0.25
    if has_election_priority(text, title=title):
        trust_idx = RUBRIC_INDEX[TRUST_RUBRIC]
        guarded[trust_idx] = float(np.max(guarded)) + 0.2
        digital_idx = RUBRIC_INDEX["Цифровая зрелость и цифровизация"]
        guarded[digital_idx] = min(float(guarded[digital_idx]), float(guarded[trust_idx]) - 0.4)
    return guarded


def classify_rubric_by_keywords(text: str, title: str | None = None) -> tuple[str, float]:
    title_text, lead, combined = split_title_and_lead(text, title)
    blob = _normalize(combined)
    if not blob:
        return EMPTY_RUBRIC, 0.0
    if has_incident_priority(text, title=title):
        return INCIDENT_RUBRIC, 0.9
    if has_election_priority(text, title=title):
        return TRUST_RUBRIC, 0.86
    best_name = DEFAULT_BACKGROUND
    best_hits = 0
    best_is_kpi = True
    svo_ok = has_svo_anchor(combined)
    prevention = _title_excluded(_normalize(title_text))
    incident_scope = _normalize(f"{title_text} {lead}")
    for rubric in RUBRICS:
        if rubric.name == SVO_RUBRIC and not svo_ok:
            continue
        hits = 0
        scope = incident_scope if rubric.name == INCIDENT_RUBRIC else blob
        for keyword in rubric.keywords:
            if prevention and rubric.name == INCIDENT_RUBRIC and keyword in {"пожар", "чс"}:
                continue
            if _contains(scope, keyword):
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


def canonical_rubric(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text in RUBRIC_BY_NAME:
        return text
    if text in RUBRIC_BY_ID:
        return RUBRIC_BY_ID[text].name
    if text in RUBRIC_BY_CODE:
        return RUBRIC_BY_CODE[text].name
    folded = text.lower().replace("ё", "е")
    for name in RUBRIC_NAMES:
        if name.lower().replace("ё", "е") == folded:
            return name
    return None


def snap_a03_coding_rubrics(parsed: dict[str, Any]) -> dict[str, Any]:
    output = parsed.get("output") if isinstance(parsed, dict) else None
    if not isinstance(output, dict):
        return parsed
    for row in output.get("coding") or []:
        if not isinstance(row, dict):
            continue
        current = canonical_rubric(row.get("rubric")) or canonical_rubric(row.get("theme")) or canonical_rubric(row.get("primary_rubric"))
        if current:
            row["rubric"] = current
            row["primary_rubric"] = rubric_id_for_name(current) or row.get("primary_rubric")
        elif not str(row.get("rubric") or "").strip():
            row["primary_rubric"] = UNCLASSIFIED
        secondary = row.get("rubric_ids")
        if isinstance(secondary, list):
            cleaned = []
            for item in secondary:
                name = canonical_rubric(item)
                rid = rubric_id_for_name(name) if name else (str(item).strip().upper() if str(item).strip().upper() in RUBRIC_BY_ID else None)
                if rid and rid != row.get("primary_rubric") and rid not in cleaned:
                    cleaned.append(rid)
            row["rubric_ids"] = cleaned
    return parsed


def keyword_boosts(text: str, title: str | None = None) -> list[float]:
    title_text, lead, combined = split_title_and_lead(text, title)
    blob = _normalize(combined)
    boosts = []
    svo_ok = has_svo_anchor(combined)
    incident = has_incident_priority(text, title=title)
    election = has_election_priority(text, title=title)
    prevention = _title_excluded(_normalize(title_text))
    incident_scope = _normalize(f"{title_text} {lead}")
    for rubric in RUBRICS:
        if rubric.name == SVO_RUBRIC and not svo_ok:
            boosts.append(0.0)
            continue
        hits = 0
        scope = incident_scope if rubric.name == INCIDENT_RUBRIC else blob
        for keyword in rubric.keywords:
            if prevention and rubric.name == INCIDENT_RUBRIC and keyword in {"пожар", "чс"}:
                continue
            if _contains(scope, keyword):
                hits += 1
        boost = min(0.18, 0.06 * hits)
        if rubric.name == INCIDENT_RUBRIC and incident:
            boost = max(boost, 0.35)
        if rubric.name == SVO_RUBRIC and svo_ok:
            boost = max(boost, 0.12)
        if rubric.name == TRUST_RUBRIC and election:
            boost = max(boost, 0.3)
        if rubric.name == "Цифровая зрелость и цифровизация" and election:
            boost = 0.0
        boosts.append(boost)
    return boosts
