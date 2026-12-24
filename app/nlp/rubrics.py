from __future__ import annotations

from dataclasses import dataclass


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
            "Доверие граждан к власти, деятельность губернатора, правительства региона, "
            "исполнительных органов, оценка эффективности управления, открытость власти, "
            "обращения граждан и качество государственного управления."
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
            "Демография, рождаемость, смертность, продолжительность жизни, здравоохранение, "
            "поликлиники, больницы, врачи, лекарства, диспансеризация и доступность медицинской помощи."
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
            "Доходы населения, заработная плата, пенсии, бедность, прожиточный минимум, "
            "социальная поддержка малоимущих, стоимость жизни и уровень бедности."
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
            "Физическая культура и спорт, массовый спорт, спортивные школы, стадионы, "
            "соревнования, ГТО и вовлечение жителей в занятия спортом."
        ),
        keywords=("спорт", "физкультур", "стадион", "гто", "соревнован", "чемпионат", "тренир"),
    ),
    Rubric(
        code="svo_support",
        name="Поддержка участников СВО",
        decree_indicators=(7,),
        is_kpi=True,
        prototype_text=(
            "Поддержка участников специальной военной операции и их семей, выплаты, "
            "реабилитация ветеранов СВО, гуманитарная помощь и меры социальной поддержки военнослужащих."
        ),
        keywords=("сво", "военнослуж", "ветеран", "мобилиз", "участник сво", "боец", "гуманитарн"),
    ),
    Rubric(
        code="education_talent",
        name="Образование и таланты молодёжи",
        decree_indicators=(8, 9),
        is_kpi=True,
        prototype_text=(
            "Образование, школы, колледжи, вузы, учителя, успеваемость, выявление и поддержка "
            "талантов детей и молодёжи, олимпиады и дополнительное образование."
        ),
        keywords=("школ", "образован", "учител", "вуз", "колледж", "ученик", "олимпиад", "талант", "студент"),
    ),
    Rubric(
        code="volunteering_upbringing",
        name="Добровольчество и воспитание",
        decree_indicators=(10, 11),
        is_kpi=True,
        prototype_text=(
            "Добровольчество, волонтёрство, воспитание, патриотическое воспитание, "
            "молодёжная политика, наставничество и общественные инициативы."
        ),
        keywords=("волонт", "доброволь", "воспитан", "патриот", "наставнич", "молодежн политик"),
    ),
    Rubric(
        code="housing_utilities",
        name="Жильё, строительство и среда (ЖКХ)",
        decree_indicators=(12, 13, 14),
        is_kpi=True,
        prototype_text=(
            "Жильё, строительство домов, расселение аварийного жилья, ЖКХ, коммунальные услуги, "
            "благоустройство дворов, городская среда, отопление, вода и капитальный ремонт."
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
            "Дороги, ремонт дорог, общественный транспорт, автобусы, маршруты, "
            "транспортная доступность и качество дорожной сети."
        ),
        keywords=("дорог", "асфальт", "транспорт", "автобус", "маршрут", "троллейбус", "трамва", "пробк"),
    ),
    Rubric(
        code="ecology",
        name="Экология и окружающая среда",
        decree_indicators=(17,),
        is_kpi=True,
        prototype_text=(
            "Экология, окружающая среда, загрязнение воздуха и воды, отходы, свалки, "
            "выбросы, охрана природы и экологическое благополучие региона."
        ),
        keywords=("эколог", "загрязн", "свалк", "отход", "выброс", "очистн", "природ", "воздух"),
    ),
    Rubric(
        code="investment_economy",
        name="Инвестиции, экономика и МСП",
        decree_indicators=(19, 20),
        is_kpi=True,
        prototype_text=(
            "Инвестиции, экономика региона, промышленность, малое и среднее предпринимательство, "
            "бизнес, рабочие места, налоговые поступления и экономический рост."
        ),
        keywords=("инвест", "экономик", "промышлен", "мсп", "бизнес", "предпринимат", "завод", "налог"),
    ),
    Rubric(
        code="digital",
        name="Цифровая зрелость и цифровизация",
        decree_indicators=(21,),
        is_kpi=True,
        prototype_text=(
            "Цифровая зрелость, цифровизация госуслуг, электронные сервисы, интернет, "
            "связь, информационные системы и цифровая трансформация региона."
        ),
        keywords=("цифров", "госуслуг", "интернет", "связь", "онлайн", "портал", "информацион систем"),
    ),
    Rubric(
        code="incidents",
        name="Происшествия, ЧС и криминал",
        decree_indicators=(),
        is_kpi=False,
        prototype_text=(
            "Происшествия, чрезвычайные ситуации, пожары, ДТП, аварии, преступления, "
            "криминал, спасательные работы и оперативные сводки без оценки KPI."
        ),
        keywords=("дтп", "пожар", "чс", "авар", "преступ", "криминал", "убийств", "краж", "взрыв", "происшеств"),
    ),
    Rubric(
        code="weather_other",
        name="Погода, быт и прочие новости",
        decree_indicators=(),
        is_kpi=False,
        prototype_text=(
            "Погода, бытовые новости, культура повседневности, праздники, объявления "
            "и прочие сообщения, не относящиеся к показателям эффективности власти."
        ),
        keywords=("погод", "снег", "дожд", "мороз", "ветер", "праздник", "афиш", "быт", "выходн"),
    ),
)

EMPTY_RUBRIC = "Не указана"
DEFAULT_BACKGROUND = "Погода, быт и прочие новости"
RUBRIC_BY_NAME = {item.name: item for item in RUBRICS}
RUBRIC_NAMES = tuple(item.name for item in RUBRICS)


def decree_indicator_coverage() -> set[int]:
    covered: set[int] = set()
    for item in RUBRICS:
        covered.update(item.decree_indicators)
    return covered


def classify_rubric_by_keywords(text: str) -> tuple[str, float]:
    blob = (text or "").strip().lower()
    if not blob:
        return EMPTY_RUBRIC, 0.0
    best_name = DEFAULT_BACKGROUND
    best_hits = 0
    best_is_kpi = True
    for rubric in RUBRICS:
        hits = sum(1 for keyword in rubric.keywords if keyword in blob)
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
    blob = (text or "").lower()
    boosts = []
    for rubric in RUBRICS:
        hits = sum(1 for keyword in rubric.keywords if keyword in blob)
        boosts.append(min(0.18, 0.06 * hits))
    return boosts
