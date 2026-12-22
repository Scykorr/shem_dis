# MAHD 5.1

Исследовательский программный комплекс многоагентного анализа гипотез и подготовки информационно-аналитических материалов.

Версия контрактов и инструкций: **5.1-reg.1** (редакция от 22.12.2026).

Комплекс предназначен для работы исследователя с открытыми и обезличенными агрегированными данными. Автоматически полученные гипотезы и выводы имеют исследовательский статус; окончательное утверждение выполняет человек.

## Архитектура

Поток: интерфейс → паспорт проекта → проверка и разделение данных → независимые роли A01–A04 → гипотезы A05 → критика A06–A08 → решение исследователя → заморозка плана → проверка holdout → синтез A09 → ручное утверждение → редактура A10 → финальная сверка A08 → экспорт.

В редакции 5.1 входной пакет содержит `dataset_context`, evidence — `measurement`, расчёты и гипотезы — `block_ids`/`pair_id`/`family_id`. Региональные коды не вшиты в общую логику: профиль Вологодской области лежит в `profiles/vologda/` и требует утверждения исследователем.

## Быстрый старт

Требуется Python 3.11+ . Windows 10/11 и Linux x86-64.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.lock
python -m app.cli serve
```

Демо:

```bash
python -m app.cli demo
```

Прогон LOCAL/Ollama:

```bash
python -m app.cli run --project-id <ID> --provider LOCAL --base-url http://127.0.0.1:11434/v1 --model my-qwen:latest --timeout 180
```

Профиль Вологодской области: `GET /api/profiles/vologda`. Для варианта источников A роль A03 получает статус `SKIPPED_NOT_APPLICABLE`.

## Тесты

```bash
python -m pytest -q
python contracts/validate_contracts.py
```

Приёмка включает AT-01–AT-25. Live-проверки реальной модели и ключа маркируются `NOT_RUN`.

## Документация

- [Руководство пользователя](docs/USER_GUIDE.md)
- [Руководство администратора](docs/ADMIN_GUIDE.md)
- [Отчёт о тестах](docs/TEST_REPORT.md)
- Контракты: `contracts/` (`5.1-reg.1`), профиль `profiles/vologda/`

## Проектные допущения

- Стек: FastAPI, Jinja2, SQLite, Pydantic, jsonschema, pandas, NumPy, SciPy, statsmodels, Matplotlib, python-docx, openpyxl.
- Пилотные параметры: N=12, K=3 на всё задание, не на пакет.
- Профиль Vologda — проект (`DRAFT_REQUIRES_RESEARCHER_APPROVAL`); holdout книги не утверждён.
- Сохранены исправления 5.0: Excel-даты со временем, импорт листа/классификации, wide_to_long, гиперссылки, изоляция единиц holdout, LOCAL/Ollama.
