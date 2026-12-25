# Масштабирование медиакорпуса MAHD 5.1

Постоянный корпус отделён от состояния конкретного прогона. Повторные расчёты читают уже загруженные публикации и не разбирают Excel заново.

## Windows: PostgreSQL через Docker

```powershell
cd D:\shem_dis
docker compose up -d postgres
$env:DATABASE_URL = "postgresql://mahd:mahd@127.0.0.1:5432/mahd_corpus"
.\.venv\Scripts\activate
python -m pip install -e ".[postgres]"
python -m app.cli corpus-init --database-url $env:DATABASE_URL
python -m app.cli corpus-ingest --path D:\data\oko --region-id vologda --region-name "Вологодская область" --database-url $env:DATABASE_URL
```

Без PostgreSQL тот же контур работает на SQLite WAL: `data/corpus.sqlite`.

## GPU NLP

```powershell
python -m pip install -e ".[nlp]"
python -m app.cli corpus-preprocess --region-id vologda --backend hf --batch-size 64 --database-url $env:DATABASE_URL
```

Без `[nlp]` используется детерминированный rule-based backend. `general_sentiment` Stage 1 и `target_tone` A03 хранятся раздельно. Повторная разметка той же модели: `python -m app.cli corpus-preprocess --region-id vologda --backend hf --force`. Новая `model_version` обрабатывается отдельно, поэтому смена эмбеддера не требует `--force`. `--batch-size` задаёт размер батча инференса и пакетной записи аннотаций в БД.

## Рубрики Указа Президента РФ № 1014 от 28.11.2024

Stage 1 относит каждую публикацию к одной из 14 рубрик. 12 KPI-рубрик покрывают все 21 показатель указа; две фоновые рубрики отделяют происшествия и бытовые новости. Исходная рубрика Excel сохраняется в `rubric_source`.

| Код | Рубрика | Показатели указа | KPI |
|---|---|---|---|
| trust_governance | Доверие к власти и управление | 1 | да |
| demography_health | Демография и здравоохранение | 2, 3, 4 | да |
| income_poverty | Доходы населения и бедность | 5, 18 | да |
| sport | Физическая культура и спорт | 6 | да |
| svo_support | Поддержка участников СВО | 7 | да |
| education_talent | Образование и таланты молодёжи | 8, 9 | да |
| volunteering_upbringing | Добровольчество и воспитание | 10, 11 | да |
| housing_utilities | Жильё, строительство и среда (ЖКХ) | 12, 13, 14 | да |
| roads_transport | Дороги и общественный транспорт | 15, 16 | да |
| ecology | Экология и окружающая среда | 17 | да |
| investment_economy | Инвестиции, экономика и МСП | 19, 20 | да |
| digital | Цифровая зрелость и цифровизация | 21 | да |
| incidents | Происшествия, ЧС и криминал | — | нет |
| weather_other | Погода, быт и прочие новости | — | нет |

При `--backend hf` рубрика выбирается по косинусной близости эмбеддингов `intfloat/multilingual-e5-base` к описаниям рубрик. Перед кодированием к описаниям добавляется префикс `passage: `, к текстам публикаций — `query: `. На CUDA модель работает в `float16` / `autocast`. Модель можно сменить через конструктор или `MAHD_RUBRIC_MODEL`; `model_version` включает имя эмбеддера.

Поверх семантического сходства действуют доменные правила редакции `r2`:
- «Поддержка участников СВО» допускается только при явном якоре: `\bСВО\b`, `спецоперац`, специальная военная операция, участник/ветеран СВО, зона СВО, мобилизованные, фонд «Защитники Отечества». Культурные, исторические и партийные тексты без этих якорей в рубрику не попадают.
- `has_incident_priority` смотрит заголовок и только однозначные события в первых 250 символах лида. Случайные упоминания пожара, суда, полиции, уголовного дела или штрафа в теле статьи приоритет не включают. Профилактические уроки, отчёты УМВД, гуманитарные грузы и лесные доходы не форсируются в «Происшествия». Минирование и поиски пропавших относятся к происшествиям.

`model_version` для `--backend hf` имеет вид `hf:blanchefort/rubert-base-cased-sentiment+intfloat/multilingual-e5-base+r2`. Старые версии `rubert-tiny2` и `e5` без `+r2` сохраняются рядом.

`corpus-run` и `corpus-validate` по умолчанию читают последнюю аннотацию публикации. `--model-version` фиксирует конкретную версию.

## Стратифицированная проверка A03

```powershell
python -m app.cli corpus-validate --region-id vologda --sample-size 400 --model-version "hf:blanchefort/rubert-base-cased-sentiment+intfloat/multilingual-e5-base+r2" --database-url $env:DATABASE_URL
python -m app.cli corpus-validate --project-id <ID> --region-id vologda --sample-size 400 --model-version "hf:blanchefort/rubert-base-cased-sentiment+intfloat/multilingual-e5-base+r2" --provider LOCAL --base-url http://127.0.0.1:11434/v1 --model qwen3-14b-q5 --prompt-profile full --analyze --database-url $env:DATABASE_URL
```

Без `--model-version` выбирается самая частая последняя `model_version` среди аннотаций региона. `--analyze` запускает targeted A03 на 400 публикациях через локальный Ollama; `num_ctx=24576`, `max_output_tokens=8192`, `prompt_profile=full`, `packet_limit=40`, reasoning не отключается.

## Прогон по срезу корпуса

```powershell
python -m app.cli corpus-run --project-id <ID> --region-id vologda --date-from 2024-01-01 --date-to 2025-01-01 --a03-mode targeted --validation-sample-size 400 --provider LOCAL --model qwen3-14b-q5 --prompt-profile full --analyze
```

`--a03-mode full` сохраняет полное кодирование всех публикаций. В режиме `targeted` A03 кодирует упоминания предмета паспорта, пиковые периоды и стратифицированную выборку; `--no-story-dedup` отключает дедупликацию сюжетов.
