# Масштабирование медиакорпуса MAHD 5.3

Регламент `5.3-reg.1`, таксономия `5.3-tax.2` (`R01`–`R14`). Русские имена рубрик в PostgreSQL-аннотациях сохраняются; коды `R01`–`R14` резолвятся через `app/nlp/rubrics.py`. `target_tone` A03: 8 статусов (`NO_TARGET` / `NO_EVALUATION` не сводятся к `NEUTRAL`). C44 запрещает κ/F1 между `general_sentiment` и `target_tone` как одним конструктом. После ANALYSIS детерминированный `IntegrationService` пишет `IntegrationResult` (без LLM). Жёсткие LOCAL-лимиты: `packet_limit=40`, `prompt_profile=full`, `num_ctx=24576`, `max_output_tokens=8192`.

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

Поверх семантического сходства действуют доменные правила редакции `r3`:
- «Поддержка участников СВО» допускается только если есть якорь СВО и признак поддержки: участник, ветеран, семья, выплата, медаль, гуманитарный груз, зона СВО. Одно упоминание СВО без поддержки рубрику не открывает.
- `has_incident_priority` смотрит заголовок и однозначные события в первых 250 символах лида, включая аресты, уголовные дела о мошенничестве и расстрел транспорта. Случайные упоминания в теле статьи приоритет не включают. Профилактические уроки, отчёты УМВД, гуманитарные грузы и лесные доходы не форсируются в «Происшествия».
- Выборы, голосование и избирком в заголовке или лиде относятся к «Доверие к власти и управление», а не к «Цифровая зрелость и цифровизация».

Модель тональности Stage 1 по умолчанию — `seara/rubert-tiny2-russian-sentiment`. На срезе A03 из 137 строк она дала accuracy 0,635, macro F1 0,427, weighted F1 0,633 и κ 0,151 против текущего `blanchefort/rubert-base-cased-sentiment` (0,372 / 0,277 / 0,446 / 0,006) и не пометила NEGATIVE ни одну из 7 новостей о поддержке СВО. Сравнение шло с `target_tone` A03, а не с отдельной разметкой общей тональности. Модель можно сменить через `MAHD_SENTIMENT_MODEL`.

`model_version` для `--backend hf` имеет вид `hf:seara/rubert-tiny2-russian-sentiment+intfloat/multilingual-e5-base+r3`. Старые версии `blanchefort`, `rubert-tiny2`, `e5` и `+r2` сохраняются рядом.

`corpus-run` и `corpus-validate` по умолчанию читают последнюю аннотацию публикации. `--model-version` фиксирует конкретную версию.

## Стратифицированная проверка A03

```powershell
python -m app.cli corpus-validate --region-id vologda --sample-size 400 --model-version "hf:seara/rubert-tiny2-russian-sentiment+intfloat/multilingual-e5-base+r3" --database-url $env:DATABASE_URL
python -m app.cli corpus-validate --project-id <ID> --region-id vologda --sample-size 400 --model-version "hf:seara/rubert-tiny2-russian-sentiment+intfloat/multilingual-e5-base+r3" --provider LOCAL --base-url http://127.0.0.1:11434/v1 --model qwen3-14b-q5 --prompt-profile full --analyze --database-url $env:DATABASE_URL
```

Без `--model-version` выбирается самая частая последняя `model_version` среди аннотаций региона. `--analyze` запускает targeted A03 на 400 публикациях через локальный Ollama; `num_ctx=24576`, `max_output_tokens=8192`, `prompt_profile=full`, `packet_limit=40`, reasoning не отключается. После A03 команда печатает отдельные `accuracy`, `macro F1`, `weighted F1`, `Cohen's κ` и матрицу ошибок по тональности и по 14 рубрикам. A03 обязан вернуть `rubric` из закрытого списка Указа № 1014.

## Прогон по срезу корпуса

```powershell
python -m app.cli corpus-run --project-id <ID> --region-id vologda --date-from 2024-01-01 --date-to 2025-01-01 --a03-mode targeted --validation-sample-size 400 --provider LOCAL --model qwen3-14b-q5 --prompt-profile full --analyze
```

`--a03-mode full` сохраняет полное кодирование всех публикаций. В режиме `targeted` A03 кодирует упоминания предмета паспорта, пиковые периоды и стратифицированную выборку; `--no-story-dedup` отключает дедупликацию сюжетов.
