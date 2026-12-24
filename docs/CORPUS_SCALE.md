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
python -m app.cli corpus-preprocess --region-id vologda --backend hf
```

Без `[nlp]` используется детерминированный rule-based backend. `general_sentiment` Stage 1 и `target_tone` A03 хранятся раздельно. Повторная разметка: `python -m app.cli corpus-preprocess --region-id vologda --backend hf --force`.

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

При `--backend hf` рубрика выбирается по косинусной близости эмбеддингов `cointegrated/rubert-tiny2` к описаниям рубрик, с небольшой лексической поправкой по ключевым словам.

## Прогон по срезу корпуса

```powershell
python -m app.cli corpus-run --project-id <ID> --region-id vologda --date-from 2024-01-01 --date-to 2025-01-01 --a03-mode targeted --validation-sample-size 400 --analyze
```

`--a03-mode full` сохраняет полное кодирование всех публикаций. В режиме `targeted` A03 кодирует упоминания предмета паспорта, пиковые периоды и стратифицированную выборку; `--no-story-dedup` отключает дедупликацию сюжетов.
