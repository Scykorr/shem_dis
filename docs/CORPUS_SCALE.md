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

Без `[nlp]` используется детерминированный rule-based backend. `general_sentiment` Stage 1 и `target_tone` A03 хранятся раздельно.

## Прогон по срезу корпуса

```powershell
python -m app.cli corpus-run --project-id <ID> --region-id vologda --date-from 2024-01-01 --date-to 2025-01-01 --a03-mode targeted --validation-sample-size 400 --analyze
```

`--a03-mode full` сохраняет полное кодирование всех публикаций. В режиме `targeted` A03 кодирует упоминания предмета паспорта, пиковые периоды и стратифицированную выборку; `--no-story-dedup` отключает дедупликацию сюжетов.
