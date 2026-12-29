from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import pandas as pd

from app.corpus.materialize import materialize_corpus_slice
from app.orchestration import engine as engine_mod


def _seed_media_evidence(env, project_id: str, n: int = 200) -> None:
    dataset_id = f"D-perf-{n}"
    source_id = f"S-perf-{n}"
    now = "2026-01-01T00:00:00Z"
    with env["db"].transaction() as conn:
        conn.execute(
            """
            INSERT INTO sources(
                source_id, project_id, kind, title, author_or_org, date, provenance,
                source_url, source_hash, license_or_access, original_path, classification, created_at
            ) VALUES (?, ?, 'media', 'perf', NULL, NULL, 'test', NULL, 'h', 'internal', 'x', 'restricted', ?)
            """,
            (source_id, project_id, now),
        )
        conn.execute(
            """
            INSERT INTO datasets(
                dataset_id, project_id, source_id, version, kind, original_hash, normalized_hash,
                mapping_json, locale_json, quality_report_json, status, created_at
            ) VALUES (?, ?, ?, 1, 'media', 'h', 'h', '{}', '{}', '{}', 'approved', ?)
            """,
            (dataset_id, project_id, source_id, now),
        )
        for i in range(n):
            locator = f"pub:{i:05d}"
            payload = {
                "_locator": locator,
                "locator": locator,
                "origin_group": f"S-{i // 3}",
                "period": f"2024-{(i % 12) + 1:02d}-01",
                "date": f"2024-{(i % 12) + 1:02d}-01",
                "rubric": "Доверие к власти и управление" if i % 2 == 0 else "Погода, быт и прочие новости",
                "theme": f"theme-{i}",
                "media_source": "Газета",
                "channel": "лента",
                "general_sentiment": "NEUTRAL" if i % 3 else "POSITIVE",
                "mentions_target": bool(i % 5 == 0),
            }
            conn.execute(
                """
                INSERT INTO dataset_rows(row_id, dataset_id, record_hash, origin_group, partition, payload_json)
                VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (f"R-{i:05d}", dataset_id, f"h-{i}", payload["origin_group"], json.dumps(payload, ensure_ascii=False)),
            )
            conn.execute(
                """
                INSERT INTO evidence(
                    evidence_id, project_id, source_id, dataset_id, locator, excerpt_or_value,
                    unit, region, period, population, evidence_status, origin_group, partition,
                    limitations_json, kind
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'R', ?, 'корпус', 'TEXT_CLAIM', ?, 'exploratory', ?, 'media')
                """,
                (
                    f"E-{i:05d}",
                    project_id,
                    source_id,
                    dataset_id,
                    locator,
                    f"text-{i}",
                    payload["period"],
                    payload["origin_group"],
                    "[]",
                ),
            )


def test_media_frequency_frame_is_linear_and_semantic(env, demo_project):
    project = demo_project["project"]
    n = 1500
    _seed_media_evidence(env, project["project_id"], n=n)
    source = inspect.getsource(engine_mod.Orchestrator._media_frequency_frame)
    sql_chunks = [chunk for chunk in source.split('"""') if "SELECT" in chunk.upper()]
    assert sql_chunks, "expected SQL string in _media_frequency_frame"
    for chunk in sql_chunks:
        assert "json_extract" not in chunk.lower()
        assert "join" not in chunk.lower()
    assert "payload_by_key" in source

    started = time.perf_counter()
    frame = env["orch"]._media_frequency_frame(project["project_id"], include_holdout=False)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, elapsed
    assert len(frame) == n
    assert list(frame["evidence_id"]) == [f"E-{i:05d}" for i in range(n)]
    assert frame.iloc[0]["locator"] == "pub:00000"
    assert frame.iloc[0]["general_sentiment"] == "POSITIVE"
    assert bool(frame.iloc[0]["mentions_target"]) is True
    assert frame.iloc[1]["rubric"] == "Погода, быт и прочие новости"
    # Quadratic lower bound would be far slower; keep a soft throughput check.
    assert n / max(elapsed, 1e-6) > 500


def test_no_json_extract_join_in_engine_packets_data():
    roots = [
        Path("app/orchestration/engine.py"),
        Path("app/orchestration/packets.py"),
        Path("app/data"),
    ]
    offenders = []
    for root in roots:
        paths = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                    continue
                lowered = stripped.lower()
                if "json_extract" in lowered and (" join " in f" {lowered} " or "join dataset_rows" in lowered):
                    offenders.append(f"{path}:{stripped}")
    assert offenders == []


class _FakeStore:
    def __init__(self, rows, annotations):
        self._rows = rows
        self._annotations = annotations

    def list_publications(self, region_id, date_from=None, date_to=None):
        return list(self._rows)

    def list_nlp_annotations(self, publication_ids, model_version):
        return [self._annotations[pid] for pid in publication_ids if pid in self._annotations]

    def list_latest_nlp_annotations(self, publication_ids):
        return [self._annotations[pid] for pid in publication_ids if pid in self._annotations]


def test_materialize_corpus_slice_batches_annotation_updates(env, tmp_path):
    project = env["projects"].create(
        {
            "title": "perf-materialize",
            "question": "q",
            "criterion": "c",
            "criterion_status": "approved",
            "scope": {
                "region": "R",
                "period": "2024",
                "population": "корпус",
                "unit_of_analysis": "публикация",
                "level": "aggregate",
            },
            "target_material": "справка",
            "mode": "M",
            "source_variant": "B",
        },
        {"source_variant": "B"},
    )
    n = 800
    rows = []
    annotations = {}
    for i in range(n):
        pid = f"P-{i:05d}"
        rows.append(
            {
                "publication_id": pid,
                "cleaned_text": f"Текст {i}",
                "title": f"Заголовок {i}",
                "story_id": f"S-{i // 4}",
                "published_at": f"2024-06-{(i % 28) + 1:02d}",
                "source": "Газета",
                "channel": "лента",
                "rubric_source": "Не указана",
            }
        )
        annotations[pid] = {
            "publication_id": pid,
            "rubric": "Демография и здравоохранение",
            "general_sentiment": "NEGATIVE" if i % 2 else "POSITIVE",
            "mentions_target": bool(i % 3 == 0),
            "model_version": "rule-based-v3",
        }
    store = _FakeStore(rows, annotations)
    started = time.perf_counter()
    result = materialize_corpus_slice(
        store,
        data=env["data"],
        splits=env["splits"],
        evidence=env["evidence"],
        project_id=project["project_id"],
        region_id="vologda",
        region_name="Вологодская область",
        model_version="rule-based-v3",
        work_dir=tmp_path / "slice",
    )
    elapsed = time.perf_counter() - started
    assert result["publications"] == n
    assert elapsed < 8.0, elapsed
    loaded = env["data"].load_rows(result["dataset_id"])
    assert len(loaded) == n
    by_locator = {
        str((item["payload"].get("locator") or item["payload"].get("_locator"))): item["payload"]
        for item in loaded
    }
    sample = by_locator["P-00000"]
    assert sample["general_sentiment"] == "POSITIVE"
    assert sample["mentions_target"] is True
    assert sample["rubric"] == "Демография и здравоохранение"
    sample_odd = by_locator["P-00001"]
    assert sample_odd["general_sentiment"] == "NEGATIVE"
    assert sample_odd["mentions_target"] is False
