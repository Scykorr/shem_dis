from __future__ import annotations

import json

from app.hashing import sha256_json
from app.orchestration.packets import (
    MEDIA_PROMPT_TOP_PERIODS,
    MEDIA_PROMPT_TOP_THEMES,
    _scope_calculations,
    compact_a03_payload_for_prompt,
    compact_artifact_for_prompt,
    summarize_a03_coding,
)


RUBRICS = [
    "Доверие к власти и управление",
    "Демография и здравоохранение",
    "Доходы населения и бедность",
    "Физическая культура и спорт",
    "Поддержка участников СВО",
    "Образование и таланты молодёжи",
    "Добровольчество и воспитание",
    "Жильё, строительство и среда (ЖКХ)",
    "Дороги и общественный транспорт",
    "Экология и окружающая среда",
    "Инвестиции, экономика и МСП",
    "Цифровая зрелость и цифровизация",
    "Происшествия, ЧС и криминал",
    "Погода, быт и прочие новости",
]
TONES = ["POSITIVE", "NEGATIVE", "NEUTRAL", "AMBIGUOUS"]


def _fake_coding(n: int = 400) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "evidence_id": f"E-{i:04d}",
                "origin_group": f"S-{i // 3}",
                "rubric": RUBRICS[i % len(RUBRICS)],
                "theme": f"Тема номер {i} с развёрнутым описанием повестки регионального медиа",
                "tone": TONES[i % len(TONES)],
                "stance": "support" if i % 5 == 0 else "oppose" if i % 5 == 1 else "observe",
                "target": "губернатор",
                "locator": f"pub:{i}",
                "rationale": (
                    "Развёрнутое обоснование кодирования тональности и рубрики для публикации. "
                    * 8
                ),
            }
        )
    return rows


def _huge_media_frequency(coding: list[dict]) -> dict:
    by_theme = [
        {
            "name": row["theme"],
            "publications_count": 1 + (i % 5),
            "unique_stories_count": 1,
            "tone_counts": {row["tone"]: 1},
        }
        for i, row in enumerate(coding)
    ]
    by_period = [
        {
            "period": f"2024-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}",
            "publications_count": 1 + (i % 3),
            "tone_counts": {TONES[i % len(TONES)]: 1},
        }
        for i in range(len(coding))
    ]
    by_source = [
        {"name": f"Источник-{i}", "publications_count": 1, "unique_stories_count": 1}
        for i in range(80)
    ]
    return {
        "calc_id": "CALC-media-huge",
        "method_id": "media_frequency",
        "params": {"stage": "post_a03", "coding": coding},
        "result": {
            "summary": {
                "publications_count": len(coding),
                "unique_stories_count": len(coding) // 3,
                "coded_count": len(coding),
                "coverage_pct": 100.0,
                "date_min": "2024-01-01",
                "date_max": "2024-12-28",
                "stage": "post_a03",
            },
            "by_period": by_period,
            "by_rubric": [{"name": r, "publications_count": 20} for r in RUBRICS],
            "by_theme": by_theme,
            "by_tone": [{"tone": t, "publications_count": 100} for t in TONES],
            "by_source": by_source,
            "time_series": [{"period": p["period"], "media_publications": p["publications_count"]} for p in by_period],
            "period_x_tone": [{"period": p["period"], "tone_counts": p["tone_counts"]} for p in by_period],
        },
    }


def _approx_tokens(obj) -> int:
    # Conservative upper bound for mixed Russian/ASCII JSON in this codebase.
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 2)


def test_summarize_a03_coding_stratified_sample_and_distributions():
    coding = _fake_coding(400)
    summary = summarize_a03_coding(coding, sample_size=40)
    assert summary["coded_count"] == 400
    assert summary["sample_size"] == 40
    assert len(summary["sample"]) == 40
    assert sum(summary["tone_distribution"].values()) == 400
    assert sum(summary["rubric_distribution"].values()) == 400
    assert summary["top_themes"]
    assert summary["limitations"]
    sample_ids = {row["evidence_id"] for row in summary["sample"]}
    assert len(sample_ids) == 40
    rubrics_in_sample = {row["rubric"] for row in summary["sample"]}
    assert len(rubrics_in_sample) >= 8


def test_compact_a03_payload_keeps_full_when_within_packet_limit():
    coding = _fake_coding(20)
    payload = {"coding": coding, "observations": [{"text": "ok"}]}
    compact = compact_a03_payload_for_prompt(payload, packet_limit=40)
    assert compact["coding"] is coding
    assert "coding_summary" not in compact


def test_a04_packet_compacts_400_row_a03_media_frequency(env, demo_project):
    coding = _fake_coding(400)
    full = _huge_media_frequency(coding)
    stored = json.dumps(full["result"], ensure_ascii=False)

    scoped = _scope_calculations([full], 40, "A04")
    media = next(item for item in scoped if item["method_id"] == "media_frequency")
    result = media["result"]
    assert "coding" not in (media.get("params") or {})
    assert result["by_theme_truncated"] is True
    assert result["by_period_truncated"] is True
    assert len(result["by_theme"]) <= MEDIA_PROMPT_TOP_THEMES
    assert len(result["by_period"]) <= MEDIA_PROMPT_TOP_PERIODS
    assert "time_series" not in result
    assert "period_x_tone" not in result
    assert len(json.loads(stored)["by_theme"]) == 400
    assert len(json.loads(stored)["by_period"]) == 400
    assert "time_series" in json.loads(stored)

    project = demo_project["project"]
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    env["db"].execute(
        "INSERT INTO calculations(calc_id, run_id, project_id, dataset_hash, method_id, params_json, filters_json, n, "
        "assumptions_json, result_json, warnings_json, software_version, script_hash, status, partition_used, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
        (
            full["calc_id"],
            run["run_id"],
            project["project_id"],
            "hash-media-huge",
            "media_frequency",
            json.dumps(full["params"], ensure_ascii=False),
            "{}",
            400,
            "[]",
            stored,
            "[]",
            "test",
            "hash",
            "SUCCEEDED",
            "exploratory",
        ),
    )
    envelope = env["orch"].packets.build(
        project=project,
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A04",
        phase="ANALYSIS",
        task_id="TASK-a04-compact",
        packet_limit=40,
    )
    media_calc = next(item for item in envelope["calculations"] if item["method_id"] == "media_frequency")
    assert len(media_calc["result"]["by_theme"]) <= MEDIA_PROMPT_TOP_THEMES
    assert len(media_calc["result"]["by_period"]) <= MEDIA_PROMPT_TOP_PERIODS
    envelope_tokens = _approx_tokens(envelope)
    assert envelope_tokens < 12_000, envelope_tokens
    profile = env["orch"]._profile(env["orch"].get_run(run["run_id"]))
    assert profile.context_limit == 8192 or profile.context_limit == 24576
    assert profile.prompt_profile == "full"
    assert envelope["limits"]["packet_limit"] == 40


def test_downstream_artifacts_compact_a03_coding_but_sqlite_keeps_full(env, demo_project):
    coding = _fake_coding(400)
    full_payload = {
        "coding": coding,
        "observations": [{"claim": "полная запись"}],
        "corpus_limits": [],
    }
    artifact = {
        "kind": "observations",
        "artifact_id": "ART-a03-full",
        "version": 1,
        "payload": full_payload,
    }
    compact = compact_artifact_for_prompt(artifact, packet_limit=40)
    assert len(compact["payload"]["coding"]) == 40
    assert compact["payload"]["coding_summary"]["coded_count"] == 400
    assert len(full_payload["coding"]) == 400

    project = demo_project["project"]
    run = env["orch"].create_run(project["project_id"], provider_mode="MOCK")
    payload_json = json.dumps({"output": full_payload}, ensure_ascii=False)
    env["db"].execute(
        "INSERT INTO artifacts(artifact_id, run_id, project_id, kind, version, payload_json, content_hash, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))",
        (
            "ART-a03-store",
            run["run_id"],
            project["project_id"],
            "agent:A03:ANALYSIS",
            1,
            payload_json,
            sha256_json({"output": full_payload}),
        ),
    )
    stored_arts = env["orch"]._analysis_artifacts(run["run_id"])
    a03_art = next(item for item in stored_arts if item["artifact_id"] == "ART-a03-store")
    assert len(a03_art["payload"]["coding"]) == 400

    envelope = env["orch"].packets.build(
        project=project,
        run=env["orch"].get_run(run["run_id"]),
        agent_id="A05",
        phase="GENERATION",
        task_id="TASK-a05-compact",
        extra_artifacts=stored_arts,
        packet_limit=40,
    )
    packed = next(item for item in envelope["artifacts"] if item["artifact_id"] == "ART-a03-store")
    assert len(packed["payload"]["coding"]) == 40
    assert packed["payload"]["coding_summary"]["coded_count"] == 400
    full_tokens = _approx_tokens(full_payload)
    packed_tokens = _approx_tokens(packed["payload"])
    assert packed_tokens < 15_000, packed_tokens
    assert packed_tokens * 5 < full_tokens, (packed_tokens, full_tokens)
    assert _approx_tokens(envelope) < 20_000
    row = env["db"].execute_one("SELECT payload_json FROM artifacts WHERE artifact_id=?", ("ART-a03-store",))
    assert len(json.loads(row["payload_json"])["output"]["coding"]) == 400
