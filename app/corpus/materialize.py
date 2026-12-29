from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from app.corpus.store import CorpusStore
from app.data.evidence import EvidenceStore
from app.data.importer import DataManager
from app.data.split import SplitService


def materialize_corpus_slice(
    store: CorpusStore,
    *,
    data: DataManager,
    splits: SplitService,
    evidence: EvidenceStore,
    project_id: str,
    region_id: str,
    region_name: str,
    date_from: str | None = None,
    date_to: str | None = None,
    model_version: str | None = None,
    publication_ids: list[str] | None = None,
    work_dir: Path,
) -> dict[str, Any]:
    rows = store.list_publications(region_id, date_from=date_from, date_to=date_to)
    if publication_ids is not None:
        allowed = set(publication_ids)
        rows = [row for row in rows if row["publication_id"] in allowed]
    publication_ids = [row["publication_id"] for row in rows]
    if model_version:
        loaded = store.list_nlp_annotations(publication_ids, model_version)
    elif hasattr(store, "list_latest_nlp_annotations"):
        loaded = store.list_latest_nlp_annotations(publication_ids)
    else:
        loaded = store.list_nlp_annotations(publication_ids, "rule-based-v3")
    annotations = {item["publication_id"]: item for item in loaded}
    work_dir.mkdir(parents=True, exist_ok=True)
    csv_path = work_dir / f"{region_id}_slice.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "locator",
                "text",
                "origin_group",
                "date",
                "media_source",
                "channel",
                "rubric",
                "general_sentiment",
                "mentions_target",
            ],
        )
        writer.writeheader()
        for row in rows:
            ann = annotations.get(row["publication_id"]) or {}
            writer.writerow(
                {
                    "locator": row["publication_id"],
                    "text": row.get("cleaned_text") or row.get("title") or "",
                    "origin_group": row.get("story_id") or row["publication_id"],
                    "date": (
                        row.get("published_at").isoformat()
                        if hasattr(row.get("published_at"), "isoformat")
                        else (row.get("published_at") or "")
                    ),
                    "media_source": row.get("source") or "",
                    "channel": row.get("channel") or "",
                    "rubric": ann.get("rubric") or row.get("rubric_source") or "Не указана",
                    "general_sentiment": ann.get("general_sentiment") or "",
                    "mentions_target": "1" if ann.get("mentions_target") else "0",
                }
            )
    imported = data.import_source(
        project_id=project_id,
        file_path=csv_path,
        kind="media",
        title=f"corpus:{region_id}",
        mapping={
            "text": "text",
            "locator": "locator",
            "origin_group": "origin_group",
            "date": "date",
            "media_source": "media_source",
            "channel": "channel",
            "rubric": "rubric",
            # CSV already carries Stage-1 fields; mapping embeds them into the bulk insert payload.
            "general_sentiment": "general_sentiment",
            "mentions_target": "mentions_target",
        },
        classification="restricted",
    )
    by_locator = {row["publication_id"]: annotations.get(row["publication_id"]) or {} for row in rows}
    # Normalize annotation types in one transaction (executemany) instead of per-row commits.
    updates: list[tuple[str, str]] = []
    for item in data.load_rows(imported["dataset_id"]):
        payload = dict(item["payload"])
        ann = by_locator.get(str(payload.get("locator") or payload.get("_locator") or "")) or {}
        payload["general_sentiment"] = ann.get("general_sentiment")
        payload["mentions_target"] = bool(ann.get("mentions_target"))
        if ann.get("rubric"):
            payload["rubric"] = ann["rubric"]
        updates.append((json.dumps(payload, ensure_ascii=False), item["row_id"]))
    if updates:
        with data.db.transaction() as conn:
            conn.executemany(
                "UPDATE dataset_rows SET payload_json=? WHERE row_id=?",
                updates,
            )
    data.approve_dataset(imported["dataset_id"])
    split = splits.split_project(project_id)
    splits.approve_split(split["split_id"])
    created = evidence.materialize_from_datasets(project_id, region_name, "корпус")
    return {"dataset_id": imported["dataset_id"], "publications": len(rows), "evidence_created": created}
