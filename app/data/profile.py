from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from app.hashing import sha256_file, sha256_json
from app.paths import ROOT

PROFILES_DIR = ROOT / "profiles"


def global_source_id(dataset_id: str, namespace: str, original_code: str) -> str:
    return f"{dataset_id}:{namespace}:{original_code}"


def load_profile(profile_id: str = "vologda") -> dict[str, Any]:
    base = PROFILES_DIR / profile_id
    profile = json.loads((base / "profile.json").read_text(encoding="utf-8"))
    audit = json.loads((base / profile.get("audit", "audit.json")).read_text(encoding="utf-8"))
    registry = _read_csv(base / profile.get("source_registry", "source_registry.csv"))
    catalog = _read_csv(base / profile.get("variable_catalog", "variable_catalog.csv"))
    collisions = _collisions(registry)
    return {
        "profile": profile,
        "audit": audit,
        "source_registry": registry,
        "variable_catalog": catalog,
        "collisions": collisions,
        "profile_hash": sha256_json(profile),
        "status": profile.get("status"),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _collisions(registry: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_code: dict[str, list[dict[str, str]]] = {}
    for row in registry:
        by_code.setdefault(row["original_code"], []).append(row)
    out = []
    for code, rows in sorted(by_code.items()):
        namespaces = sorted({r["namespace"] for r in rows})
        ids = sorted({r["source_id"] for r in rows})
        if len(ids) > 1:
            out.append({"original_code": code, "namespaces": namespaces, "source_ids": ids})
    return out


def build_manifest(profile_bundle: dict[str, Any], *, source_variant: str | None = None) -> dict[str, Any]:
    profile = profile_bundle["profile"]
    catalog = profile_bundle["variable_catalog"]
    variant = source_variant or profile.get("source_variant") or "A"
    blocks: dict[str, list[str]] = {}
    for row in catalog:
        blocks.setdefault(row["block_id"], []).append(row["variable_id"])
    variable_ids = [row["variable_id"] for row in catalog]
    context = {
        "dataset_id": profile["dataset_id"],
        "dataset_hash": profile["sha256"],
        "source_variant": variant,
        "media_availability": profile.get("media_availability") or "ABSENT",
        "ant_availability": profile.get("ant_availability") or "NOT_AVAILABLE",
        "stage": "PREPARE",
        "block_ids": sorted(blocks),
        "packet_id": f"{profile['dataset_id']}:manifest",
        "manifest_hash": "pending",
        "allowed_variable_ids": variable_ids,
        "allowed_pair_ids": [],
        "allowed_family_ids": [],
        "holdout_authorized": False,
    }
    manifest = {
        "schema_version": "5.1-reg.1",
        "dataset_context": context,
        "blocks": [
            {"block_id": block_id, "label": profile.get("blocks", {}).get(block_id, block_id), "variable_ids": ids}
            for block_id, ids in sorted(blocks.items())
        ],
        "pairs": [],
        "families": [],
        "approval_status": "DRAFT",
        "approved_by": None,
        "approved_at": None,
    }
    manifest["dataset_context"]["manifest_hash"] = sha256_json(
        {k: manifest[k] for k in manifest if k != "dataset_context"} | {"dataset_id": profile["dataset_id"]}
    )
    return manifest


def profile_coverage_report(profile_bundle: dict[str, Any]) -> dict[str, Any]:
    audit = profile_bundle["audit"]
    profile = profile_bundle["profile"]
    return {
        "profile_id": profile["profile_id"],
        "status": profile["status"],
        "sha256": profile["sha256"],
        "sheet_count": audit.get("sheet_count"),
        "monthly_periods": audit.get("monthly_periods"),
        "monthly_variables": audit.get("monthly_variables"),
        "new_annual_records": audit.get("new_annual_records"),
        "survey_records": audit.get("survey_records"),
        "new_operational_records": audit.get("new_operational_records"),
        "source_registry_entries": len(profile_bundle["source_registry"]),
        "variable_catalog_entries": len(profile_bundle["variable_catalog"]),
        "collisions": profile_bundle["collisions"],
        "source_verification": audit.get("source_verification"),
        "holdout": profile.get("limits", {}).get("holdout"),
        "note": "Профиль является проектом и требует утверждения исследователем; источники по URL не перепроверены.",
    }


def resolve_source(profile_bundle: dict[str, Any], namespace: str, original_code: str) -> str:
    dataset_id = profile_bundle["profile"]["dataset_id"]
    expected = global_source_id(dataset_id, namespace, original_code)
    matches = [r for r in profile_bundle["source_registry"] if r["source_id"] == expected]
    if not matches:
        raise KeyError(f"Неразрешённая ссылка источника {expected}")
    return expected
