from __future__ import annotations

from typing import Any

"""SOC-R coverage metadata for A02 aggregate (sociology) mode."""

COVERAGE_LETTERS = frozenset({"P", "S", "N"})

SOC_R_ENTRIES: dict[str, dict[str, Any]] = {
    "SOC-R01-01": {
        "title": "Президент",
        "coverage": "S",
        "maps_to": "R01",
        "role": "federal_executive",
    },
    "SOC-R01-02": {
        "title": "Губернатор",
        "coverage": "P",
        "maps_to": "R01",
        "role": "regional_executive",
    },
    "SOC-R13-01": {"title": "ИОБ R13 — аспект 1", "coverage": "P", "maps_to": "R13", "iob_auxiliary": True},
    "SOC-R13-02": {"title": "ИОБ R13 — аспект 2", "coverage": "P", "maps_to": "R13", "iob_auxiliary": True},
    "SOC-R13-03": {"title": "ИОБ R13 — аспект 3", "coverage": "N", "maps_to": "R13", "iob_auxiliary": True},
    "SOC-R13-04": {"title": "ИОБ R13 — аспект 4", "coverage": "N", "maps_to": "R13", "iob_auxiliary": True},
}

# Дополнительное покрытие блоков R02–R14 (агрегатный режим, без микроданных).
for idx, code in enumerate(
    (
        "R02",
        "R03",
        "R04",
        "R05",
        "R06",
        "R07",
        "R08",
        "R09",
        "R10",
        "R11",
        "R12",
        "R14",
    ),
    start=2,
):
    SOC_R_ENTRIES[f"SOC-{code}"] = {
        "title": f"Блок {code}",
        "coverage": "S" if idx % 3 == 0 else ("P" if idx % 3 == 1 else "N"),
        "maps_to": code,
    }


def soc_r_coverage(code: str) -> dict[str, Any] | None:
    return SOC_R_ENTRIES.get(code)


def aggregate_mode_index() -> dict[str, Any]:
    """Сводка для пакетов A02: какие SOC-R коды доступны в aggregate level."""
    by_maps_to: dict[str, list[str]] = {}
    for soc_id, meta in SOC_R_ENTRIES.items():
        target = str(meta.get("maps_to") or "")
        by_maps_to.setdefault(target, []).append(soc_id)
    iob = [k for k, v in SOC_R_ENTRIES.items() if v.get("iob_auxiliary")]
    return {
        "mode": "aggregate",
        "entries": SOC_R_ENTRIES,
        "by_r_block": by_maps_to,
        "r13_iob_auxiliary": iob,
        "iob_alias": "ИОБ",
        "coverage_legend": {
            "P": "регион / персоналии региона",
            "S": "системный / федеральный контур",
            "N": "нормативный / институциональный",
        },
        "required_examples": {
            "SOC-R01-01": "S",
            "SOC-R01-02": "P",
        },
    }