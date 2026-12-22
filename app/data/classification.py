from __future__ import annotations

ALLOWED_CLASSIFICATIONS = {
    "open_aggregated",
    "open",
    "deidentified_aggregated",
    "personal",
    "confidential",
    "restricted",
    "unknown",
}

EXTERNAL_BLOCKED = {"personal", "confidential", "unknown", "restricted"}

RANK = {
    "open_aggregated": 0,
    "open": 0,
    "deidentified_aggregated": 1,
    "unknown": 2,
    "personal": 3,
    "confidential": 4,
    "restricted": 5,
}


class ClassificationError(ValueError):
    pass


def normalize_classification(value: str | None) -> str:
    text = (value or "unknown").strip()
    if text not in ALLOWED_CLASSIFICATIONS:
        raise ClassificationError(
            "Недопустимая классификация. Допустимы: " + ", ".join(sorted(ALLOWED_CLASSIFICATIONS))
        )
    return text


def most_restrictive(values: list[str]) -> str:
    if not values:
        return "unknown"
    return max(values, key=lambda item: RANK.get(item, 2))


def blocks_external(classification: str | None) -> bool:
    return classification is None or classification in EXTERNAL_BLOCKED
