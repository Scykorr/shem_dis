from __future__ import annotations

from typing import Any

from app.domain.enums import SCORE_WEIGHTS


class ScoreError(ValueError):
    pass


def compute_s(scores: dict[str, Any]) -> float | None:
    values = []
    for key, weight in SCORE_WEIGHTS.items():
        raw = scores.get(key)
        if raw is None:
            return None
        if not isinstance(raw, (int, float)) or raw < 0 or raw > 5:
            raise ScoreError(f"Недопустимый балл {key}={raw}")
        values.append(weight * float(raw))
    return round(20 * sum(values), 4)


def ranking_key(item: dict[str, Any]) -> tuple:
    admitted = 0 if item.get("state") == "ADMITTED" else 1
    score = item.get("score")
    score_sort = -(score if score is not None else -1)
    testability = item.get("empirical_testability")
    test_sort = -(testability if testability is not None else -1)
    return (admitted, score_sort, test_sort, item.get("hypothesis_id") or "")
