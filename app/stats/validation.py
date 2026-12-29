from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def _labels(pairs: list[tuple[str, str]]) -> list[str]:
    values = sorted({left for left, _ in pairs} | {right for _, right in pairs})
    return values


def cohens_kappa(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true or len(y_true) != len(y_pred):
        return 0.0
    n = len(y_true)
    agree = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    expected = sum((true_counts[label] / n) * (pred_counts[label] / n) for label in set(true_counts) | set(pred_counts))
    if expected == 1:
        return 1.0
    return (agree - expected) / (1 - expected)


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    labels = _labels(list(zip(y_true, y_pred)))
    matrix = {left: {right: 0 for right in labels} for left in labels}
    for truth, pred in zip(y_true, y_pred):
        matrix[truth][pred] += 1
    per_label = {}
    f1s = []
    weighted = 0.0
    support_total = max(1, len(y_true))
    for label in labels:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in labels if other != label)
        fn = sum(matrix[label][other] for other in labels if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        support = sum(matrix[label].values())
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        f1s.append(f1)
        weighted += f1 * support
    accuracy = sum(1 for a, b in zip(y_true, y_pred) if a == b) / support_total
    return {
        "accuracy": accuracy,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "weighted_f1": weighted / support_total,
        "cohens_kappa": cohens_kappa(y_true, y_pred),
        "confusion_matrix": matrix,
        "per_label": per_label,
        "n": len(y_true),
    }


def stratified_sample(
    rows: list[dict[str, Any]],
    *,
    sample_size: int,
    period_key: str = "period",
    rubric_key: str = "rubric",
) -> list[dict[str, Any]]:
    if sample_size <= 0 or not rows:
        return []
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(str(row.get(period_key) or ""), str(row.get(rubric_key) or ""))].append(row)
    for key in buckets:
        buckets[key].sort(key=lambda item: str(item.get("evidence_id") or item.get("publication_id") or ""))
    selected: list[dict[str, Any]] = []
    keys = sorted(buckets)
    index = 0
    while len(selected) < min(sample_size, len(rows)) and keys:
        key = keys[index % len(keys)]
        bucket = buckets[key]
        if bucket:
            selected.append(bucket.pop(0))
        if not bucket:
            keys = [item for item in keys if buckets[item]]
            index = 0
            continue
        index += 1
    return selected
