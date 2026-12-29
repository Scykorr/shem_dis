from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

TONES = (
    "POSITIVE",
    "NEGATIVE",
    "NEUTRAL",
    "AMBIGUOUS",
    "NO_TARGET",
    "NO_EVALUATION",
    "NOT_SELECTED",
    "NOT_CODED",
    "UNASSIGNED",
)
# Evaluative target_tone statuses that count toward coded coverage.
CODED_TONES = {"POSITIVE", "NEGATIVE", "NEUTRAL", "AMBIGUOUS"}
TARGET_TONE_STATUSES = {
    "POSITIVE",
    "NEGATIVE",
    "NEUTRAL",
    "AMBIGUOUS",
    "NO_TARGET",
    "NO_EVALUATION",
    "NOT_SELECTED",
    "NOT_CODED",
}


def _text(value: Any, fallback: str = "") -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return fallback
    return text


def _period_of(row: pd.Series) -> str:
    for key in ("period", "date", "period_start", "publication_date"):
        if key in row and _text(row.get(key)):
            return _text(row.get(key))[:10]
    return "не указан"


def _tone_of(row: pd.Series) -> str:
    tone = _text(row.get("tone")).upper()
    return tone if tone in TARGET_TONE_STATUSES else "UNASSIGNED"


def _empty_tones() -> dict[str, int]:
    return {tone: 0 for tone in TONES}


def _share(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(100.0 * part / total, 4)


def isolate_partition(data: pd.DataFrame, partition_used: str) -> pd.DataFrame:
    if data.empty or "partition" not in data.columns:
        return data
    if partition_used == "holdout":
        return data[data["partition"].astype(str) == "holdout"].copy()
    return data[data["partition"].astype(str) != "holdout"].copy()


def apply_coding(data: pd.DataFrame, coding: list[dict[str, Any]] | None) -> pd.DataFrame:
    work = data.copy()
    if "theme" not in work.columns:
        work["theme"] = None
    if "tone" not in work.columns:
        work["tone"] = None
    by_id = {}
    for item in coding or []:
        evidence_id = _text(item.get("evidence_id"))
        if evidence_id:
            by_id[evidence_id] = item
    if not by_id or "evidence_id" not in work.columns:
        return work
    themes = []
    tones = []
    for _, row in work.iterrows():
        coded = by_id.get(_text(row.get("evidence_id")))
        if coded:
            themes.append(_text(coded.get("theme")) or None)
            tone = _text(coded.get("tone")).upper()
            tones.append(tone if tone in TARGET_TONE_STATUSES else None)
        else:
            themes.append(row.get("theme"))
            tones.append(row.get("tone"))
    work["theme"] = themes
    work["tone"] = tones
    return work


def _group_table(data: pd.DataFrame, key: str, total_pubs: int, total_stories: int) -> list[dict[str, Any]]:
    rows = []
    for name, group in data.groupby(key, dropna=False):
        label = _text(name, "Не указана")
        pubs = int(len(group))
        stories = int(group["origin_group"].nunique())
        tones = _empty_tones()
        for tone in group["tone_norm"]:
            tones[tone] = tones.get(tone, 0) + 1
        rows.append(
            {
                "name": label,
                "publications_count": pubs,
                "publications_share_pct": _share(pubs, total_pubs),
                "unique_stories_count": stories,
                "unique_stories_share_pct": _share(stories, total_stories),
                "tone_counts": tones,
            }
        )
    rows.sort(key=lambda item: (-item["publications_count"], item["name"]))
    return rows


def compute_media_frequency(
    frame: pd.DataFrame,
    *,
    params: dict[str, Any] | None = None,
    partition_used: str = "exploratory",
) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    warnings = [
        "Медийная тональность описывает повестку сообщений и не равна общественному мнению.",
        "Перепечатки одного origin_group не считаются независимыми подтверждениями.",
    ]
    data = isolate_partition(frame.copy(), partition_used)
    if data.empty:
        return {"reason": "нет медиапубликаций в разрешённой выборке"}, 0, ["нет данных"], "BLOCKED"

    data = apply_coding(data, params.get("coding") or [])
    if "origin_group" not in data.columns:
        data["origin_group"] = [f"row-{i}" for i in range(len(data))]
    data["origin_group"] = data["origin_group"].map(lambda value: _text(value, "не указан"))
    data["period_norm"] = data.apply(_period_of, axis=1)
    data["tone_norm"] = data.apply(_tone_of, axis=1)
    if "general_sentiment" in data.columns:
        data["general_sentiment_norm"] = data["general_sentiment"].map(
            lambda value: _text(value).upper() if _text(value).upper() in CODED_TONES else "UNASSIGNED"
        )
    else:
        data["general_sentiment_norm"] = "UNASSIGNED"
    rubric_col = "rubric" if "rubric" in data.columns else None
    data["rubric_norm"] = data[rubric_col].map(lambda value: _text(value, "Не указана")) if rubric_col else "Не указана"
    data["theme_norm"] = data["theme"].map(lambda value: _text(value, "Не указана")) if "theme" in data.columns else "Не указана"
    source_col = next((col for col in ("media_source", "channel", "source") if col in data.columns), None)
    if source_col:
        data["source_norm"] = data[source_col].map(lambda value: _text(value, "Не указан"))
    else:
        data["source_norm"] = "Не указан"

    publications_count = int(len(data))
    unique_stories_count = int(data["origin_group"].nunique())
    coded_count = int((data["tone_norm"] != "UNASSIGNED").sum())
    dates = sorted(period for period in data["period_norm"].unique() if period != "не указан")
    period_counts = data.groupby("period_norm").size().to_dict()
    peak_period = None
    if period_counts:
        peak_name = sorted(period_counts, key=lambda key: (-period_counts[key], key))[0]
        peak_period = {"period": peak_name, "publications_count": int(period_counts[peak_name])}

    by_period = []
    for period, group in data.groupby("period_norm"):
        tones = _empty_tones()
        for tone in group["tone_norm"]:
            tones[tone] += 1
        by_period.append(
            {
                "period": period,
                "publications_count": int(len(group)),
                "unique_stories_count": int(group["origin_group"].nunique()),
                "tone_counts": tones,
            }
        )
    by_period.sort(key=lambda item: item["period"])

    by_tone = []
    for tone in TONES:
        subset = data[data["tone_norm"] == tone]
        pubs = int(len(subset))
        stories = int(subset["origin_group"].nunique()) if pubs else 0
        by_tone.append(
            {
                "tone": tone,
                "publications_count": pubs,
                "publications_share_pct": _share(pubs, publications_count),
                "unique_stories_count": stories,
                "unique_stories_share_pct": _share(stories, unique_stories_count),
            }
        )

    by_rubric = _group_table(data, "rubric_norm", publications_count, unique_stories_count)
    by_theme = _group_table(data, "theme_norm", publications_count, unique_stories_count)
    by_source = _group_table(data, "source_norm", publications_count, unique_stories_count)

    rubric_x_tone = []
    for rubric, group in data.groupby("rubric_norm"):
        tones = _empty_tones()
        for tone in group["tone_norm"]:
            tones[tone] += 1
        rubric_x_tone.append({"rubric": _text(rubric, "Не указана"), "tone_counts": tones, "publications_count": int(len(group))})
    rubric_x_tone.sort(key=lambda item: (-item["publications_count"], item["rubric"]))

    period_x_tone = []
    for item in by_period:
        period_x_tone.append({"period": item["period"], "tone_counts": item["tone_counts"], "publications_count": item["publications_count"]})

    time_series = []
    for item in by_period:
        pubs = item["publications_count"]
        tones = item["tone_counts"]
        time_series.append(
            {
                "period": item["period"],
                "media_publications": pubs,
                "media_unique_stories": item["unique_stories_count"],
                "media_positive_count": tones["POSITIVE"],
                "media_negative_count": tones["NEGATIVE"],
                "media_neutral_count": tones["NEUTRAL"],
                "media_negative_share_pct": _share(tones["NEGATIVE"], pubs),
                "media_positive_share_pct": _share(tones["POSITIVE"], pubs),
            }
        )

    result = {
        "summary": {
            "publications_count": publications_count,
            "unique_stories_count": unique_stories_count,
            "deduplication_ratio": round(unique_stories_count / publications_count, 6) if publications_count else 0.0,
            "date_min": dates[0] if dates else None,
            "date_max": dates[-1] if dates else None,
            "distinct_periods": len(dates),
            "coded_count": coded_count,
            "total_count": publications_count,
            "coverage_pct": _share(coded_count, publications_count),
            "peak_period": peak_period,
            "partition_used": partition_used,
            "stage": params.get("stage") or "structural",
        },
        "by_period": by_period,
        "by_rubric": by_rubric,
        "by_theme": by_theme,
        "by_tone": by_tone,
        "by_target_tone": by_tone,
        "by_general_sentiment": _group_table(data, "general_sentiment_norm", publications_count, unique_stories_count),
        "rubric_x_tone": rubric_x_tone,
        "period_x_tone": period_x_tone,
        "by_source": by_source,
        "time_series": time_series,
        "methodological_note": "Тональность медиапубликаций отражает медийную повестку и не является измерением общественного мнения.",
        "sentiment_distinction": "general_sentiment — общая тональность текста Stage 1 NLP; target_tone — оценка A03 относительно предмета паспорта. Эти ряды нельзя смешивать.",
    }
    return result, publications_count, warnings, "SUCCEEDED"
