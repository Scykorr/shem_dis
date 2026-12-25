from __future__ import annotations

import json
import re
from typing import Any

from app.data.locale import parse_date

RUBRIC_KEYS = (
    "rubric",
    "Принадлежность рубрикам",
    "raw_Принадлежность рубрикам",
    "category",
    "theme",
)
EVENT_KEYS = ("event_type", "Тип события", "raw_Тип события")
SOURCE_KEYS = ("media_source", "source_name", "Источник", "raw_Источник", "source")
CHANNEL_KEYS = (
    "channel",
    "Канал / Группа / Автор",
    "raw_Канал / Группа / Автор",
    "Канал",
    "raw_Канал",
)
STORY_KEYS = ("origin_group", "story_id", "ID сюжета", "raw_ID сюжета")
TONE_KEYS = ("source_tonality", "Направленность", "raw_Направленность", "tonality")
DATE_KEYS = ("date", "period", "period_start", "Дата публикации", "raw_Дата публикации")
DUP_KEYS = ("duplicate_count", "Количество дублей", "raw_Количество дублей")
REGION_KEYS = ("region", "Регионы РФ", "raw_Регионы РФ")

SPLIT_RE = re.compile(r"[;|/]+")


def _first_text(payload: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() not in {"none", "nan", "null"}:
            return text
    return ""


def clean_rubric(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return "Не указана"
    parts = [part.strip(" \t-–—") for part in SPLIT_RE.split(text) if part.strip(" \t-–—")]
    return parts[0] if parts else "Не указана"


def load_block_dictionary(project: dict[str, Any] | None) -> dict[str, str]:
    """Return lowercase label -> canonical rubric label from the project block dictionary."""
    mapping: dict[str, str] = {}
    if not project:
        return mapping
    config = project.get("config") or {}
    passport = project.get("passport") or {}
    blocks = config.get("blocks") or passport.get("blocks") or {}
    domain_map = config.get("domain_map") or passport.get("domain_map") or {}
    profile_id = config.get("profile_id") or passport.get("profile_id")
    if (not blocks or not domain_map) and profile_id:
        try:
            from app.paths import ROOT

            path = ROOT / "profiles" / "vologda" / "profile.json"
            if path.exists() and str(profile_id).startswith("vologda"):
                profile = json.loads(path.read_text(encoding="utf-8"))
                blocks = blocks or profile.get("blocks") or {}
                domain_map = domain_map or profile.get("domain_map") or {}
        except Exception:
            pass
    if isinstance(blocks, dict):
        for block_id, label in blocks.items():
            if label:
                mapping[str(label).strip().lower()] = str(label).strip()
                mapping[str(block_id).strip().lower()] = str(label).strip()
    elif isinstance(blocks, list):
        for item in blocks:
            if isinstance(item, dict):
                label = item.get("label") or item.get("block_id")
                if label:
                    mapping[str(label).strip().lower()] = str(label).strip()
                    if item.get("block_id"):
                        mapping[str(item["block_id"]).strip().lower()] = str(label).strip()
    if isinstance(domain_map, dict):
        for source_label, block_id in domain_map.items():
            canonical = mapping.get(str(block_id).strip().lower()) or str(block_id)
            mapping[str(source_label).strip().lower()] = canonical
    return mapping


def map_rubric_to_block(rubric: str, block_dictionary: dict[str, str] | None) -> str:
    cleaned = clean_rubric(rubric)
    if not block_dictionary:
        return cleaned
    return block_dictionary.get(cleaned.lower(), cleaned)


def enrich_media_payload(
    payload: dict[str, Any],
    *,
    block_dictionary: dict[str, str] | None = None,
    date_format: str | None = None,
) -> dict[str, Any]:
    """Preserve media rubric, source, story id and source tonality without changing evidence schema."""
    out = dict(payload)
    rubric_raw = _first_text(out, RUBRIC_KEYS) or _first_text(out, EVENT_KEYS)
    rubric = map_rubric_to_block(rubric_raw, block_dictionary) if rubric_raw else "Не указана"
    event_type = _first_text(out, EVENT_KEYS)
    source_name = _first_text(out, SOURCE_KEYS)
    channel = _first_text(out, CHANNEL_KEYS)
    story_id = _first_text(out, STORY_KEYS)
    source_tonality = _first_text(out, TONE_KEYS)
    published = _first_text(out, DATE_KEYS)
    parsed_date = parse_date(published, date_format) if published else None
    duplicate_count = _first_text(out, DUP_KEYS)
    region = _first_text(out, REGION_KEYS)

    out["rubric"] = rubric
    out["rubric_raw"] = rubric_raw or "Не указана"
    if event_type:
        out["event_type"] = event_type
    if source_name:
        out["media_source"] = source_name
    if channel:
        out["channel"] = channel
    if story_id:
        out["origin_group"] = story_id
        out["story_id"] = story_id
    if source_tonality:
        # Source label is stored as-is and is never treated as LLM coding.
        out["source_tonality"] = source_tonality
    if parsed_date:
        out["date"] = parsed_date
        out["period"] = out.get("period") or parsed_date
        out["period_start"] = out.get("period_start") or parsed_date
    elif published:
        out["date"] = published
        out["period"] = out.get("period") or published
    if duplicate_count:
        out["duplicate_count"] = duplicate_count
    if region and not out.get("region"):
        out["region"] = region
    return out
