from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


TONE_COLORS = {
    "POSITIVE": "#2e7d32",
    "NEUTRAL": "#90a4ae",
    "NEGATIVE": "#c62828",
    "AMBIGUOUS": "#f9a825",
    "UNASSIGNED": "#bdbdbd",
}
TONE_LABELS = {
    "POSITIVE": "Позитивная",
    "NEUTRAL": "Нейтральная",
    "NEGATIVE": "Негативная",
    "AMBIGUOUS": "Неоднозначная",
    "UNASSIGNED": "Не закодирована",
}


def render_media_frequency_charts(result: dict[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    by_period = result.get("by_period") or []
    if by_period:
        periods = [item["period"] for item in by_period]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        bottoms = [0] * len(periods)
        for tone in ("POSITIVE", "NEUTRAL", "NEGATIVE", "AMBIGUOUS"):
            values = [int((item.get("tone_counts") or {}).get(tone) or 0) for item in by_period]
            ax.bar(periods, values, bottom=bottoms, color=TONE_COLORS[tone], label=TONE_LABELS[tone])
            bottoms = [a + b for a, b in zip(bottoms, values)]
        stories = [int(item.get("unique_stories_count") or 0) for item in by_period]
        ax.plot(periods, stories, color="#1565c0", marker="o", label="Уникальные сюжеты")
        ax.set_title("Динамика публикаций и уникальных сюжетов по тональности")
        ax.set_xlabel("Период")
        ax.set_ylabel("Число публикаций")
        ax.legend(loc="best", fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        png = out_dir / "media_period_tone.png"
        csv = out_dir / "media_period_tone.csv"
        pd.DataFrame(by_period).to_csv(csv, index=False, encoding="utf-8")
        fig.savefig(png, dpi=120)
        plt.close(fig)
        rendered.append(
            {
                "figure_id": "media_period_tone",
                "png": str(png),
                "csv": str(csv),
                "caption": "Динамика публикаций по тональности и уникальные сюжеты",
                "alt_text": "Столбчатая диаграмма публикаций по периодам с разбивкой по тональности",
            }
        )

    rubrics = (result.get("by_rubric") or [])[:8]
    if rubrics:
        names = [item["name"] for item in rubrics]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        bottoms = [0] * len(names)
        for tone in ("POSITIVE", "NEUTRAL", "NEGATIVE", "AMBIGUOUS", "UNASSIGNED"):
            values = [int((item.get("tone_counts") or {}).get(tone) or 0) for item in rubrics]
            ax.barh(names, values, left=bottoms, color=TONE_COLORS[tone], label=TONE_LABELS[tone])
            bottoms = [a + b for a, b in zip(bottoms, values)]
        ax.set_title("Рубрики: публикации по тональности")
        ax.set_xlabel("Число публикаций")
        ax.set_ylabel("Рубрика")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        png = out_dir / "media_rubric_tone.png"
        csv = out_dir / "media_rubric_tone.csv"
        pd.DataFrame(rubrics).to_csv(csv, index=False, encoding="utf-8")
        fig.savefig(png, dpi=120)
        plt.close(fig)
        rendered.append(
            {
                "figure_id": "media_rubric_tone",
                "png": str(png),
                "csv": str(csv),
                "caption": "Распределение публикаций по рубрикам и тональности",
                "alt_text": "Горизонтальная диаграмма рубрик с разбивкой по тональности",
            }
        )
    return rendered


def render_figure(spec: dict[str, Any], data: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_id = spec["figure_id"]
    png = out_dir / f"{figure_id}.png"
    csv = out_dir / f"{figure_id}.csv"
    if data is None:
        data = pd.DataFrame()
    data.to_csv(csv, index=False, encoding="utf-8")
    chart = spec.get("chart_type")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = spec.get("x")
    y = spec.get("y")
    empty = data is None or data.empty or len(data.columns) == 0
    if empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "Нет данных для отображения таблицы", ha="center", va="center", fontsize=12)
    elif chart == "line" and x in data.columns and y in data.columns:
        ax.plot(data[x].astype(str), pd.to_numeric(data[y], errors="coerce"), marker="o")
    elif chart == "bar" and x in data.columns and y in data.columns:
        ax.bar(data[x].astype(str), pd.to_numeric(data[y], errors="coerce"))
    elif chart == "scatter" and x in data.columns and y in data.columns:
        ax.scatter(pd.to_numeric(data[x], errors="coerce"), pd.to_numeric(data[y], errors="coerce"))
    elif chart == "relations":
        ax.axis("off")
        flags = spec.get("flags") or []
        style = "сплошная = observed; пунктир = hypothetical"
        ax.text(0.05, 0.6, spec.get("title") or figure_id, fontsize=12)
        ax.text(0.05, 0.4, style + f"; flags={flags}", fontsize=10)
    else:
        ax.axis("off")
        table = data.head(12).astype(str)
        ax.table(cellText=table.values, colLabels=list(table.columns), loc="center")
    units = ", ".join(spec.get("units") or [])
    ax.set_title(spec.get("title") or figure_id)
    if chart in {"line", "bar", "scatter"}:
        ax.set_xlabel(f"{x or ''} {units}".strip())
        ax.set_ylabel(f"{y or ''} {units}".strip())
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)
    return {"figure_id": figure_id, "png": str(png), "csv": str(csv), "caption": spec.get("caption"), "alt_text": spec.get("alt_text")}
