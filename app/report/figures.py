from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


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
