from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from app.hashing import sha256_file, sha256_json
from app.report.verify import mark_unapproved


def _set_run_font(run, name: str = "Times New Roman", size: int = 12) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)


def export_docx(path: Path, title: str, sections: list[dict[str, Any]], figures: list[dict[str, Any]], state: str) -> Path:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    banner = doc.add_paragraph()
    run = banner.add_run(mark_unapproved(state))
    _set_run_font(run, size=14)
    banner.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h = doc.add_paragraph()
    r = h.add_run(title)
    _set_run_font(r, size=16)
    for item in sections:
        p = doc.add_paragraph()
        rr = p.add_run(item.get("heading") or "")
        _set_run_font(rr, size=13)
        for para in item.get("paragraphs") or []:
            body = doc.add_paragraph()
            br = body.add_run(para.get("text") or "")
            _set_run_font(br)
            meta = doc.add_paragraph()
            mr = meta.add_run("claim_id: " + ", ".join(para.get("claim_ids") or []))
            _set_run_font(mr, size=10)
    for fig in figures:
        png = fig.get("png")
        if png and Path(png).exists():
            doc.add_picture(png, width=Cm(15))
            cap = doc.add_paragraph()
            cr = cap.add_run(fig.get("caption") or fig.get("figure_id"))
            _set_run_font(cr, size=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


def export_html(path: Path, title: str, sections: list[dict[str, Any]], figures: list[dict[str, Any]], state: str) -> Path:
    parts = [
        "<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'><title>",
        title,
        "</title><link rel='stylesheet' href='report.css'></head><body>",
        f"<p class='banner'>{mark_unapproved(state)}</p>",
        f"<h1>{title}</h1>",
    ]
    for item in sections:
        parts.append(f"<h2>{item.get('heading')}</h2>")
        for para in item.get("paragraphs") or []:
            parts.append(f"<p>{para.get('text')}</p>")
            parts.append("<p class='meta'>claim_id: " + ", ".join(para.get("claim_ids") or []) + "</p>")
    for fig in figures:
        png_name = Path(fig["png"]).name if fig.get("png") else ""
        if png_name:
            parts.append(f"<figure><img src='{png_name}' alt='{fig.get('alt_text') or ''}'><figcaption>{fig.get('caption') or ''}</figcaption></figure>")
    parts.append("</body></html>")
    path.write_text("".join(parts), encoding="utf-8")
    css = path.with_name("report.css")
    css.write_text("body{font-family:'Times New Roman',serif;max-width:800px;margin:2rem auto;} .banner{font-weight:bold;text-align:center;} img{max-width:100%;}", encoding="utf-8")
    return path


def media_frequency_markdown(calc: dict[str, Any] | None) -> list[str]:
    if not calc:
        return []
    result = calc.get("result") or {}
    summary = result.get("summary") or {}
    lines = [
        "## Частотный анализ медиапубликаций",
        "",
        f"Расчёт `{calc.get('calc_id')}`: публикации {summary.get('publications_count')}, "
        f"уникальные сюжеты {summary.get('unique_stories_count')}, "
        f"коэффициент дедупликации {summary.get('deduplication_ratio')}.",
        f"Период {summary.get('date_min')} — {summary.get('date_max')}; "
        f"закодировано {summary.get('coded_count')} из {summary.get('total_count')} "
        f"({summary.get('coverage_pct')}%).",
        "",
        "Тональность медиапубликаций отражает медийную повестку и не является измерением общественного мнения. "
        "Перепечатки одного `origin_group` не считаются независимыми подтверждениями. "
        "`general_sentiment` Stage 1 и `target_tone` A03 считаются раздельно и не смешиваются.",
        "",
        "### Рубрики × тональность",
        "",
        "| Рубрика | Публикации | Уникальные сюжеты | POSITIVE | NEGATIVE | NEUTRAL | AMBIGUOUS | UNASSIGNED |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in (result.get("by_rubric") or [])[:12]:
        tones = item.get("tone_counts") or {}
        lines.append(
            f"| {item.get('name')} | {item.get('publications_count')} | {item.get('unique_stories_count')} | "
            f"{tones.get('POSITIVE', 0)} | {tones.get('NEGATIVE', 0)} | {tones.get('NEUTRAL', 0)} | "
            f"{tones.get('AMBIGUOUS', 0)} | {tones.get('UNASSIGNED', 0)} |"
        )
    lines.extend(["", "### Динамика по периодам", ""])
    peak = summary.get("peak_period") or {}
    if peak:
        lines.append(
            f"Пик публикаций: {peak.get('period')} ({peak.get('publications_count')} публикаций)."
        )
        lines.append("")
    for item in (result.get("by_period") or [])[:24]:
        lines.append(
            f"- {item.get('period')}: публикации {item.get('publications_count')}, "
            f"уникальные сюжеты {item.get('unique_stories_count')}"
        )
    lines.append("")
    return lines


def export_markdown(
    path: Path,
    title: str,
    sections: list[dict[str, Any]],
    state: str,
    extra_lines: list[str] | None = None,
) -> Path:
    lines = [f"# {title}", "", f"**{mark_unapproved(state)}**", ""]
    for item in sections:
        lines.append(f"## {item.get('heading')}")
        for para in item.get("paragraphs") or []:
            lines.append(para.get("text") or "")
            lines.append("")
            lines.append("claim_id: " + ", ".join(para.get("claim_ids") or []))
            lines.append("")
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_zip(path: Path, files: dict[str, Path], manifest: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(manifest)
    manifest["files"] = {}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, file_path in files.items():
            if not file_path.exists():
                continue
            zf.write(file_path, arcname)
            manifest["files"][arcname] = sha256_file(file_path)
        raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        zf.writestr("manifest.json", raw)
    return path
