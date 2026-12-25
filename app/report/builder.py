from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.db import Database
from app.hashing import sha256_json
from app.ids import utcnow
from app.report.export import build_zip, export_docx, export_html, export_markdown, media_frequency_markdown
from app.report.figures import render_figure, render_media_frequency_charts
from app.report.verify import mark_unapproved, verify_report_against_claims


class ReportBuilder:
    def __init__(self, db: Database, projects_dir: Path):
        self.db = db
        self.projects_dir = Path(projects_dir)

    def load_claims(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM claims WHERE run_id=?", (run_id,))
        return [json.loads(r["payload_json"]) | {"approved_by": r["approved_by"], "approval_time": r["approval_time"]} for r in rows]

    def approve_claims(self, run_id: str, actor: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE claims SET approved_by=?, approval_time=? WHERE run_id=?",
                (actor, utcnow(), run_id),
            )

    def latest_report(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.execute_one("SELECT * FROM reports WHERE run_id=? ORDER BY created_at DESC", (run_id,))
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def latest_media_frequency(self, run_id: str) -> dict[str, Any] | None:
        rows = self.db.execute(
            "SELECT * FROM calculations WHERE run_id=? AND method_id='media_frequency' ORDER BY created_at",
            (run_id,),
        )
        chosen = None
        for row in rows:
            item = {
                "calc_id": row["calc_id"],
                "result": json.loads(row["result_json"]),
                "method_id": row["method_id"],
                "n": row["n"],
                "status": row["status"],
                "params": json.loads(row["params_json"] or "{}"),
            }
            if item["params"].get("stage") == "post_a03":
                chosen = item
            elif chosen is None:
                chosen = item
        return chosen

    def calculations_map(self, project_id: str) -> dict[str, dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM calculations WHERE project_id=?", (project_id,))
        out = {}
        for row in rows:
            out[row["calc_id"]] = {
                "calc_id": row["calc_id"],
                "result": json.loads(row["result_json"]),
                "method_id": row["method_id"],
                "n": row["n"],
                "status": row["status"],
            }
        return out

    def final_verify(self, run_id: str, project_id: str) -> dict[str, Any]:
        claims = self.load_claims(run_id)
        report = self.latest_report(run_id)
        if not report:
            return {"ok": False, "errors": [{"code": "NO_REPORT", "message": "Нет проекта документа"}]}
        payload = report["payload"]
        figures = payload.get("figures") or []
        errors = verify_report_against_claims(
            claims=claims,
            report=payload,
            figures=figures,
            calculations=self.calculations_map(project_id),
        )
        unapproved = [c["claim_id"] for c in claims if not c.get("approved_by")]
        if unapproved:
            errors.append({"code": "CLAIMS_UNAPPROVED", "message": "Есть неутверждённые claims", "ids": unapproved})
        return {"ok": not errors, "errors": errors, "state": report["state"]}

    def approve_report(self, run_id: str, project_id: str, actor: str) -> dict[str, Any]:
        check = self.final_verify(run_id, project_id)
        if not check["ok"]:
            raise PermissionError("Утверждение запрещено: " + json.dumps(check["errors"], ensure_ascii=False))
        with self.db.transaction() as conn:
            conn.execute("UPDATE reports SET state='APPROVED' WHERE run_id=?", (run_id,))
        return {"state": "APPROVED", "actor": actor, "time": utcnow()}

    def render_and_export(self, run_id: str, project_id: str) -> dict[str, Any]:
        report = self.latest_report(run_id)
        if not report:
            return {
                "ok": False,
                "error": "NO_REPORT",
                "message": "Нет проекта документа: синтез или редактирование не сформировали отчёт.",
                "dir": None,
                "docx": None,
                "html": None,
                "json": None,
                "zip": None,
                "label": None,
                "figures": [],
            }
        payload = report["payload"] or {}
        if not payload.get("report_draft"):
            return {
                "ok": False,
                "error": "NO_REPORT",
                "message": "Проект документа отсутствует или роль A10 вернула BLOCKED",
                "dir": None,
                "docx": None,
                "html": None,
                "json": None,
                "zip": None,
                "label": None,
                "figures": [],
            }
        draft = payload.get("report_draft") or {}
        figures_spec = payload.get("figures") or []
        out_dir = self.projects_dir / project_id / "exports" / run_id
        fig_dir = out_dir / "figures"
        rendered = []
        calcs = self.calculations_map(project_id)
        for spec in figures_spec:
            rows = []
            calc = calcs.get(spec.get("calc_id") or "")
            if calc:
                result = calc.get("result") or {}
                if "periods" in result and "values" in result:
                    rows = [{"period": p, "value": v} for p, v in zip(result["periods"], result["values"])]
                elif "rows" in result:
                    rows = result["rows"]
            if not rows:
                # таблица claims как запасной зарегистрированный набор, без выдуманных чисел
                claims = self.load_claims(run_id)
                rows = [{"claim_id": c["claim_id"], "text": c["text"]} for c in claims]
                spec = dict(spec)
                spec["chart_type"] = "table"
                spec["x"] = "claim_id"
                spec["y"] = "text"
            frame = pd.DataFrame(rows)
            rendered.append(render_figure(spec, frame, fig_dir) | spec)
        media_calc = self.latest_media_frequency(run_id)
        if media_calc and media_calc.get("status") == "SUCCEEDED":
            rendered.extend(render_media_frequency_charts(media_calc.get("result") or {}, fig_dir))
        state = report["state"]
        title = draft.get("title") or "Аналитическая справка"
        sections = draft.get("sections") or []
        docx = export_docx(out_dir / "report.docx", title, sections, rendered, state)
        html = export_html(out_dir / "report.html", title, sections, rendered, state)
        md = export_markdown(
            out_dir / "report.md",
            title,
            sections,
            state,
            extra_lines=media_frequency_markdown(media_calc),
        )
        claims = self.load_claims(run_id)
        (out_dir / "claims.json").write_text(json.dumps(claims, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        files = {
            "report.docx": docx,
            "report.html": html,
            "report.md": md,
            "report.css": out_dir / "report.css",
            "claims.json": out_dir / "claims.json",
            "report.json": out_dir / "report.json",
        }
        for fig in rendered:
            files[f"figures/{Path(fig['png']).name}"] = Path(fig["png"])
            files[f"figures/{Path(fig['csv']).name}"] = Path(fig["csv"])
        zip_path = build_zip(
            out_dir / "research_bundle.zip",
            files,
            {
                "run_id": run_id,
                "project_id": project_id,
                "state": state,
                "label": mark_unapproved(state),
                "schema_version": "5.1-reg.1",
                "secrets_excluded": True,
                "report_hash": sha256_json(payload),
            },
        )
        return {
            "ok": True,
            "dir": str(out_dir),
            "docx": str(docx),
            "html": str(html),
            "json": str(out_dir / "report.json"),
            "zip": str(zip_path),
            "label": mark_unapproved(state),
            "figures": rendered,
        }
