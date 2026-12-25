from __future__ import annotations

import json
import re
from typing import Any

NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def extract_numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", ".") for m in NUMBER_RE.finditer(text or "")}


def verify_report_against_claims(
    *,
    claims: list[dict[str, Any]],
    report: dict[str, Any],
    figures: list[dict[str, Any]],
    calculations: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    claim_map = {c["claim_id"]: c for c in claims}
    draft = report.get("report_draft") or report
    for section in draft.get("sections") or []:
        for para in section.get("paragraphs") or []:
            ids = para.get("claim_ids") or []
            if not ids:
                errors.append({"code": "NO_CLAIM", "message": "Абзац без claim_id", "text": para.get("text")})
                continue
            for cid in ids:
                if cid not in claim_map:
                    errors.append({"code": "UNKNOWN_CLAIM", "message": f"Неизвестный claim_id {cid}"})
                    continue
                claim = claim_map[cid]
                claim_nums = extract_numbers(claim.get("text") or "")
                para_nums = extract_numbers(para.get("text") or "")
                extra = para_nums - claim_nums
                # числа в абзаце должны присутствовать в claim либо в calc
                allowed = set(claim_nums)
                for calc_id in claim.get("calc_ids") or []:
                    calc = calculations.get(calc_id) or {}
                    allowed |= extract_numbers(json.dumps(calc.get("result") or {}, ensure_ascii=False))
                leaked = para_nums - allowed
                if leaked and para.get("text") != claim.get("text"):
                    # если редактор изменил число относительно claim
                    if claim_nums and para_nums != claim_nums and not para_nums.issubset(allowed | claim_nums):
                        errors.append(
                            {
                                "code": "NUMBER_CHANGED",
                                "message": f"Изменены числа в claim {cid}: {sorted(leaked)}",
                                "claim_id": cid,
                            }
                        )
                if claim.get("status") and claim["status"] not in (para.get("text") or "") and False:
                    pass
                # статус должен сохраняться, если claim явно гипотетический
                if claim.get("status") == "HYPOTHETICAL" and "опроверг" in (para.get("text") or "").lower():
                    errors.append({"code": "STATUS_CHANGED", "message": "Гипотетический статус подменён опровержением", "claim_id": cid})
    for fig in figures:
        if not fig.get("calc_id") and not fig.get("data_ref"):
            errors.append({"code": "FIGURE_NO_DATA", "message": f"График {fig.get('figure_id')} без data_ref/calc_id"})
        if fig.get("calc_id") and fig["calc_id"] not in calculations:
            errors.append({"code": "FIGURE_UNKNOWN_CALC", "message": f"Неизвестный calc_id {fig.get('calc_id')}"})
        if not fig.get("caption") or not fig.get("source_ids") or not fig.get("alt_text"):
            errors.append({"code": "FIGURE_META", "message": f"У графика {fig.get('figure_id')} нет подписи, источника или alt_text"})
    return errors


def mark_unapproved(state: str) -> str:
    return "Проект" if state != "APPROVED" else "Утверждено"
