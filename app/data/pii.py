from __future__ import annotations

import re
from typing import Any

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"
)


def scan_text(text: str) -> list[str]:
    hits = []
    if EMAIL_RE.search(text or ""):
        hits.append("email")
    if PHONE_RE.search(text or ""):
        hits.append("phone")
    return hits


def scan_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    findings = []
    kinds: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        blob = " ".join(str(v) for v in row.values() if v not in (None, ""))
        found = scan_text(blob)
        if found:
            kinds.update(found)
            findings.append({"row": idx, "types": found})
    return {
        "pii_detected": bool(findings),
        "pii_types": sorted(kinds),
        "pii_findings": findings[:100],
        "n_pii_rows": len(findings),
    }
