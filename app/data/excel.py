from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook


def _cell_value(cell) -> Any:
    value = cell.value
    hyperlink = getattr(cell, "hyperlink", None)
    target = None
    if hyperlink is not None:
        target = getattr(hyperlink, "target", None) or getattr(hyperlink, "location", None)
    if target:
        return str(target)
    return value


def read_xlsx_with_hyperlinks(path: Path) -> dict[str, pd.DataFrame]:
    wb = load_workbook(path, data_only=False, read_only=False)
    tables: dict[str, pd.DataFrame] = {}
    try:
        for name in wb.sheetnames:
            ws = wb[name]
            rows = list(ws.iter_rows())
            if not rows:
                tables[name] = pd.DataFrame()
                continue
            header = []
            for idx, cell in enumerate(rows[0]):
                raw = cell.value
                header.append(str(raw) if raw not in (None, "") else f"column_{idx+1}")
            records = []
            for row in rows[1:]:
                item = {}
                empty = True
                for col, cell in zip(header, row):
                    value = _cell_value(cell)
                    if value not in (None, ""):
                        empty = False
                    item[col] = "" if value is None else value
                if not empty:
                    records.append(item)
            tables[name] = pd.DataFrame.from_records(records, columns=header)
    finally:
        wb.close()
    return tables
