#!/usr/bin/env python3
"""Резервное копирование каталога data/ без секретов."""
from __future__ import annotations

import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
DST = ROOT / "backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"Каталог {SRC} не найден")
    DST.parent.mkdir(exist_ok=True)
    shutil.copytree(SRC, DST)
    print(f"Резервная копия: {DST}")


if __name__ == "__main__":
    main()
