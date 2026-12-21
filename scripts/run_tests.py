#!/usr/bin/env python3
"""Запуск полной тестовой базы MAHD 5.0."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    cmds = [
        [sys.executable, str(ROOT / "contracts" / "validate_contracts.py")],
        [sys.executable, "-m", "pytest", "-q"],
    ]
    for cmd in cmds:
        print("+", " ".join(cmd))
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
