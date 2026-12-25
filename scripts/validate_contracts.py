#!/usr/bin/env python3
"""Run the MAHD 5.1 contract validator from the scripts/ entry point."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    result = subprocess.run(
        [sys.executable, str(ROOT / "contracts" / "validate_contracts.py")],
        cwd=str(ROOT / "contracts"),
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
