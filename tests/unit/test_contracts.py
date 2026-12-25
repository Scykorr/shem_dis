from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from app.agents.contracts import ContractLibrary
from app.paths import CONTRACTS_DIR

ROOT = Path(__file__).resolve().parents[2]


def test_original_validate_contracts_script():
    result = subprocess.run(
        [sys.executable, str(CONTRACTS_DIR / "validate_contracts.py")],
        cwd=str(CONTRACTS_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_library_validates_a01_examples():
    lib = ContractLibrary()
    inp = json.loads((CONTRACTS_DIR / "tests" / "A01.example.input.json").read_text(encoding="utf-8"))
    out = json.loads((CONTRACTS_DIR / "tests" / "A01.example.output.json").read_text(encoding="utf-8"))
    lib.validate("A01", "input", inp)
    lib.validate("A01", "output", out)


def test_behavior_cases_loaded():
    lib = ContractLibrary()
    ids = [c["id"] for c in lib.behavior_cases]
    assert ids == [f"C{i:02d}" for i in range(1, 31)]
    assert all(c["status"] == "NOT_RUN" for c in lib.behavior_cases)


def test_compile_full_and_compact():
    lib = ContractLibrary()
    for role in [f"A{i:02d}" for i in range(1, 12)]:
        full = lib.compile_prompt(role, "full")
        compact = lib.compile_prompt(role, "compact")
        Draft202012Validator.check_schema(full["response_schema"])
        Draft202012Validator.check_schema(compact["response_schema"])
        assert "Ты — программный агент" in full["system_instruction"]
        assert full["prompt_hash"]
        if role == "A07":
            assert "empirical_testability" in full["system_instruction"]


def test_root_prompts_match_contracts():
    for name in ["common.txt"] + [f"A{i:02d}.txt" for i in range(1, 12)]:
        a = (ROOT / "prompts" / name).read_text(encoding="utf-8")
        b = (CONTRACTS_DIR / "prompts" / name).read_text(encoding="utf-8")
        assert a == b
