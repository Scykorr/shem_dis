from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from jsonschema import Draft202012Validator

from app.paths import CONTRACTS_DIR, PROMPTS_DIR, SCHEMAS_DIR


class ContractError(ValueError):
    pass


class ContractLibrary:
    def __init__(self) -> None:
        self.config = json.loads((CONTRACTS_DIR / "config.json").read_text(encoding="utf-8"))
        self.rubric = json.loads((CONTRACTS_DIR / "rubric.json").read_text(encoding="utf-8"))
        self.behavior_cases = json.loads(
            (CONTRACTS_DIR / "tests" / "behavior_cases.json").read_text(encoding="utf-8")
        )

    @lru_cache(maxsize=64)
    def schema(self, agent_id: str, direction: str) -> dict[str, Any]:
        path = SCHEMAS_DIR / f"{agent_id}.{direction}.schema.json"
        if not path.exists():
            path = CONTRACTS_DIR / "schemas" / f"{agent_id}.{direction}.schema.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def validate(self, agent_id: str, direction: str, payload: dict[str, Any]) -> None:
        validator = Draft202012Validator(self.schema(agent_id, direction))
        errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
        if errors:
            messages = [f"{'/'.join(str(p) for p in err.path)}: {err.message}" for err in errors[:12]]
            raise ContractError("; ".join(messages))

    def compile_prompt(self, agent_id: str, profile: str = "full") -> dict[str, Any]:
        if agent_id not in {f"A{i:02d}" for i in range(1, 12)}:
            raise ContractError(f"Неизвестная роль {agent_id}")
        if profile not in {"full", "compact"}:
            raise ContractError(f"Неизвестный профиль {profile}")
        schema = json.loads(json.dumps(self.schema(agent_id, "output")))
        if profile == "compact":
            defs = schema.pop("$defs")
            used: set[str] = set()

            def visit(node: Any) -> None:
                if isinstance(node, dict):
                    ref = node.get("$ref")
                    if isinstance(ref, str) and ref.startswith("#/$defs/"):
                        key = ref.split("/")[-1]
                        if key not in used:
                            used.add(key)
                            visit(defs[key])
                    for val in node.values():
                        visit(val)
                elif isinstance(node, list):
                    for val in node:
                        visit(val)

            visit(schema)
            schema["$defs"] = {key: defs[key] for key in sorted(used)}
        common = (PROMPTS_DIR / "common.txt").read_text(encoding="utf-8")
        role = (PROMPTS_DIR / f"{agent_id}.txt").read_text(encoding="utf-8")
        instruction = common + "\n" + role
        if agent_id == "A07":
            instruction += "\nОбязательные якоря оценивания: " + (CONTRACTS_DIR / "rubric.json").read_text(
                encoding="utf-8"
            )
        from app.hashing import sha256_text

        return {
            "system_instruction": instruction,
            "response_schema": schema,
            "prompt_hash": sha256_text(instruction),
            "profile": profile,
        }

    def role_meta(self, agent_id: str) -> dict[str, Any]:
        for role in self.config["roles"]:
            if role["id"] == agent_id:
                return role
        raise ContractError(f"Роль {agent_id} отсутствует в config.json")
