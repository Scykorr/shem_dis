from __future__ import annotations

from app.domain.enums import ALLOWED_TRANSITIONS


class TransitionError(ValueError):
    pass


def assert_transition(current: str, target: str) -> None:
    allowed = ALLOWED_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise TransitionError(f"Переход {current} → {target} запрещён")


def can_open_holdout(phase: str) -> bool:
    return phase in {
        "PLAN_LOCKED",
        "TESTING",
        "NO_TEST_DATA",
        "SYNTHESIS",
        "HUMAN_REVIEW",
        "EDITING",
        "FINAL_VERIFY",
        "APPROVED",
        "EXPORTED",
    }
