from __future__ import annotations

import json
import random
from statistics import median
from typing import Any

from app.db import Database
from app.ids import new_id, utcnow


class ExperimentService:
    def __init__(self, db: Database):
        self.db = db

    def isolate_mode_runs(self, project_id: str, modes: list[str] | None = None) -> dict[str, list[str]]:
        modes = modes or ["S", "U", "I", "M"]
        result = {m: [] for m in modes}
        rows = self.db.execute("SELECT run_id, mode FROM runs WHERE project_id=?", (project_id,))
        for row in rows:
            if row["mode"] in result:
                result[row["mode"]].append(row["run_id"])
        return result

    def make_blind_forms(self, run_id: str, cards: list[dict[str, Any]], expert_ids: list[str], k: int, seed: int = 1) -> list[dict[str, Any]]:
        forms = []
        selected = cards[:k]
        for expert in expert_ids:
            rng = random.Random(f"{seed}:{expert}:{run_id}")
            order = list(selected)
            rng.shuffle(order)
            public_cards = []
            mapping = {}
            for idx, card in enumerate(order, start=1):
                blinded = f"BC-{expert}-{idx}-{new_id('B')[-4:]}"
                public_cards.append(
                    {
                        "blinded_card_id": blinded,
                        "statement": card.get("statement"),
                        "type": card.get("type"),
                        "test_plan": card.get("test_plan"),
                    }
                )
                mapping[blinded] = {"run_id": run_id, "hypothesis_id": card["hypothesis_id"], "mode_hidden": True}
            form_id = new_id("FORM")
            payload = {
                "form_id": form_id,
                "expert_id": expert,
                "k": k,
                "cards": public_cards,
                "scale": [0, 1, 2, 3, 4, 5],
                "mode_label_present": False,
            }
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO expert_forms(form_id, run_id, expert_id, payload_json, mapping_sealed_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (form_id, run_id, expert, json.dumps(payload, ensure_ascii=False), json.dumps(mapping, ensure_ascii=False), utcnow()),
                )
            forms.append(payload)
        return forms

    def import_reviews(self, form_id: str, reviews: list[dict[str, Any]]) -> dict[str, Any]:
        form = self.db.execute_one("SELECT * FROM expert_forms WHERE form_id=?", (form_id,))
        if not form:
            raise KeyError(form_id)
        payload = json.loads(form["payload_json"])
        allowed = {c["blinded_card_id"] for c in payload["cards"]}
        errors = []
        accepted = 0
        seen = set()
        for item in reviews:
            bid = item.get("blinded_card_id")
            if bid not in allowed:
                errors.append(f"неизвестный blinded_card_id {bid}")
                continue
            if bid in seen:
                errors.append(f"дубль {bid}")
                continue
            seen.add(bid)
            scores = item.get("criterion_scores") or {}
            for key, value in scores.items():
                if value is None:
                    continue
                if not isinstance(value, (int, float)) or value < 0 or value > 5:
                    errors.append(f"балл вне шкалы {bid}:{key}")
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO expert_reviews(review_row_id, form_id, blinded_card_id, expert_id, payload_json, submitted_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (new_id("ER"), form_id, bid, item.get("expert_id") or form["expert_id"], json.dumps(item, ensure_ascii=False), utcnow()),
                )
            accepted += 1
        missing = allowed - seen
        if missing:
            errors.append("не заполнены: " + ", ".join(sorted(missing)))
        return {"accepted": accepted, "errors": errors}

    def compute_q(self, admitted_unique: int, k: int, duplicates: int = 0, missing: int = 0) -> dict[str, Any]:
        j = max(0, admitted_unique)  # дубль единожды уже учтён в admitted_unique
        return {"J": j, "K": k, "Q": (j / k) if k else None, "duplicates": duplicates, "missing": missing}

    def expert_gate(self, scores_by_criterion: dict[str, list[float]], unresolved_block: bool) -> dict[str, Any]:
        if unresolved_block:
            return {"passed": False, "reason": "есть неустранённый BLOCK"}
        et = scores_by_criterion.get("empirical_testability") or []
        dg = scores_by_criterion.get("data_grounding") or []
        if not et or not dg:
            return {"passed": False, "reason": "недостаточно экспертных оценок", "agreement": None}
        med_et = median(et)
        med_dg = median(dg)
        passed = med_et >= 3 and med_dg >= 3
        agreement = None
        if len(et) >= 2:
            agreement = 1 - (max(et) - min(et)) / 5
        return {"passed": passed, "median_empirical_testability": med_et, "median_data_grounding": med_dg, "agreement": agreement}

    def mode_s_cards(self, observations: list[dict[str, Any]], n: int, question: str, scope: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
        """Детерминированный режим S без вызовов LLM."""
        cards = []
        for i, obs in enumerate(observations[: min(3, n)], start=1):
            cards.append(
                {
                    "hypothesis_id": f"H-S-{i}",
                    "version": 1,
                    "run_id": run_id,
                    "parent_version": None,
                    "type": "dynamic",
                    "question": question,
                    "statement": f"Шаблонная карточка режима S по наблюдению: {obs.get('text')}",
                    "region": scope["region"],
                    "period": scope["period"],
                    "unit_of_analysis": scope["unit_of_analysis"],
                    "level": scope["level"],
                    "variables": [{"name": "показатель", "role": "dependent", "measure": "зарегистрированное значение"}],
                    "mechanism": "не заполняется в режиме S",
                    "evidence_for": obs.get("evidence_ids") or [],
                    "evidence_against": [],
                    "alternatives": ["не заполнено"],
                    "discriminating_implications": ["не заполнено"],
                    "test_plan": "не заполнено",
                    "falsification_condition": "не заполнено",
                    "inconclusive_condition": "не заполнено",
                    "data_requirements": ["не заполнено"],
                    "limitations": ["Режим S: незаполненные поля видны, LLM не вызывался."],
                    "state": "PROPOSED",
                    "duplicate_of": None,
                    "created_by": "A05",
                }
            )
        return cards
