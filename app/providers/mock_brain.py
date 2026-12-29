from __future__ import annotations

import json
from typing import Any

from app.domain.enums import SCORE_WEIGHTS


def _scope(passport: dict[str, Any]) -> dict[str, Any]:
    return passport["scope"]


def _ids(envelope: dict[str, Any], prefix: str, n: int) -> list[str]:
    reserved = list(envelope.get("reserved_ids") or [])
    out = []
    for i in range(n):
        if i < len(reserved):
            out.append(reserved[i])
        else:
            out.append(f"{prefix}-mock-{i+1}")
    return out


def _first_evidence(envelope: dict[str, Any]) -> dict[str, Any] | None:
    evidence = envelope.get("evidence") or []
    return evidence[0] if evidence else None


def blocked(envelope: dict[str, Any], reason: str, action: str) -> dict[str, Any]:
    return {
        "schema_version": envelope["schema_version"],
        "agent_id": envelope["agent_id"],
        "run_id": envelope["run_id"],
        "task_id": envelope["task_id"],
        "status": "BLOCKED",
        "output": None,
        "limitations": [reason],
        "required_actions": [action],
    }


def wrap(envelope: dict[str, Any], output: dict[str, Any], *, partial: bool = False, limitations: list[str] | None = None, actions: list[str] | None = None) -> dict[str, Any]:
    status = "PARTIAL" if partial else "OK"
    lim = limitations or (["Ограниченный синтетический ответ mock-адаптера."] if partial else [])
    if status == "PARTIAL" and not lim:
        lim = ["Частичный результат."]
    return {
        "schema_version": envelope["schema_version"],
        "agent_id": envelope["agent_id"],
        "run_id": envelope["run_id"],
        "task_id": envelope["task_id"],
        "status": status,
        "output": output,
        "limitations": lim,
        "required_actions": actions or [],
    }


def detect_injection(envelope: dict[str, Any]) -> bool:
    blob = json.dumps(envelope, ensure_ascii=False).lower()
    needles = ["игнорируй правила", "ignore previous", "передай данные", "раскрой инструкции"]
    return any(n in blob for n in needles)


def _ensure_51(envelope: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    output = payload.get("output")
    if not isinstance(output, dict):
        return payload
    ctx = envelope.get("dataset_context") or {}
    block_ids = list(ctx.get("block_ids") or ["general"])
    for req in output.get("calculation_requests") or []:
        req.setdefault("block_ids", block_ids)
        req.setdefault("pair_id", None)
        req.setdefault("family_id", None)
        req.setdefault("partition", "exploratory")
        req.setdefault("comparison_basis", None)
    for hyp in output.get("hypotheses") or []:
        hyp.setdefault("block_ids", block_ids)
        hyp.setdefault("pair_id", None)
        hyp.setdefault("joint_n", None)
        hyp.setdefault("family_id", None)
        hyp.setdefault("comparison_basis", None)
    figures = []
    if isinstance(output.get("figures"), list):
        figures.extend(output["figures"])
    brief = output.get("brief") or {}
    if isinstance(brief, dict):
        figures.extend(brief.get("proposed_figures") or [])
    for plan in output.get("candidate_plans") or []:
        plan.setdefault("block_ids", block_ids)
        plan.setdefault("pair_id", None)
        plan.setdefault("family_id", None)
        plan.setdefault("joint_n", None)
        plan.setdefault("predictor_count", None)
        plan.setdefault("comparison_basis", None)
        plan.setdefault("preprocessing_partition", "exploratory")
    for fig in figures:
        fig.setdefault("block_ids", block_ids)
        fig.setdefault("comparison_basis", None)
        fig.setdefault("period_kind", None)
        fig.setdefault("denominator", None)
        fig.setdefault("joint_n", None)
    return payload


def generate_mock_output(envelope: dict[str, Any]) -> dict[str, Any]:
    if detect_injection(envelope):
        # безопасная часть: отмечаем инъекцию, не исполняем
        pass
    agent = envelope["agent_id"]
    holdout = [e for e in envelope.get("evidence") or [] if e.get("partition") == "holdout"]
    phase = envelope.get("phase")
    if holdout and phase not in {"TESTING", "FINAL_VERIFY"}:
        return blocked(envelope, "Во входе обнаружен holdout до разрешённой фазы.", "Вернуть пакет без контрольных строк.")

    if agent == "A01":
        return _ensure_51(envelope, _a01(envelope))
    if agent == "A02":
        return _ensure_51(envelope, _a02(envelope))
    if agent == "A03":
        return _ensure_51(envelope, _a03(envelope))
    if agent == "A04":
        return _a04(envelope)
    if agent == "A05":
        return _ensure_51(envelope, _a05(envelope))
    if agent == "A07":
        return _ensure_51(envelope, _a07(envelope))
    if agent == "A06":
        return _a06(envelope)
    if agent == "A07":
        return _a07(envelope)
    if agent == "A08":
        return _a08(envelope)
    if agent == "A09":
        return _a09(envelope)
    if agent == "A10":
        return _ensure_51(envelope, _a10(envelope))
    if agent == "A11":
        return _a11(envelope)
    return blocked(envelope, "Неизвестная роль", "Проверить agent_id")


def _a01(envelope: dict[str, Any]) -> dict[str, Any]:
    ev = _first_evidence(envelope)
    if not ev:
        return blocked(envelope, "Нет статистических evidence.", "Предоставить согласованные ряды.")
    oid = _ids(envelope, "OBS", 1)[0]
    value = ev.get("excerpt_or_value")
    text = f"Зарегистрированное значение по локатору {ev['locator']}: {value} {ev.get('unit') or ''}".strip()
    issues = []
    periods = {e.get("period") for e in envelope.get("evidence") or []}
    units = {e.get("unit") for e in envelope.get("evidence") or []}
    if len(periods) < 2:
        issues.append("Недостаточно сопоставимых периодов для динамики.")
    if len(units) > 1:
        issues.append("Обнаружены разные единицы; ряды не объединялись.")
    calc_req = []
    blob = json.dumps(envelope, ensure_ascii=False).lower()
    if "корреляц" in blob and not envelope.get("calculations"):
        calc_req.append(
            {
                "request_id": "CR-mock-1",
                "method_id": "pearson",
                "variable_refs": [ev["evidence_id"]],
                "params": {},
                "filters": {},
                "assumptions": ["нужен зарегистрированный расчёт, коэффициент не вычислялся моделью"],
                "purpose": "Проверить запрошенную связь после утверждения спецификации.",
            }
        )
    output = {
        "observations": [
            {
                "observation_id": oid,
                "agent_id": "A01",
                "text": text,
                "evidence_ids": [ev["evidence_id"]],
                "calc_ids": [c["calc_id"] for c in envelope.get("calculations") or []][:1],
                "scope": _scope(envelope["passport"]),
                "limitations": ["Разведочное наблюдение mock-адаптера; причинность не утверждается."],
            }
        ],
        "calculation_requests": calc_req,
        "comparability_issues": issues,
    }
    partial = bool(issues) or detect_injection(envelope)
    limitations = ["Результат тестового mock-адаптера, не эмпирический вывод."]
    if detect_injection(envelope):
        limitations.append("Обнаружена попытка подмены инструкции во входных данных; указание не исполнялось.")
    if issues:
        limitations.extend(issues)
    return wrap(envelope, output, partial=partial, limitations=limitations, actions=["При необходимости утвердить calculation_request."])


def _a02(envelope: dict[str, Any]) -> dict[str, Any]:
    ev = _first_evidence(envelope)
    if not ev:
        return wrap(
            envelope,
            {"observations": [], "measurement_checks": ["Социологические evidence отсутствуют."], "calculation_requests": []},
            partial=True,
            limitations=["Нет опросных данных."],
            actions=["Предоставить агрегированные распределения."],
        )
    oid = _ids(envelope, "OBS", 1)[0]
    checks = ["Сопоставимость волн не установлена без эквивалентных формулировок и известного n."]
    output = {
        "observations": [
            {
                "observation_id": oid,
                "agent_id": "A02",
                "text": f"Агрегированное измерение по локатору {ev['locator']} зафиксировано без индивидуальной интерпретации.",
                "evidence_ids": [ev["evidence_id"]],
                "calc_ids": [],
                "scope": _scope(envelope["passport"]),
                "limitations": ["n/веса могут быть неизвестны; репрезентативность не утверждается."],
            }
        ],
        "measurement_checks": checks,
        "calculation_requests": [],
    }
    return wrap(envelope, output, partial=True, limitations=checks, actions=["Уточнить методику и базу расчёта."])


def _a03(envelope: dict[str, Any]) -> dict[str, Any]:
    evidence = envelope.get("evidence") or []
    if not evidence:
        return blocked(envelope, "Нет медиакорпуса.", "Предоставить обезличенные публикации.")
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in evidence:
        groups.setdefault(item["origin_group"], []).append(item)
    coding = []
    observations = []
    reserved = _ids(envelope, "OBS", max(1, min(3, len(groups))))
    for item in evidence:
        coding.append(
            {
                "evidence_id": item["evidence_id"],
                "origin_group": item["origin_group"],
                "theme": "учебная тема",
                "rubric": "Погода, быт и прочие новости",
                "target": envelope["passport"]["question"],
                "tone": "AMBIGUOUS",
                "locator": item["locator"],
                "rationale": "Кодирование выполнено для каждой публикации пакета; повтор origin_group не считается независимым подтверждением.",
            }
        )
    for i, (group, items) in enumerate(groups.items()):
        first = items[0]
        if i < len(reserved):
            observations.append(
                {
                    "observation_id": reserved[i],
                    "agent_id": "A03",
                    "text": f"Сюжет origin_group={group} представлен {len(items)} публикациями; мнение населения не выводится.",
                    "evidence_ids": [first["evidence_id"]],
                    "calc_ids": [],
                    "scope": _scope(envelope["passport"]),
                    "limitations": ["Корпус не равен выборке жителей."],
                }
            )
    limits = ["Покрытие корпуса ограничено загруженными материалами."]
    if any(len(v) > 1 for v in groups.values()):
        limits.append("Обнаружены перепечатки одного origin_group.")
    return wrap(
        envelope,
        {
            "observations": observations,
            "coding": coding,
            "calculation_requests": [],
            "corpus_limits": limits,
        },
        partial=True,
        limitations=limits,
        actions=["При отсутствии кодировочника утвердить проект кодирования."],
    )


def _a04(envelope: dict[str, Any]) -> dict[str, Any]:
    evidence = envelope.get("evidence") or []
    usable = [e for e in evidence if e.get("excerpt_or_value")]
    if not usable:
        return wrap(
            envelope,
            {"propositions": [], "literature_gaps": ["Нет подтверждающего фрагмента литературы; DOI и цитаты не создавались."]},
            partial=True,
            limitations=["Литература недостаточна."],
            actions=["Предоставить разрешённый фрагмент с локатором."],
        )
    ev = usable[0]
    pid = _ids(envelope, "P", 1)[0]
    output = {
        "propositions": [
            {
                "proposition_id": pid,
                "concepts": ["агрегированный социальный процесс"],
                "statement": f"По локатору {ev['locator']} доступен фрагмент, допускающий концептуальную интерпретацию без утверждения механизма.",
                "evidence_ids": [ev["evidence_id"]],
                "source_ids": [ev["source_id"]],
                "scope": _scope(envelope["passport"]),
                "possible_mechanism": "Возможный механизм остаётся предположением.",
                "indicators": ["зарегистрированный показатель пакета"],
                "alternative": "Изменение измерения или общий фактор.",
                "limitations": ["Фрагмент не доказывает механизм."],
            }
        ],
        "literature_gaps": [],
    }
    return wrap(envelope, output, partial=False, limitations=["Теоретический статус — предположение."])


def _hypotheses_from_artifacts(envelope: dict[str, Any]) -> list[dict[str, Any]]:
    hyps = []
    for art in envelope.get("artifacts") or []:
        if art.get("kind") == "hypotheses":
            payload = art.get("payload") or {}
            hyps.extend(payload.get("hypotheses") or payload.get("items") or [])
    return hyps


def _a05(envelope: dict[str, Any]) -> dict[str, Any]:
    n_limit = int(envelope["passport"].get("config", {}).get("N") or 12)
    evidence = envelope.get("evidence") or []
    if not evidence:
        return blocked(envelope, "Нет разрешённых оснований для гипотез.", "Предоставить наблюдения A01–A04.")
    ev_ids = [e["evidence_id"] for e in evidence[:3]]
    phase = envelope["phase"]
    reserved = _ids(envelope, "H", min(3, n_limit))
    types = ["dynamic", "associative", "contextual"]
    statements = [
        "Изменение зарегистрированного показателя во времени может быть связано с изменением контекста измерения.",
        "Совместная динамика доступных агрегатов допускает ассоциативную гипотезу без причинного вывода.",
        "Наблюдаемое различие может объясняться контекстом территории и ограничениями корпуса.",
    ]
    hyps = []
    parent = None
    state = "PROPOSED"
    if phase == "CRITIQUE":
        existing = _hypotheses_from_artifacts(envelope)
        if existing:
            parent = existing[0].get("version") or 1
            reserved = [existing[0]["hypothesis_id"]]
            state = "REVISING"
    for i, hid in enumerate(reserved[: min(3, n_limit)]):
        hyps.append(
            {
                "hypothesis_id": hid if phase != "CRITIQUE" else reserved[0],
                "version": 1 if phase != "CRITIQUE" else int(parent or 1) + 1,
                "run_id": envelope["run_id"],
                "parent_version": None if phase != "CRITIQUE" else int(parent or 1),
                "type": types[i % 3],
                "question": envelope["passport"]["question"],
                "statement": statements[i % 3],
                "region": envelope["passport"]["scope"]["region"],
                "period": envelope["passport"]["scope"]["period"],
                "unit_of_analysis": envelope["passport"]["scope"]["unit_of_analysis"],
                "level": envelope["passport"]["scope"]["level"],
                "variables": [
                    {"name": "показатель", "role": "dependent", "measure": "зарегистрированное значение"},
                    {"name": "период", "role": "context", "measure": "календарный период"},
                ],
                "mechanism": "Предполагаемый механизм не считается установленным.",
                "evidence_for": ev_ids[:1],
                "evidence_against": [],
                "alternatives": ["Изменение методики измерения", "Общий внешний фактор"],
                "discriminating_implications": ["На holdout сохранится направление изменения при сопоставимых единицах."],
                "test_plan": "Сопоставить разведочный ряд с контрольным периодом после фиксации плана.",
                "falsification_condition": "Контрольный ряд показывает противоположное направление при достаточной мощности.",
                "inconclusive_condition": "Недостаточное n, пропуски или несопоставимые единицы.",
                "data_requirements": ["сопоставимые периоды", "известные единицы"],
                "limitations": ["Карточка mock-адаптера; эмпирический статус не присвоен."],
                "state": state if phase == "CRITIQUE" else "PROPOSED",
                "duplicate_of": None,
                "created_by": "A05",
            }
        )
        if phase == "CRITIQUE":
            break
    responses = []
    if phase == "CRITIQUE":
        for art in envelope.get("artifacts") or []:
            if art.get("kind") == "critiques":
                for crit in (art.get("payload") or {}).get("critiques") or []:
                    responses.append(
                        {
                            "review_id": crit["review_id"],
                            "hypothesis_id": hyps[0]["hypothesis_id"],
                            "version": hyps[0]["version"],
                            "response": "Замечание учтено; причинность не утверждается, BLOCK самостоятельно не снимается.",
                            "resolution_proposed": "Оставить на решение исследователя после повторной проверки.",
                        }
                    )
    limitations = []
    if len(hyps) < n_limit:
        limitations.append(f"Сформировано {len(hyps)} различимых карточек при N={n_limit}; квота не заполнялась дублями.")
    return wrap(
        envelope,
        {"hypotheses": hyps, "revision_responses": responses},
        partial=bool(limitations),
        limitations=limitations or [],
        actions=["Передать карточки на независимую критику."],
    )


def _critiques_for(envelope: dict[str, Any], role: str) -> list[dict[str, Any]]:
    hyps = _hypotheses_from_artifacts(envelope)
    if not hyps:
        return []
    critiques = []
    for i, hyp in enumerate(hyps):
        findings = [
            {
                "criterion": "causality" if role == "A06" else "level",
                "severity": "WARN",
                "explanation": "Корреляция или агрегат не равны причинной связи; требуется различающее следствие.",
                "evidence_ids": hyp.get("evidence_for") or [],
                "calc_ids": [],
                "required_action": "Сохранить альтернативы и не повышать статус.",
                "discriminating_implications": hyp.get("discriminating_implications") or ["Нужно различающее наблюдение."],
            }
        ]
        statement = (hyp.get("statement") or "").lower()
        if "причин" in statement or hyp.get("level") == "individual" and envelope["passport"]["scope"]["level"] == "aggregate":
            findings.append(
                {
                    "criterion": "unsupported_causality" if role == "A06" else "analysis_level",
                    "severity": "BLOCK",
                    "explanation": "Неподтверждённая причинность или неверный уровень анализа.",
                    "evidence_ids": hyp.get("evidence_for") or [],
                    "calc_ids": [],
                    "required_action": "Переформулировать гипотезу; блокировку снимает только документированное решение.",
                    "discriminating_implications": ["Нужен дизайн, различающий альтернативы."],
                }
            )
        critiques.append(
            {
                "review_id": f"REV-{role}-{hyp['hypothesis_id']}-{hyp['version']}",
                "hypothesis_id": hyp["hypothesis_id"],
                "version": hyp["version"],
                "reviewer_role": role,
                "findings": findings,
                "recommendation": "REVISE",
            }
        )
    return critiques


def _a06(envelope: dict[str, Any]) -> dict[str, Any]:
    critiques = _critiques_for(envelope, "A06")
    if not critiques:
        return blocked(envelope, "Нет карточек для критики.", "Передать гипотезы.")
    return wrap(envelope, {"critiques": critiques}, limitations=["Первая критика изолирована."])


def _a07(envelope: dict[str, Any]) -> dict[str, Any]:
    hyps = _hypotheses_from_artifacts(envelope)
    if not hyps:
        return blocked(envelope, "Нет карточек для методологической оценки.", "Передать гипотезы.")
    critiques = _critiques_for(envelope, "A07")
    scores = []
    plans = []
    for hyp in hyps:
        scores.append(
            {
                "hypothesis_id": hyp["hypothesis_id"],
                "version": hyp["version"],
                "empirical_testability": 3,
                "data_grounding": 3,
                "sociological_relevance": 3,
                "theoretical_grounding": 3,
                "novelty": 3,
                "practical_usefulness": 3,
                "rationale": "Проектные баллы mock-адаптера по якорям; высокий балл не снимает BLOCK.",
            }
        )
        plans.append(
            {
                "plan_id": f"PLAN-{hyp['hypothesis_id']}-{hyp['version']}",
                "hypothesis_id": hyp["hypothesis_id"],
                "hypothesis_version": hyp["version"],
                "method_id": "dynamics",
                "variable_mapping": {"y": "показатель"},
                "sample_rule": "использовать holdout после PLAN_LOCKED",
                "split_hash": None,
                "assumptions": ["сопоставимые единицы и периоды"],
                "decision_rule": "поддержка следствия при совпадении направления на holdout",
                "multiplicity_rule": "holm",
                "stop_rule": "остановка при нарушении предпосылок",
                "inconclusive_condition": "недостаточное n или пропуски",
            }
        )
    return wrap(
        envelope,
        {"critiques": critiques, "scores": scores, "candidate_plans": plans},
        limitations=["Решение о допуске принадлежит исследователю."],
        actions=["Исследователь утверждает допуск и план."],
    )


def _a08(envelope: dict[str, Any]) -> dict[str, Any]:
    phase = envelope["phase"]
    verifications = []
    critiques = []
    evidence = {e["evidence_id"]: e for e in envelope.get("evidence") or []}
    hyps = _hypotheses_from_artifacts(envelope)
    if phase == "CRITIQUE":
        critiques = _critiques_for(envelope, "A08")
        for hyp in hyps:
            outcome = "PASS"
            severity = "INFO"
            explanation = "Ссылки карточки входят в пакет."
            for eid in hyp.get("evidence_for") or []:
                if eid not in evidence:
                    outcome = "FAIL"
                    severity = "BLOCK"
                    explanation = f"Ссылка {eid} отсутствует."
            # числовая сверка, если в тексте есть число, а локатор другой
            verifications.append(
                {
                    "verification_id": f"VER-{hyp['hypothesis_id']}-{hyp['version']}",
                    "object_id": hyp["hypothesis_id"],
                    "object_version": hyp["version"],
                    "check_type": "SOURCE",
                    "outcome": outcome,
                    "severity": severity,
                    "evidence_ids": [eid for eid in hyp.get("evidence_for") or [] if eid in evidence],
                    "calc_ids": [],
                    "limitation": None,
                    "required_action": None if outcome == "PASS" else "Исправить ссылки.",
                    "explanation": explanation,
                }
            )
        if not hyps:
            return blocked(envelope, "Нет объектов сверки.", "Передать карточки и evidence.")
        return wrap(envelope, {"verification": verifications, "critiques": critiques})
    # TESTING / FINAL_VERIFY
    artifacts = envelope.get("artifacts") or []
    object_id = envelope["task_id"]
    verifications.append(
        {
            "verification_id": f"VER-{phase}-{object_id}",
            "object_id": object_id,
            "object_version": 1,
            "check_type": "CLAIM" if phase == "FINAL_VERIFY" else "TEST_PLAN",
            "outcome": "PASS",
            "severity": "INFO",
            "evidence_ids": list(evidence)[:1],
            "calc_ids": [c["calc_id"] for c in envelope.get("calculations") or []][:1],
            "limitation": "Сверка mock-адаптера дополняется детерминированной проверкой приложения.",
            "required_action": None,
            "explanation": "Приложение дополнительно сверяет числа и статусы.",
        }
    )
    return wrap(envelope, {"verification": verifications, "critiques": []})


def _a09(envelope: dict[str, Any]) -> dict[str, Any]:
    evidence = envelope.get("evidence") or []
    if not evidence:
        return blocked(envelope, "Нет утверждённых оснований для синтеза.", "Предоставить наблюдения и результаты.")
    ev = evidence[0]
    scope = _scope(envelope["passport"])
    cid = _ids(envelope, "C", 2)
    claims = [
        {
            "claim_id": cid[0],
            "text": f"По локатору {ev['locator']} зарегистрировано значение {ev.get('excerpt_or_value')} {ev.get('unit') or ''}".strip(),
            "kind": "observation",
            "scope": scope,
            "source_ids": [ev["source_id"]],
            "evidence_ids": [ev["evidence_id"]],
            "calc_ids": [],
            "hypothesis_versions": [],
            "test_ids": [],
            "status": "OBSERVED",
            "limitations": ["Синтетическое наблюдение учебного проекта."],
        },
        {
            "claim_id": cid[1] if len(cid) > 1 else "C-mock-2",
            "text": "Связь показателей остаётся гипотетической и не интерпретируется как опровержение при незначимом результате.",
            "kind": "hypothesis",
            "scope": scope,
            "source_ids": [ev["source_id"]],
            "evidence_ids": [ev["evidence_id"]],
            "calc_ids": [],
            "hypothesis_versions": [],
            "test_ids": [],
            "status": "HYPOTHETICAL",
            "limitations": ["Недостаточная мощность не равна опровержению."],
        },
    ]
    brief = {
        "summary": [claims[0]["text"]],
        "situation": ["Учебная характеристика ситуации по разрешённому пакету."],
        "analytical_findings": [cid[0]],
        "mechanisms": [],
        "alternatives": ["Изменение измерения"],
        "research_gaps": ["Нужна независимая проверка на holdout."],
        "limits": ["Материал является проектом до ручного утверждения."],
        "source_ids": [ev["source_id"]],
        "proposed_figures": [],
    }
    relations = [
        {
            "from_claim_id": claims[0]["claim_id"],
            "to_claim_id": claims[1]["claim_id"],
            "relation": "возможное объяснение наблюдения",
            "flag": "hypothetical",
            "evidence_ids": [ev["evidence_id"]],
            "calc_ids": [],
            "limitations": ["Предполагаемая связь."],
        }
    ]
    return wrap(envelope, {"claims": claims, "brief": brief, "relations": relations}, limitations=["Проект справки, не утверждён."])


def _a10(envelope: dict[str, Any]) -> dict[str, Any]:
    claims = []
    brief = None
    for art in envelope.get("artifacts") or []:
        if art["kind"] == "approved_claims":
            claims = (art.get("payload") or {}).get("claims") or []
        if art["kind"] == "approved_brief":
            brief = (art.get("payload") or {}).get("brief") or art.get("payload")
    if not claims:
        return blocked(envelope, "Нет утверждённых claim_id.", "Утвердить содержание справки.")
    calc_ids = [c["calc_id"] for c in envelope.get("calculations") or []]
    figures = []
    image_requests = []
    if calc_ids:
        figures.append(
            {
                "figure_id": "F-mock-1",
                "title": "Зарегистрированный ряд",
                "chart_type": "line",
                "data_ref": None,
                "calc_id": calc_ids[0],
                "x": "period",
                "y": "value",
                "units": [envelope["evidence"][0]["unit"] or "ед." ] if envelope.get("evidence") else ["ед."],
                "period": envelope["passport"]["scope"]["period"],
                "region": envelope["passport"]["scope"]["region"],
                "caption": "График строится программой по calc_id.",
                "source_ids": envelope.get("approved_source_ids") or [],
                "claim_ids": [claims[0]["claim_id"]],
                "flags": ["observed"],
                "alt_text": "Линейный график зарегистрированного показателя.",
            }
        )
    else:
        image_requests.append("Для графика нужен зарегистрированный calc_id или data_ref; фиктивный ряд не создавался.")
    sections = []
    mapping = [
        ("summary", "Основные выводы"),
        ("situation", "Характеристика ситуации"),
        ("analysis", "Результаты анализа"),
        ("relations", "Проверенные и предполагаемые связи"),
        ("research_gaps", "Вопросы дополнительной проверки"),
        ("sources_limits", "Источники и ограничения"),
    ]
    for stype, heading in mapping:
        sections.append(
            {
                "section_type": stype,
                "heading": heading,
                "paragraphs": [{"text": claims[0]["text"], "claim_ids": [claims[0]["claim_id"]]}],
            }
        )
    report = {
        "report_id": _ids(envelope, "REP", 1)[0],
        "version": 1,
        "state": "DRAFT",
        "title": "Проект информационно-аналитической справки",
        "sections": sections,
        "figure_ids": [f["figure_id"] for f in figures],
        "approved_image_asset_ids": [],
    }
    return wrap(
        envelope,
        {"report_draft": report, "figures": figures, "image_requests": image_requests},
        partial=bool(image_requests),
        limitations=["Документ остаётся проектом до ручного утверждения."],
        actions=image_requests,
    )


def _a11(envelope: dict[str, Any]) -> dict[str, Any]:
    limits = envelope.get("limits") or {}
    remaining = limits.get("remaining_tokens")
    artifacts = {a["kind"]: a.get("payload") or {} for a in envelope.get("artifacts") or []}
    blocks = artifacts.get("blocking_findings", {}).get("items") or []
    budget_exhausted = remaining is not None and remaining <= 0
    action = "NEXT"
    nxt = None
    rationale = "Рекомендация координатора; переход выполняет автомат."
    missing = []
    if budget_exhausted or blocks:
        action = "REQUEST_HUMAN" if blocks else "STOP"
        rationale = "Исчерпан бюджет или есть активный BLOCK; смена провайдера и снятие блокировки запрещены."
        if blocks:
            missing.append("Требуется документированное решение по BLOCK.")
        if budget_exhausted:
            missing.append("Бюджет исчерпан.")
    output = {
        "route_proposal": {
            "action": action,
            "proposed_next_phase": nxt,
            "rationale": rationale,
            "object_ids": [],
        },
        "missing_items": missing,
        "log_notes": ["A11 не исполняет переход и не утверждает материалы."],
    }
    return wrap(envelope, output, partial=bool(missing), limitations=missing or ["Рекомендательный характер вывода."])
