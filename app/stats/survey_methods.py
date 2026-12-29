from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

NON_SUBSTANTIVE_CODES = {97, 98, 99}


def _share(part: float, total: float) -> float | None:
    if total <= 0:
        return None
    return round(100.0 * part / total, 6)


def _as_int_code(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _column(data: pd.DataFrame, name: str, fallbacks: tuple[str, ...]) -> str | None:
    if name in data.columns:
        return name
    for col in fallbacks:
        if col in data.columns:
            return col
    return None


def _filter_frame(data: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    work = data.copy()
    qid = params.get("question_id")
    if qid is not None and "question_id" in work.columns:
        work = work[work["question_id"].astype(str) == str(qid)]
    period = params.get("period")
    if period is not None:
        for col in ("period", "period_start"):
            if col in work.columns:
                work = work[work[col].astype(str) == str(period)]
                break
    return work


def _substantive_rows(data: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    work = _filter_frame(data, params)
    if work.empty:
        return work, ["нет строк после фильтров"]
    code_col = _column(work, str(params.get("code_col") or "code"), ("code",))
    share_col = _column(work, str(params.get("share_col") or "share"), ("share",))
    if code_col:
        codes = work[code_col].map(_as_int_code)
        substantive = ~codes.isin(NON_SUBSTANTIVE_CODES) & codes.notna()
        dropped = int((~substantive).sum())
        if dropped:
            warnings.append(f"исключено не-содержательных кодов 97–99: {dropped}")
        work = work.loc[substantive].copy()
        work["_code_int"] = codes.loc[substantive]
    elif share_col is None and "value" not in work.columns:
        warnings.append("нет столбца code/value/share для базы")
        return pd.DataFrame(), warnings
    return work, warnings


def _weights(work: pd.DataFrame, params: dict[str, Any]) -> np.ndarray:
    wcol = params.get("weight_col") or params.get("weight")
    if wcol and str(wcol) in work.columns:
        w = pd.to_numeric(work[str(wcol)], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if w.sum() > 0:
            return w
    return np.ones(len(work), dtype=float)


def survey_share(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    work, warnings = _substantive_rows(frame, params)
    if work.empty:
        return {"reason": "нет содержательных наблюдений"}, 0, warnings + ["недостаточно данных"], "BLOCKED"
    target = params.get("target_code")
    if target is None and params.get("target_share") is None:
        return {"reason": "не задан target_code"}, 0, warnings + ["укажите target_code"], "NO_TARGET"
    w = _weights(work, params)
    base = float(w.sum())
    code_col = "_code_int" if "_code_int" in work.columns else None
    if params.get("target_share") is not None and "share" in work.columns:
        shares = pd.to_numeric(work["share"], errors="coerce")
        if shares.notna().any():
            val = float(shares.dropna().iloc[0])
            return {
                "share_pct": val,
                "base_n": int(len(work)),
                "weighted_base": base,
                "target_code": target,
            }, int(len(work)), warnings, "SUCCEEDED"
    if code_col:
        target_int = _as_int_code(target)
        mask = work[code_col] == target_int if target_int is not None else pd.Series(False, index=work.index)
        hit = float(w[mask.to_numpy()].sum()) if mask.any() else 0.0
        share = _share(hit, base)
        if share is None:
            return {"reason": "нулевая база", "missing_vs_zero": "base_empty"}, 0, warnings, "BLOCKED"
        status = "SUCCEEDED" if hit > 0 or target_int == 0 else "NO_TARGET"
        if hit == 0 and target_int not in (0, None):
            warnings.append("код не встретился в содержательной базе (0 доля, не пропуск)")
        return {
            "share_pct": share if share is not None else 0.0,
            "count_weighted": hit,
            "base_weighted": base,
            "target_code": target_int,
        }, int(len(work)), warnings, status
    return {"reason": "нет кодируемого столбца"}, 0, warnings, "BLOCKED"


def survey_balance(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    pos = {int(x) for x in (params.get("positive_codes") or [1, 2])}
    neg = {int(x) for x in (params.get("negative_codes") or [4, 5])}
    work, warnings = _substantive_rows(frame, params)
    if work.empty or "_code_int" not in work.columns:
        return {"reason": "нет кодов"}, 0, warnings, "BLOCKED"
    w = _weights(work, params)
    codes = work["_code_int"].to_numpy()
    pos_w = float(w[np.isin(codes, list(pos))].sum())
    neg_w = float(w[np.isin(codes, list(neg))].sum())
    base = pos_w + neg_w
    if base <= 0:
        return {"reason": "нет наблюдений в полюсах"}, int(len(work)), warnings, "BLOCKED"
    balance = (pos_w - neg_w) / base
    return {
        "positive_share_pct": _share(pos_w, base),
        "negative_share_pct": _share(neg_w, base),
        "balance_index": round(float(balance), 6),
        "base_weighted": base,
    }, int(len(work)), warnings, "SUCCEEDED"


def survey_index(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    mapping = params.get("code_scores") or params.get("scores") or {}
    if not mapping:
        return {"reason": "нет code_scores"}, 0, ["укажите веса кодов"], "BLOCKED"
    work, warnings = _substantive_rows(frame, params)
    if work.empty or "_code_int" not in work.columns:
        return {"reason": "нет данных"}, 0, warnings, "BLOCKED"
    w = _weights(work, params)
    scores = np.array([float(mapping.get(int(c), mapping.get(str(c), np.nan))) for c in work["_code_int"]], dtype=float)
    valid = ~np.isnan(scores)
    if not valid.any():
        return {"reason": "нет сопоставленных кодов"}, int(len(work)), warnings, "BLOCKED"
    num = float(np.sum(scores[valid] * w[valid]))
    den = float(np.sum(w[valid]))
    return {
        "index_mean": round(num / den, 6) if den > 0 else None,
        "n_scored": int(valid.sum()),
        "base_weighted": den,
    }, int(len(work)), warnings, "SUCCEEDED"


def problem_priority(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    work, warnings = _substantive_rows(frame, params)
    if work.empty:
        return {"reason": "нет данных"}, 0, warnings, "BLOCKED"
    label_col = _column(work, str(params.get("label_col") or "code"), ("code", "question_id", "group"))
    value_col = _column(work, "value", ("value", "share"))
    if not label_col or not value_col:
        return {"reason": "нет label/value"}, 0, warnings, "BLOCKED"
    work = work.copy()
    work["_v"] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=["_v"])
    if work.empty:
        return {"reason": "нет числовых значений"}, 0, warnings, "BLOCKED"
    ranked = (
        work.groupby(label_col, dropna=False)["_v"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"_v": "score"})
    )
    items = [
        {"label": str(row[label_col]), "score": float(row["score"]), "rank": idx + 1}
        for idx, row in ranked.iterrows()
    ]
    return {"items": items, "n_rows": int(len(work))}, int(len(work)), warnings, "SUCCEEDED"


def survey_group_compare(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    group_col = _column(frame, str(params.get("group_col") or "group"), ("group", "region"))
    value_col = _column(frame, "value", ("value", "share"))
    if not group_col or not value_col:
        return {"reason": "нет group/value"}, 0, ["нужны столбцы group и value"], "BLOCKED"
    work, warnings = _substantive_rows(frame, params)
    work["value_num"] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=["value_num"])
    groups = [g for g in work[group_col].dropna().unique()]
    if len(groups) < 2:
        return {"reason": "одна группа", "groups": [str(g) for g in groups]}, int(len(work)), warnings, "BLOCKED"
    samples = [work.loc[work[group_col] == g, "value_num"].to_numpy(dtype=float) for g in groups]
    if all(len(s) >= 2 for s in samples):
        stat, pvalue = stats.f_oneway(*samples)
        method = "anova"
    else:
        stat, pvalue = stats.mannwhitneyu(samples[0], samples[1], alternative="two-sided")
        method = "mannwhitneyu"
    return {
        "method": method,
        "statistic": float(stat),
        "p_value": float(pvalue),
        "groups": [str(g) for g in groups],
        "group_ns": [int(len(s)) for s in samples],
    }, int(len(work)), warnings, "SUCCEEDED"


def survey_polarization(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    low = {int(x) for x in (params.get("low_codes") or [1, 2])}
    high = {int(x) for x in (params.get("high_codes") or [4, 5])}
    work, warnings = _substantive_rows(frame, params)
    if work.empty or "_code_int" not in work.columns:
        return {"reason": "нет кодов"}, 0, warnings, "BLOCKED"
    w = _weights(work, params)
    codes = work["_code_int"].to_numpy()
    low_w = float(w[np.isin(codes, list(low))].sum())
    high_w = float(w[np.isin(codes, list(high))].sum())
    base = float(w.sum())
    if base <= 0:
        return {"reason": "нулевая база"}, 0, warnings, "BLOCKED"
    extremity = (low_w + high_w) / base
    return {
        "low_share_pct": _share(low_w, base),
        "high_share_pct": _share(high_w, base),
        "extremity_index": round(float(extremity), 6),
        "base_weighted": base,
    }, int(len(work)), warnings, "SUCCEEDED"


def survey_significance(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    group_col = _column(frame, str(params.get("group_col") or "group"), ("group",))
    code_col = _column(frame, "code", ("code",))
    if not group_col or not code_col:
        return {"reason": "нужны group и code"}, 0, ["нет столбцов для теста"], "BLOCKED"
    work, warnings = _substantive_rows(frame, params)
    if "_code_int" in work.columns:
        work["cell_code"] = work["_code_int"].astype(str)
    else:
        work["cell_code"] = work[code_col].astype(str)
    sub = work[[group_col, "cell_code"]].dropna()
    if sub[group_col].nunique() < 2:
        return {"reason": "одна группа"}, int(len(sub)), warnings, "BLOCKED"
    contingency = pd.crosstab(sub[group_col], sub["cell_code"])
    if contingency.size < 2:
        return {"reason": "вырожденная таблица"}, int(len(sub)), warnings, "BLOCKED"
    chi2, pvalue, dof, _ = stats.chi2_contingency(contingency.to_numpy())
    return {
        "test": "chi2",
        "chi2": float(chi2),
        "p_value": float(pvalue),
        "dof": int(dof),
        "n": int(contingency.to_numpy().sum()),
    }, int(len(sub)), warnings, "SUCCEEDED"


def survey_crosstab(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    row_col = _column(frame, str(params.get("row_col") or "group"), ("group", "question_id"))
    col_col = _column(frame, str(params.get("col_col") or "code"), ("code", "period"))
    if not row_col or not col_col:
        return {"reason": "нужны row_col и col_col"}, 0, ["не заданы оси"], "BLOCKED"
    work, warnings = _substantive_rows(frame, params)
    if work.empty:
        return {"reason": "нет данных"}, 0, warnings, "BLOCKED"
    table = pd.crosstab(work[row_col], work[col_col if col_col in work.columns else "_code_int"])
    return {
        "rows": [str(x) for x in table.index.tolist()],
        "columns": [str(x) for x in table.columns.tolist()],
        "counts": table.astype(int).values.tolist(),
        "n": int(table.to_numpy().sum()),
    }, int(len(work)), warnings, "SUCCEEDED"


def survey_scale_diagnostics(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    work, warnings = _substantive_rows(frame, params)
    value_col = _column(work, "value", ("value", "share"))
    if not value_col:
        if "_code_int" in work.columns:
            work = work.copy()
            work["value"] = work["_code_int"].astype(float)
            value_col = "value"
        else:
            return {"reason": "нет шкального столбца"}, 0, warnings, "BLOCKED"
    if work.empty:
        return {"reason": "нет данных"}, 0, warnings, "BLOCKED"
    series = pd.to_numeric(work[value_col], errors="coerce").dropna()
    n = int(len(series))
    if n < 2:
        return {"reason": "малый n", "n": n}, n, warnings, "BLOCKED"
    return {
        "n": n,
        "mean": float(series.mean()),
        "std": float(series.std(ddof=1)) if n > 1 else None,
        "min": float(series.min()),
        "max": float(series.max()),
        "missing_excluded": int(len(work) - n),
    }, n, warnings + ["диагностика агрегата, не психометрика на микроданных"], "SUCCEEDED"


SURVEY_DISPATCH = {
    "survey_share": survey_share,
    "survey_balance": survey_balance,
    "survey_index": survey_index,
    "problem_priority": problem_priority,
    "survey_group_compare": survey_group_compare,
    "survey_polarization": survey_polarization,
    "survey_significance": survey_significance,
    "survey_crosstab": survey_crosstab,
    "survey_scale_diagnostics": survey_scale_diagnostics,
}


def run_survey_method(method_id: str, frame: pd.DataFrame, params: dict[str, Any] | None) -> tuple[dict[str, Any], int, list[str], str]:
    fn = SURVEY_DISPATCH.get(method_id)
    if not fn:
        raise ValueError(f"неизвестный survey method {method_id}")
    return fn(frame, params)