from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.stats.media_frequency import apply_coding, isolate_partition
from app.stats.survey_methods import _column, _filter_frame, _share


def _distinct_periods(data: pd.DataFrame) -> list[str]:
    for col in ("period", "period_start", "date"):
        if col in data.columns:
            vals = sorted({str(v) for v in data[col].dropna().unique() if str(v) not in {"", "nan", "None"}})
            if vals:
                return vals
    return []


def _distinct_regions(data: pd.DataFrame) -> list[str]:
    if "region" not in data.columns:
        return []
    return sorted({str(v) for v in data["region"].dropna().unique() if str(v) not in {"", "nan", "None"}})


def index_analysis(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    cols = params.get("columns") or [c for c in frame.columns if c not in {"period", "period_start", "region", "group", "code", "question_id"}]
    numeric = frame[cols].apply(pd.to_numeric, errors="coerce")
    row_ok = numeric.notna().all(axis=1)
    work = numeric.loc[row_ok]
    if len(work) < 1:
        return {"reason": "нет полных строк"}, 0, ["пропуски в индексовых столбцах"], "BLOCKED"
    if params.get("method") == "sum":
        index = work.sum(axis=1)
    else:
        index = work.mean(axis=1)
    return {
        "index_values": [float(x) for x in index.tolist()],
        "n": int(len(work)),
        "columns": list(work.columns),
        "mean_index": float(index.mean()),
    }, int(len(work)), [], "SUCCEEDED"


def anomaly_detection(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    col = _column(frame, str(params.get("column") or "value"), ("value", "share"))
    if not col:
        return {"reason": "нет value"}, 0, ["укажите столбец"], "BLOCKED"
    series = pd.to_numeric(frame[col], errors="coerce").dropna()
    n = int(len(series))
    if n < 4:
        return {"reason": "малый n", "n": n}, n, ["нужно ≥4 наблюдений"], "BLOCKED"
    method = str(params.get("method") or "iqr").lower()
    values = series.to_numpy(dtype=float)
    flags: np.ndarray
    if method == "mad":
        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med))) or 1e-12
        threshold = float(params.get("mad_k") or 3.5)
        flags = np.abs(values - med) > threshold * mad
        detail = {"median": med, "mad": mad, "threshold": threshold}
    else:
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        k = float(params.get("iqr_k") or 1.5)
        low, high = q1 - k * iqr, q3 + k * iqr
        flags = (values < low) | (values > high)
        detail = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "low": float(low), "high": float(high)}
    idxs = np.where(flags)[0].tolist()
    return {
        "method": method,
        "n": n,
        "anomaly_count": int(flags.sum()),
        "anomaly_indices": idxs,
        "anomaly_values": [float(values[i]) for i in idxs],
        **detail,
    }, n, [], "SUCCEEDED"


def regional_positioning(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    regions = _distinct_regions(frame)
    if len(regions) < 2:
        warnings = ["один регион: только описательная позиция недоступна для сравнения"]
        col = _column(frame, "value", ("value", "share"))
        if not col:
            return {"reason": "один регион", "regions": regions}, int(len(frame)), warnings, "BLOCKED"
        val = pd.to_numeric(frame[col], errors="coerce").dropna()
        if val.empty:
            return {"reason": "нет значений"}, 0, warnings, "BLOCKED"
        return {
            "mode": "descriptive_single_region",
            "region": regions[0] if regions else None,
            "value": float(val.mean()),
        }, int(len(val)), warnings, "SUCCEEDED"
    col = _column(frame, "value", ("value", "share"))
    if not col or "region" not in frame.columns:
        return {"reason": "нужны region и value"}, 0, ["нет столбцов"], "BLOCKED"
    work = frame.groupby("region", dropna=False)[col].apply(lambda s: pd.to_numeric(s, errors="coerce").mean()).sort_values(ascending=False)
    ranking = [{"region": str(k), "mean_value": float(v), "rank": i + 1} for i, (k, v) in enumerate(work.items())]
    return {"ranking": ranking, "n_regions": len(regions)}, int(len(frame)), [], "SUCCEEDED"


def target_attainment(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    target = params.get("approved_target")
    if target is None:
        target = params.get("target")
    if target is None:
        return {"reason": "нет утверждённой цели"}, 0, ["укажите approved_target в params"], "NO_TARGET"
    col = _column(frame, "value", ("value", "share"))
    if not col:
        return {"reason": "нет факта"}, 0, ["нет value"], "BLOCKED"
    series = pd.to_numeric(frame[col], errors="coerce").dropna()
    if series.empty:
        return {"reason": "нет наблюдений"}, 0, ["все значения пропущены"], "BLOCKED"
    actual = float(series.mean())
    target_f = float(target)
    gap = actual - target_f
    return {
        "actual": actual,
        "target": target_f,
        "gap": round(gap, 6),
        "attained": actual >= target_f if params.get("direction", "gte") == "gte" else actual <= target_f,
        "n": int(len(series)),
    }, int(len(series)), [], "SUCCEEDED"


def panel_analysis(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    regions = _distinct_regions(frame)
    periods = _distinct_periods(frame)
    warnings: list[str] = []
    if len(regions) < 2 or len(periods) < 2:
        return {
            "reason": "панель требует ≥2 региона и ≥2 периода",
            "regions": regions,
            "periods": periods,
        }, int(len(frame)), warnings, "BLOCKED"
    col = _column(frame, "value", ("value", "share"))
    if not col:
        return {"reason": "нет value"}, 0, warnings, "BLOCKED"
    work = frame.copy()
    work["_v"] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["_v"])
    period_col = next((c for c in ("period", "period_start") if c in work.columns), None)
    region_col = "region" if "region" in work.columns else None
    by_period = {}
    if period_col and len(periods) >= 2:
        by_period = work.groupby(period_col)["_v"].agg(["mean", "count"]).to_dict(orient="index")
    by_region = {}
    if region_col and len(regions) >= 2:
        by_region = work.groupby(region_col)["_v"].agg(["mean", "count"]).to_dict(orient="index")
    return {
        "by_period": {str(k): {"mean": float(v["mean"]), "n": int(v["count"])} for k, v in by_period.items()},
        "by_region": {str(k): {"mean": float(v["mean"]), "n": int(v["count"])} for k, v in by_region.items()},
        "n_rows": int(len(work)),
    }, int(len(work)), warnings, "SUCCEEDED"


def media_agreement(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    left = str(params.get("left") or params.get("series_a") or "tone")
    right = str(params.get("right") or params.get("series_b") or "general_sentiment")
    work = frame.copy()
    if left not in work.columns or right not in work.columns:
        return {"reason": "нет столбцов для согласия", "left": left, "right": right}, 0, ["уточните left/right"], "BLOCKED"
    sub = work[[left, right]].dropna()
    if sub.empty:
        return {"reason": "нет пар"}, 0, ["все пары пропущены"], "BLOCKED"
    agree = (sub[left].astype(str) == sub[right].astype(str)).sum()
    n = int(len(sub))
    return {
        "left": left,
        "right": right,
        "agreement_count": int(agree),
        "agreement_pct": _share(float(agree), float(n)),
        "n": n,
    }, n, ["согласие номинальное, без inference"], "SUCCEEDED"


def integration_concordance(frame: pd.DataFrame, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    survey_col = str(params.get("survey_column") or "survey_value")
    media_col = str(params.get("media_column") or "media_value")
    time_col = _column(frame, str(params.get("time") or "period"), ("period", "period_start"))
    if not time_col or survey_col not in frame.columns or media_col not in frame.columns:
        return {"reason": "нужны period, survey_column, media_column"}, 0, ["нет рядов"], "BLOCKED"
    work = frame[[time_col, survey_col, media_col]].copy()
    work[survey_col] = pd.to_numeric(work[survey_col], errors="coerce")
    work[media_col] = pd.to_numeric(work[media_col], errors="coerce")
    pair = work.dropna()
    n = int(len(pair))
    if n < 3:
        return {"reason": "малый n", "n": n}, n, ["нужно ≥3 периодов"], "BLOCKED"
    coef, pvalue = stats.pearsonr(pair[survey_col], pair[media_col])
    return {
        "pearson_r": float(coef),
        "p_value": float(pvalue),
        "n_periods": n,
        "periods": [str(x) for x in pair[time_col].tolist()],
    }, n, ["конкорданс описательный"], "SUCCEEDED"


def media_disproportion(
    frame: pd.DataFrame,
    params: dict[str, Any] | None = None,
    *,
    partition_used: str = "exploratory",
) -> tuple[dict[str, Any], int, list[str], str]:
    params = params or {}
    warnings = [
        "диспропорция сравнивает доли медиа и опроса на агрегатах; не смешивайте конструкты",
    ]
    survey_share = params.get("survey_share_pct")
    if survey_share is None and "share" in frame.columns and "source_kind" in frame.columns:
        sur = frame[frame["source_kind"].astype(str) == "survey"]
        if not sur.empty:
            survey_share = float(pd.to_numeric(sur["share"], errors="coerce").dropna().iloc[0])
    media_data = isolate_partition(_filter_frame(frame, params), partition_used)
    media_data = apply_coding(media_data, params.get("coding") or [])
    if "tone" in media_data.columns:
        pos = (media_data["tone"].astype(str).str.upper() == "POSITIVE").sum()
        total = len(media_data)
        media_share = _share(float(pos), float(total)) if total else None
    else:
        media_share = params.get("media_share_pct")
    if survey_share is None or media_share is None:
        return {
            "reason": "нет обеих долей",
            "survey_share_pct": survey_share,
            "media_share_pct": media_share,
        }, int(len(frame)), warnings, "BLOCKED"
    gap = float(media_share) - float(survey_share)
    return {
        "survey_share_pct": float(survey_share),
        "media_share_pct": float(media_share),
        "gap_pct_points": round(gap, 6),
        "n_rows": int(len(frame)),
    }, int(len(frame)), warnings, "SUCCEEDED"


EXTENDED_DISPATCH = {
    "index_analysis": index_analysis,
    "anomaly_detection": anomaly_detection,
    "regional_positioning": regional_positioning,
    "target_attainment": target_attainment,
    "panel_analysis": panel_analysis,
    "media_agreement": media_agreement,
    "integration_concordance": integration_concordance,
    "media_disproportion": media_disproportion,
}


def run_extended_method(
    method_id: str,
    frame: pd.DataFrame,
    params: dict[str, Any] | None,
    *,
    partition_used: str = "exploratory",
) -> tuple[dict[str, Any], int, list[str], str]:
    fn = EXTENDED_DISPATCH.get(method_id)
    if not fn:
        raise ValueError(f"неизвестный extended method {method_id}")
    if method_id == "media_disproportion":
        return fn(frame, params, partition_used=partition_used)
    return fn(frame, params)