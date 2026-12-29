from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from app import __version__
from app.db import Database
from app.hashing import sha256_json, sha256_text
from app.ids import new_id, utcnow

METHODS = {
    "descriptive",
    "dynamics",
    "align_series",
    "pearson",
    "spearman",
    "lag_align",
    "linear_regression",
    "sensitivity",
    "visualize",
    "partial_correlation",
    "pca",
    "cluster",
    "multiplicity_adjust",
    "time_series_diagnostics",
    "media_frequency",
    "annotation_validation",
    "survey_share",
    "survey_balance",
    "survey_index",
    "problem_priority",
    "survey_group_compare",
    "survey_polarization",
    "survey_significance",
    "survey_crosstab",
    "survey_scale_diagnostics",
    "index_analysis",
    "anomaly_detection",
    "regional_positioning",
    "target_attainment",
    "panel_analysis",
    "media_agreement",
    "integration_concordance",
    "media_disproportion",
}

SCRIPT_HASH = sha256_text("mahd.stats.engine.v1")


class StatsEngine:
    def __init__(self, db: Database):
        self.db = db

    def run(
        self,
        *,
        project_id: str,
        run_id: str | None,
        method_id: str,
        frame: pd.DataFrame,
        params: dict[str, Any] | None = None,
        filters: dict[str, Any] | None = None,
        dataset_hash: str,
        partition_used: str,
        exploratory: bool = True,
    ) -> dict[str, Any]:
        if method_id not in METHODS:
            raise ValueError(f"Метод {method_id} не входит в каталог")
        params = params or {}
        filters = filters or {}
        data = frame.copy()
        for key, value in filters.items():
            if key in data.columns:
                data = data[data[key] == value]
        warnings: list[str] = []
        assumptions: list[str] = []
        status = "SUCCEEDED"
        result: dict[str, Any] = {}
        n: int | None = int(len(data))

        try:
            if method_id == "descriptive":
                result, n, warnings, status = self._descriptive(data, params)
            elif method_id == "dynamics":
                result, n, warnings, status = self._dynamics(data, params)
            elif method_id == "align_series":
                result, n, warnings, status = self._align(data, params)
            elif method_id in {"pearson", "spearman"}:
                result, n, warnings, status, assumptions = self._corr(data, params, method_id)
            elif method_id == "lag_align":
                result, n, warnings, status = self._lag(data, params)
            elif method_id == "linear_regression":
                result, n, warnings, status, assumptions = self._ols(data, params)
            elif method_id == "sensitivity":
                result, n, warnings, status = self._sensitivity(data, params)
            elif method_id == "visualize":
                result, n, warnings, status = self._visualize_spec(data, params)
            elif method_id == "partial_correlation":
                result, n, warnings, status, assumptions = self._partial(data, params)
            elif method_id == "pca":
                result, n, warnings, status, assumptions = self._pca(data, params, partition_used)
            elif method_id == "cluster":
                result, n, warnings, status, assumptions = self._cluster(data, params, partition_used)
            elif method_id == "multiplicity_adjust":
                result, n, warnings, status = self._multiplicity(params)
            elif method_id == "time_series_diagnostics":
                result, n, warnings, status = self._ts_diag(data, params)
            elif method_id == "annotation_validation":
                from app.corpus.validate import compare_stage_labels
                from app.stats.validation import classification_metrics

                pairs = params.get("pairs") or []
                construct_fields = (
                    "construct",
                    "construct_a",
                    "construct_b",
                    "truth_construct",
                    "pred_construct",
                    "a03_tone",
                    "stage1_tone",
                    "stage2_tone",
                    "target_tone",
                    "general_sentiment",
                    "a03_rubric",
                    "stage1_rubric",
                )
                uses_constructs = any(
                    key in params or any(isinstance(item, dict) and key in item for item in pairs)
                    for key in construct_fields
                )
                if pairs and uses_constructs:
                    result = compare_stage_labels(
                        pairs,
                        reference_kind=str(params.get("reference_kind") or "llm_reference"),
                    )
                else:
                    y_true = [str(item.get("stage1")) for item in pairs]
                    y_pred = [str(item.get("stage2")) for item in pairs]
                    result = classification_metrics(y_true, y_pred)
                n = len(pairs)
                status = "SUCCEEDED" if pairs else "BLOCKED"
                warnings = [
                    "Сравнение general_sentiment Stage 1 и target_tone Stage 2 выполняется только на валидационной выборке.",
                    "C44: при несовпадении конструктов возможна ложная дисагрегация; "
                    "при наличии полей construct/stage*_tone в params предпочтителен compare_stage_labels.",
                ]
            elif method_id in {
                "survey_share",
                "survey_balance",
                "survey_index",
                "problem_priority",
                "survey_group_compare",
                "survey_polarization",
                "survey_significance",
                "survey_crosstab",
                "survey_scale_diagnostics",
            }:
                from app.stats.survey_methods import run_survey_method

                result, n, warnings, status = run_survey_method(method_id, data, params)
            elif method_id in {
                "index_analysis",
                "anomaly_detection",
                "regional_positioning",
                "target_attainment",
                "panel_analysis",
                "media_agreement",
                "integration_concordance",
                "media_disproportion",
            }:
                from app.stats.extended_methods import run_extended_method

                result, n, warnings, status = run_extended_method(
                    method_id, data, params, partition_used=partition_used
                )
            elif method_id == "media_frequency":
                from app.stats.media_frequency import compute_media_frequency

                result, n, warnings, status = compute_media_frequency(
                    data, params=params, partition_used=partition_used
                )
                assumptions = [
                    "подсчёт публикаций отделён от уникальных сюжетов origin_group",
                    "тональность учитывается только по явному кодированию, без домысливания",
                ]
        except Exception as exc:  # явный отказ, без подмены чисел
            status = "FAILED"
            warnings.append(str(exc))
            result = {}

        if exploratory:
            warnings.append("exploratory")
        payload = {
            "calc_id": new_id("CALC"),
            "dataset_hash": dataset_hash,
            "method_id": method_id,
            "params": params,
            "filters": filters,
            "n": n,
            "assumptions": assumptions,
            "result": result,
            "warnings": warnings,
            "software_version": f"mahd-{__version__}; numpy-{np.__version__}; pandas-{pd.__version__}",
            "script_hash": SCRIPT_HASH,
            "status": status,
        }
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO calculations(
                    calc_id, run_id, project_id, dataset_hash, method_id, params_json, filters_json, n,
                    assumptions_json, result_json, warnings_json, software_version, script_hash, status,
                    partition_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["calc_id"],
                    run_id,
                    project_id,
                    dataset_hash,
                    method_id,
                    json.dumps(params, ensure_ascii=False),
                    json.dumps(filters, ensure_ascii=False),
                    n,
                    json.dumps(assumptions, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    json.dumps(warnings, ensure_ascii=False),
                    payload["software_version"],
                    SCRIPT_HASH,
                    status,
                    partition_used,
                    utcnow(),
                ),
            )
        return payload

    def _series(self, data: pd.DataFrame, column: str) -> pd.Series:
        if column not in data.columns:
            raise ValueError(f"Нет столбца {column}")
        return pd.to_numeric(data[column], errors="coerce")

    def _descriptive(self, data: pd.DataFrame, params: dict[str, Any]):
        col = params.get("column", "value")
        series = self._series(data, col)
        n_valid = int(series.notna().sum())
        warnings = []
        status = "SUCCEEDED"
        if n_valid == 0:
            return {"reason": "нет числовых наблюдений"}, 0, ["недостаточно данных"], "BLOCKED"
        result = {
            "n": n_valid,
            "missing": int(series.isna().sum()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if n_valid > 1 else None,
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
        }
        return result, n_valid, warnings, status

    def _dynamics(self, data: pd.DataFrame, params: dict[str, Any]):
        col = params.get("column", "value")
        time_col = params.get("time", "period_start")
        if time_col not in data.columns:
            raise ValueError("Нет столбца времени")
        work = data[[time_col, col]].copy()
        work[col] = pd.to_numeric(work[col], errors="coerce")
        work = work.dropna().sort_values(time_col)
        if len(work) < 2:
            return {"reason": "недостаточно точек для динамики"}, int(len(work)), ["малый n"], "BLOCKED"
        values = work[col].to_numpy(dtype=float)
        deltas = np.diff(values)
        growth = []
        for prev, cur in zip(values[:-1], values[1:]):
            if prev == 0:
                growth.append(None)
            else:
                growth.append(float((cur - prev) / prev))
        result = {
            "n": int(len(work)),
            "first": float(values[0]),
            "last": float(values[-1]),
            "delta": float(values[-1] - values[0]),
            "growth_rates": growth,
            "periods": [str(x) for x in work[time_col].tolist()],
            "values": [float(x) for x in values],
        }
        return result, int(len(work)), [], "SUCCEEDED"

    def _align(self, data: pd.DataFrame, params: dict[str, Any]):
        left = params.get("left", "value")
        right = params.get("right", "value_b")
        time_col = params.get("time", "period_start")
        if time_col not in data.columns:
            raise ValueError("Нет ключа периода")
        work = data[[time_col, left, right]].copy()
        work[left] = pd.to_numeric(work[left], errors="coerce")
        work[right] = pd.to_numeric(work[right], errors="coerce")
        aligned = work.dropna()
        warnings = []
        if (work[left].isna() | work[right].isna()).any():
            warnings.append("пропуски исключены из попарного согласования, не заполнялись")
        result = {
            "n": int(len(aligned)),
            "periods": [str(x) for x in aligned[time_col].tolist()],
            "left": [float(x) for x in aligned[left].tolist()],
            "right": [float(x) for x in aligned[right].tolist()],
        }
        status = "SUCCEEDED" if len(aligned) else "BLOCKED"
        return result, int(len(aligned)), warnings, status

    def _pair_columns(self, data: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, str, str]:
        xcol = params.get("x", "value")
        ycol = params.get("y", "value_b")
        if xcol in data.columns and ycol in data.columns:
            return data, xcol, ycol
        paired = self._pivot_long_pair(data, params)
        return paired, "value_a", "value_b"

    def _series_label_columns(self, data: pd.DataFrame) -> list[str]:
        return [
            col
            for col in ("indicator_code", "indicator_name", "indicator", "metric", "variable", "dataset_id")
            if col in data.columns
        ]

    def _match_series(self, data: pd.DataFrame, label: str) -> pd.DataFrame:
        mask = pd.Series(False, index=data.index)
        for col in self._series_label_columns(data):
            mask = mask | (data[col].astype(str) == str(label))
        return data[mask]

    def _distinct_series(self, data: pd.DataFrame) -> list[str]:
        labels: list[str] = []
        for col in ("indicator_code", "indicator_name", "indicator", "metric", "variable", "dataset_id"):
            if col not in data.columns:
                continue
            values = [str(v) for v in data[col].dropna().unique() if str(v) not in {"", "None", "nan"}]
            if len(values) >= 2:
                return values
            if len(values) == 1 and values[0] not in labels:
                labels.append(values[0])
        return labels

    def _time_column(self, data: pd.DataFrame, params: dict[str, Any]) -> str:
        for col in (params.get("time"), "period", "period_start", "date"):
            if col and col in data.columns:
                return col
        raise ValueError("Нет столбца периода для сопоставления двух рядов")

    def _pivot_long_pair(self, data: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
        if "value" not in data.columns:
            raise ValueError("Нет столбца value для длинного формата")
        requested = None
        for left_key, right_key in (
            ("indicator_a", "indicator_b"),
            ("variable_a", "variable_b"),
            ("series_a", "series_b"),
        ):
            if params.get(left_key) not in (None, "") and params.get(right_key) not in (None, ""):
                requested = (str(params[left_key]), str(params[right_key]))
                break
        if requested is None:
            labels = self._distinct_series(data)
            if len(labels) != 2:
                raise ValueError(
                    "Для корреляции нужны два ряда: укажите indicator_a/indicator_b "
                    "или передайте ровно два показателя в разрешённой выборке"
                )
            requested = (labels[0], labels[1])
        left = self._match_series(data, requested[0])
        right = self._match_series(data, requested[1])
        if left.empty or right.empty:
            raise ValueError(
                f"Не найдены оба ряда для корреляции: {requested[0]} и {requested[1]}"
            )
        time_col = self._time_column(data, params)
        left_s = (
            left[[time_col, "value"]]
            .assign(value=pd.to_numeric(left["value"], errors="coerce"))
            .dropna()
            .groupby(time_col, as_index=False)["value"]
            .mean()
            .rename(columns={"value": "value_a"})
        )
        right_s = (
            right[[time_col, "value"]]
            .assign(value=pd.to_numeric(right["value"], errors="coerce"))
            .dropna()
            .groupby(time_col, as_index=False)["value"]
            .mean()
            .rename(columns={"value": "value_b"})
        )
        paired = left_s.merge(right_s, on=time_col, how="inner")
        if len(paired) < 3:
            raise ValueError(
                f"Недостаточно пересекающихся периодов для корреляции: {len(paired)} (нужно не меньше 3)"
            )
        return paired

    def _corr(self, data: pd.DataFrame, params: dict[str, Any], method: str):
        data, xcol, ycol = self._pair_columns(data, params)
        x = self._series(data, xcol)
        y = self._series(data, ycol)
        pair = pd.concat([x, y], axis=1).dropna()
        n = int(len(pair))
        assumptions = ["наблюдения попарно полные", "пропуски не импутировались"]
        warnings = []
        if n < 3:
            return {"reason": "малый n", "n": n}, n, ["недостаточный размер выборки"], "BLOCKED", assumptions
        if pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
            return {"reason": "постоянный ряд", "n": n}, n, ["постоянный ряд"], "BLOCKED", assumptions
        if method == "pearson":
            coef, pvalue = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
            assumptions.append("линейность и интервальная шкала для Pearson")
        else:
            coef, pvalue = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            assumptions.append("монотонность для Spearman")
        result = {"coefficient": float(coef), "p_value": float(pvalue), "n": n, "method": method}
        return result, n, warnings, "SUCCEEDED", assumptions

    def _lag(self, data: pd.DataFrame, params: dict[str, Any]):
        lags = params.get("lags") or [1]
        ycol = params.get("y", "value")
        xcol = params.get("x", "value_b")
        time_col = params.get("time", "period_start")
        work = data[[time_col, ycol, xcol]].copy()
        work[ycol] = pd.to_numeric(work[ycol], errors="coerce")
        work[xcol] = pd.to_numeric(work[xcol], errors="coerce")
        work = work.dropna().sort_values(time_col)
        out = []
        for lag in lags:
            shifted = work[xcol].shift(int(lag))
            pair = pd.concat([work[ycol], shifted], axis=1).dropna()
            item = {"lag": int(lag), "n": int(len(pair))}
            if len(pair) >= 3 and pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1:
                coef, pvalue = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
                item.update({"coefficient": float(coef), "p_value": float(pvalue), "status": "SUCCEEDED"})
            else:
                item.update({"status": "BLOCKED", "reason": "недостаточно данных для лага"})
            out.append(item)
        return {"lags": out}, int(len(work)), ["лаги заданы заранее"], "SUCCEEDED"

    def _ols(self, data: pd.DataFrame, params: dict[str, Any]):
        ycol = params.get("y", "value")
        xcols = params.get("x") or ["value_b"]
        cols = [ycol] + list(xcols)
        work = data[cols].apply(pd.to_numeric, errors="coerce").dropna()
        n = int(len(work))
        assumptions = ["линейность", "пропуски исключены"]
        p = len(xcols)
        if n <= p + 1:
            return {"reason": "n <= p+1", "n": n, "predictor_count": p}, n, ["обычная МНК блокируется: n ≤ p+1"], "BLOCKED", assumptions
        y = work[ycol]
        x = sm.add_constant(work[list(xcols)])
        rank = int(np.linalg.matrix_rank(x.to_numpy(dtype=float)))
        if rank < x.shape[1]:
            return {"reason": "неполный ранг", "rank": rank, "predictor_count": p}, n, ["обычная МНК блокируется: неполный ранг"], "BLOCKED", assumptions
        model = sm.OLS(y, x).fit()
        result = {
            "n": n,
            "params": {k: float(v) for k, v in model.params.items()},
            "pvalues": {k: float(v) for k, v in model.pvalues.items()},
            "rsquared": float(model.rsquared),
            "diagnostics": {
                "condition_number": float(np.linalg.cond(x.to_numpy(dtype=float))),
            },
        }
        return result, n, [], "SUCCEEDED", assumptions

    def _sensitivity(self, data: pd.DataFrame, params: dict[str, Any]):
        col = params.get("column", "value")
        series = self._series(data, col).dropna()
        if len(series) < 3:
            return {"reason": "малый n"}, int(len(series)), ["недостаточно данных"], "BLOCKED"
        base = float(series.mean())
        leave_one = []
        for idx in series.index:
            leave_one.append(float(series.drop(idx).mean()))
        result = {
            "base_mean": base,
            "leave_one_means": leave_one,
            "min_leave_one": min(leave_one),
            "max_leave_one": max(leave_one),
            "n": int(len(series)),
        }
        return result, int(len(series)), [], "SUCCEEDED"

    def _visualize_spec(self, data: pd.DataFrame, params: dict[str, Any]):
        col = params.get("column", "value")
        time_col = params.get("time", "period_start")
        work = data.copy()
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        rows = work.head(500).to_dict(orient="records")
        return {"rows": rows, "x": time_col, "y": col, "n": int(len(work))}, int(len(work)), [], "SUCCEEDED"

    def _partial(self, data: pd.DataFrame, params: dict[str, Any]):
        xcol = params.get("x", "value")
        ycol = params.get("y", "value_b")
        controls = params.get("controls") or []
        cols = [xcol, ycol] + list(controls)
        work = data[cols].apply(pd.to_numeric, errors="coerce").dropna()
        n = int(len(work))
        assumptions = ["линейный контроль", "пропуски исключены"]
        if n < len(controls) + 3:
            return {"reason": "малый n"}, n, ["недостаточный размер выборки"], "BLOCKED", assumptions
        if not controls:
            coef, pvalue = stats.pearsonr(work[xcol], work[ycol])
            return {"coefficient": float(coef), "p_value": float(pvalue), "n": n, "controls": []}, n, [], "SUCCEEDED", assumptions
        # residualize x and y on controls
        c = sm.add_constant(work[controls])
        rx = sm.OLS(work[xcol], c).fit().resid
        ry = sm.OLS(work[ycol], c).fit().resid
        coef, pvalue = stats.pearsonr(rx, ry)
        return {"coefficient": float(coef), "p_value": float(pvalue), "n": n, "controls": list(controls)}, n, [], "SUCCEEDED", assumptions

    def _pca(self, data: pd.DataFrame, params: dict[str, Any], partition_used: str):
        if partition_used == "holdout":
            return {"reason": "PCA на holdout запрещён"}, 0, ["обучение преобразования только на exploratory"], "BLOCKED", ["no_holdout_fit"]
        cols = params.get("columns") or [c for c in data.columns if c not in {"period", "period_start", "region"}]
        work = data[cols].apply(pd.to_numeric, errors="coerce").dropna()
        n = int(len(work))
        if n < 3 or work.shape[1] < 2:
            return {"reason": "недостаточно данных"}, n, ["короткий ряд"], "BLOCKED", ["exploratory"]
        scaled = (work - work.mean()) / work.std(ddof=0).replace(0, np.nan)
        scaled = scaled.dropna(axis=1)
        _, s, vt = np.linalg.svd(scaled.to_numpy(dtype=float), full_matrices=False)
        k = int(params.get("n_components") or 1)
        explained = (s ** 2) / max((s ** 2).sum(), 1e-12)
        result = {"n": n, "n_components": k, "explained_variance_ratio": [float(x) for x in explained[:k]], "fit_partition": partition_used}
        return result, n, ["exploratory", "короткий ряд: устойчивость ограничена"], "SUCCEEDED", ["стандартизация на разведочной части"]

    def _cluster(self, data: pd.DataFrame, params: dict[str, Any], partition_used: str):
        if partition_used == "holdout":
            return {"reason": "кластеризация на holdout запрещена"}, 0, ["обучение только на exploratory"], "BLOCKED", ["no_holdout_fit"]
        col = params.get("column", "value")
        series = self._series(data, col).dropna()
        n = int(len(series))
        if n < 4:
            return {"reason": "малый n"}, n, ["недостаточно данных"], "BLOCKED", ["exploratory"]
        k = int(params.get("k") or 2)
        values = series.to_numpy(dtype=float)
        # deterministic 1D split by quantiles, no holdout fit
        cuts = np.quantile(values, np.linspace(0, 1, k + 1)[1:-1]) if k > 1 else []
        labels = np.digitize(values, cuts).tolist()
        return {"n": n, "k": k, "labels": labels, "fit_partition": partition_used}, n, ["exploratory"], "SUCCEEDED", ["разведочная кластеризация"]

    def _multiplicity(self, params: dict[str, Any]):
        pvalues = [float(p) for p in params.get("p_values") or []]
        raw_method = params.get("method") or "holm"
        method = normalize_multiplicity_method(raw_method)
        if not pvalues:
            return {"reason": "нет p-значений"}, 0, ["корректировка не выполнена"], "BLOCKED"
        if method == "holm":
            adjusted = holm_adjust(pvalues)
        elif method == "bh":
            adjusted = bh_adjust(pvalues)
        else:
            return {"reason": "неизвестный метод", "method": raw_method}, len(pvalues), ["допустимы holm/bh"], "BLOCKED"
        return {"method": method, "raw": pvalues, "adjusted": adjusted, "n": len(pvalues)}, len(pvalues), [], "SUCCEEDED"

    def _ts_diag(self, data: pd.DataFrame, params: dict[str, Any]):
        col = params.get("column", "value")
        series = self._series(data, col).dropna()
        n = int(len(series))
        if n < 4:
            return {"reason": "малый n", "n": n}, n, ["недостаточно данных"], "BLOCKED"
        values = series.to_numpy(dtype=float)
        lag1 = float(np.corrcoef(values[1:], values[:-1])[0, 1]) if n > 2 else None
        trend = float(np.polyfit(np.arange(n), values, 1)[0])
        return {"n": n, "lag1_autocorr": lag1, "trend_slope": trend, "note": "диагностика без причинной интерпретации"}, n, ["exploratory"], "SUCCEEDED"


def normalize_multiplicity_method(method: Any) -> str | None:
    key = str(method).strip().lower().replace("-", "_")
    if key in {"holm"}:
        return "holm"
    if key in {"bh", "benjamini_hochberg"}:
        return "bh"
    return None


def bh_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = [0.0] * m
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        # reverse rank from largest
        i = m - rank + 1
        value = min(prev, pvalues[idx] * m / i)
        adjusted[idx] = float(min(1.0, value))
        prev = adjusted[idx]
    return adjusted


_bh_adjust = bh_adjust  # совместимость


def holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order, start=1):
        value = min(1.0, (m - rank + 1) * pvalues[idx])
        running = max(running, value)
        adjusted[idx] = running
    # Holm is stepwise; enforce monotonicity in ordered space already handled by running max
    return adjusted
