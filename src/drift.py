"""Мониторинг data drift: PSI (основной), KS-тест, сдвиг среднего/медианы.

Модуль намеренно НЕ импортирует pycaret/mlflow: он должен работать в лёгком окружении Airflow.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Интервалы строим по КВАНТИЛЯМ reference — тогда в каждом
    интервале ~равная доля эталона, и метрика устойчива к выбросам.
    Шкала: <0.1 нет drift, 0.1–0.2 умеренный, >0.2 значимый."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(reference, edges)[0] / len(reference)
    cur_p = np.histogram(current, edges)[0] / len(current)
    ref_p, cur_p = np.clip(ref_p, EPS, None), np.clip(cur_p, EPS, None)  # защита от log(0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def run_drift_check(threshold: float | None = None, method: str | None = None,
                    reference_path=None, current_path=None, write_report: bool = True) -> dict:
    threshold = C.DRIFT_THRESHOLD if threshold is None else threshold
    method = method or C.DRIFT_METHOD
    ref = pd.read_csv(reference_path or C.REFERENCE_CSV)
    cur = pd.read_csv(current_path or C.CURRENT_CSV)

    per_feature = {}
    for f in C.FEATURES:
        r, c = ref[f].to_numpy(float), cur[f].to_numpy(float)
        ks_stat, ks_p = stats.ks_2samp(r, c)
        std = r.std(ddof=1) or 1.0
        per_feature[f] = {
            "psi": round(psi(r, c), 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_p),
            "mean_ref": round(float(r.mean()), 3), "mean_cur": round(float(c.mean()), 3),
            "median_ref": round(float(np.median(r)), 3), "median_cur": round(float(np.median(c)), 3),
            "mean_shift_std": round(float(abs(c.mean() - r.mean()) / std), 3),
        }

    if method == "psi":
        score = max(v["psi"] for v in per_feature.values())
        detected = score > threshold
    elif method == "ks":
        score = min(v["ks_pvalue"] for v in per_feature.values())   # «худший» признак
        detected = score < C.KS_ALPHA
    elif method == "mean_shift":
        score = max(v["mean_shift_std"] for v in per_feature.values())
        detected = score > C.MEAN_SHIFT_THRESHOLD
    else:
        raise ValueError(f"unknown drift method: {method}")

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": method, "threshold": threshold,
        "drift_score": round(float(score), 4), "drift_detected": bool(detected),
        "drifted_features": [f for f, v in per_feature.items() if v["psi"] > C.DRIFT_THRESHOLD],
        "n_reference": len(ref), "n_current": len(cur), "features": per_feature,
    }
    if write_report:
        (C.REPORTS_DIR / "drift_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        row = pd.DataFrame([{k: report[k] for k in
                             ("timestamp", "method", "threshold", "drift_score", "drift_detected")}])
        row.to_csv(C.DRIFT_HISTORY, mode="a", header=not C.DRIFT_HISTORY.exists(), index=False)
    return report
