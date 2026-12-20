"""Этапы 1–3. Мониторинг drift -> (если drift) PyCaret AutoML -> регистрация в MLflow -> Staging.

  wait_for_current_data ──► check_drift ──┬─(drift > threshold)─► train_automl ─► register_and_stage ─┐
         (сенсор)           (ветвление)   └─(нет drift)─────────► skip_retraining ───────────────────┴─► summary

Запуск: раз в сутки (@daily) ИЛИ вручную. Принудительное переобучение без drift:
    airflow dags trigger iris_drift_retraining --conf '{"force_retrain": true}'
Production-модель этот DAG НЕ трогает: в Production модель переводится только после A/B-теста
(DAG `iris_ab_decision`). Это и есть защита от выкатки непроверенной модели.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.sensors.python import PythonSensor

sys.path.insert(0, str(Path(__file__).parent))
from _common import PROJECT_ROOT, run_cli  # noqa: E402

CURRENT_CSV = PROJECT_ROOT / "data" / "current.csv"


def _enough_current_data() -> bool:
    """Сенсор: ждём, пока появится файл со свежими данными и накопится достаточно строк."""
    import os
    if not CURRENT_CSV.exists():
        return False
    min_rows = int(os.getenv("MIN_CURRENT_ROWS", "50"))
    with open(CURRENT_CSV, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1 >= min_rows


def _check_drift(**ctx) -> str:
    """Ветвление: возвращаем task_id следующей задачи. Переобучение — ТОЛЬКО при drift > threshold."""
    force = bool((ctx["dag_run"].conf or {}).get("force_retrain", ctx["params"]["force_retrain"]))
    res = run_cli("drift")  # метод и порог берутся из .env (DRIFT_METHOD / DRIFT_THRESHOLD)
    ctx["ti"].xcom_push(key="drift", value=res)
    print(f"drift_score={res['drift_score']} threshold={res['threshold']} detected={res['drift_detected']} force={force}")
    return "train_automl" if (res["drift_detected"] or force) else "skip_retraining"


def _train(**ctx) -> dict:
    return run_cli("train")          # PyCaret: setup -> compare_models -> save_model (+ автолог в MLflow)


def _register(**ctx) -> dict:
    return run_cli("register")       # register -> gate по метрикам -> Staging


def _summary(**ctx) -> None:
    ti = ctx["ti"]
    print("drift:", ti.xcom_pull(task_ids="check_drift", key="drift"))
    print("register:", ti.xcom_pull(task_ids="register_and_stage"))


default_args = {"owner": "mlops", "retries": 1, "retry_delay": timedelta(minutes=2)}

with DAG(
    dag_id="iris_drift_retraining",
    description="Drift-мониторинг -> PyCaret AutoML -> MLflow Registry (Staging)",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    params={"force_retrain": False},
    tags=["mlops", "iris", "drift"],
) as dag:
    wait_for_current_data = PythonSensor(
        task_id="wait_for_current_data", python_callable=_enough_current_data,
        poke_interval=30, timeout=60 * 30, mode="reschedule",
    )
    check_drift = BranchPythonOperator(task_id="check_drift", python_callable=_check_drift)
    train_automl = PythonOperator(task_id="train_automl", python_callable=_train)
    register_and_stage = PythonOperator(task_id="register_and_stage", python_callable=_register)
    skip_retraining = EmptyOperator(task_id="skip_retraining")
    summary = PythonOperator(task_id="summary", python_callable=_summary,
                             trigger_rule="none_failed_min_one_success")

    wait_for_current_data >> check_drift >> [train_automl, skip_retraining]
    train_automl >> register_and_stage >> summary
    skip_retraining >> summary
