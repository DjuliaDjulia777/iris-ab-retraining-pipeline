"""Этап 5. Решение по итогам A/B-теста: анализ логов -> PROMOTE / REJECT / продолжить тест.

  analyze_ab ─► decide ─┬─ PROMOTE ─► promote_to_production ─► reload_router
                        ├─ REJECT ──► reject_staging
                        └─ иначе ───► extend_test

Запускается вручную после окончания тестового периода: `airflow dags trigger iris_ab_decision`.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

sys.path.insert(0, str(Path(__file__).parent))
from _common import run_cli  # noqa: E402


def _analyze(**ctx) -> dict:
    return run_cli("analyze")


def _decide(**ctx) -> str:
    d = ctx["ti"].xcom_pull(task_ids="analyze_ab")["decision"]
    return {"PROMOTE": "promote_to_production", "REJECT": "reject_staging"}.get(d, "extend_test")


def _promote(**ctx) -> dict:
    return run_cli("promote")        # Staging -> Production, старая Production -> Archived, эталон drift обновлён


def _reject(**ctx) -> dict:
    return run_cli("reject")


def _reload_router(**ctx) -> None:
    """Best-effort: просим Flask перечитать модели. Если роутер не запущен — не валим DAG."""
    import urllib.request
    host, port = os.getenv("FLASK_HOST", "127.0.0.1"), os.getenv("FLASK_PORT", "5000")
    req = urllib.request.Request(f"http://{host}:{port}/admin/reload", method="POST",
                                 headers={"X-Admin-Token": os.getenv("ADMIN_TOKEN", "")})
    try:
        print(urllib.request.urlopen(req, timeout=10).read().decode())
    except Exception as e:  # noqa: BLE001
        print(f"router reload skipped: {e}")


with DAG(
    dag_id="iris_ab_decision",
    description="Анализ A/B и перевод Staging -> Production",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "iris", "ab-test"],
) as dag:
    analyze_ab = PythonOperator(task_id="analyze_ab", python_callable=_analyze)
    decide = BranchPythonOperator(task_id="decide", python_callable=_decide)
    promote = PythonOperator(task_id="promote_to_production", python_callable=_promote)
    reject = PythonOperator(task_id="reject_staging", python_callable=_reject)
    extend = EmptyOperator(task_id="extend_test")
    reload_router = PythonOperator(task_id="reload_router", python_callable=_reload_router)

    analyze_ab >> decide >> [promote, reject, extend]
    promote >> reload_router
