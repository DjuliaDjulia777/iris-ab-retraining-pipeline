"""Общие хелперы DAG'ов.

Нюанс (изоляция зависимостей): Airflow и PyCaret/MLflow имеют конфликтующие пины
(pandas, sqlalchemy, protobuf...). Поэтому тяжёлые шаги запускаются как ПОДПРОЦЕССЫ
в ML-окружении (`PIPELINE_PYTHON`), а Airflow-окружению нужны только pandas/scipy.
Контракт: последняя строка stdout команды `python -m src.cli ...` — JSON, она уходит в XCom.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PIPELINE_PYTHON = os.getenv("PIPELINE_PYTHON", sys.executable)


def run_cli(*args: str) -> dict:
    proc = subprocess.run([PIPELINE_PYTHON, "-m", "src.cli", *args], cwd=PROJECT_ROOT,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)})
    if proc.returncode != 0:
        raise RuntimeError(f"`src.cli {' '.join(args)}` failed:\n{proc.stderr[-3000:]}")
    last = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
    return json.loads(last)
