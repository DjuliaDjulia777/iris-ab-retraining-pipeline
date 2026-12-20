#!/usr/bin/env bash
# Полный прогон пайплайна БЕЗ Airflow (те же команды, что вызывают DAG'и). Для демонстрации/CI.
#   PY=/path/to/python bash scripts/run_demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"; export PYTHONPATH=.
PORT="${FLASK_PORT:-5000}"

echo "== 0. сброс состояния =="
rm -rf mlflow.db mlruns models/*.pkl data/*.csv reports/* logs/*.csv logs/*.json logs/*.log

echo "== 1. данные: reference + current (с drift) =="
$PY -m src.cli make-data --drift 2>/dev/null | tail -1 | cut -c1-120

echo "== 2. первая Production-модель (v1) =="
$PY -m src.cli bootstrap 2>/dev/null | tail -1

echo "== 3. drift-мониторинг =="
$PY -m src.cli drift 2>/dev/null | tail -1

echo "== 4. PyCaret AutoML на новых данных =="
$PY -m src.cli train 2>/dev/null | tail -1

echo "== 5. регистрация + gate + Staging =="
$PY -m src.cli register 2>/dev/null | tail -1

echo "== 6. A/B через Flask (30% -> 50% B на лету) =="
$PY app.py > logs/flask_stdout.log 2>&1 &
FPID=$!
trap 'kill $FPID 2>/dev/null || true' EXIT
for _ in $(seq 1 40); do curl -s "localhost:$PORT/health" >/dev/null && break; sleep 1; done
curl -s "localhost:$PORT/health"; echo
$PY -m src.simulate_traffic --phases 30:300,50:300 2>&1 | tail -3

echo "== 7. анализ A/B =="
$PY -m src.cli analyze 2>/dev/null | tail -1

echo "== 8. решение: promote в Production + reload роутера =="
$PY -m src.cli promote 2>/dev/null | tail -1
curl -s -X POST "localhost:$PORT/admin/reload"; echo

echo "== 9. состояние реестра =="
$PY -m src.show_registry 2>/dev/null
