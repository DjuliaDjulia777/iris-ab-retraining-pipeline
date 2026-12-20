# Iris: автоматическое переобучение по data drift → AutoML (PyCaret) → MLflow Registry → A/B-тест (Flask)

Production-процесс ML на учебном датасете **Iris** (фокус — на инфраструктуре, а не на данных):

```
            ┌────────────────────── Airflow DAG `iris_drift_retraining` (@daily / вручную) ──────────────────────┐
 current.csv│                                                                                                     │
 ─────────► wait_for_current_data ─► check_drift ──(PSI > 0.2)──► train_automl ─► register_and_stage ─► summary   │
   (сенсор)        (PythonSensor)    (Branch)  └─(нет drift)──► skip_retraining ───────────────────────┘          │
            └─────────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                        │ PyCaret (log_experiment=True)        │ Registry: v2 → Staging
                                                        ▼                                      ▼
                                                  MLflow Tracking  ◄──────────────── MLflow Model Registry
                                                                                               │ A = Production, B = Staging
                                                                                               ▼
                                              Flask-роутер app.py  (доля B меняется на лету: 30% → 50% → …)
                                              logs/requests.csv  +  logs/feedback.csv
                                                                                               │
            ┌──────────────── Airflow DAG `iris_ab_decision` (вручную после теста) ───────────▼───────────────┐
            │ analyze_ab ─► decide ─┬─ PROMOTE ─► promote_to_production ─► reload_router                        │
            │                       ├─ REJECT ──► reject_staging                                                │
            │                       └─ иначе ───► extend_test                                                   │
            └───────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Структура репозитория

| Путь | Что внутри |
|---|---|
| `dags/retraining_dag.py` | **Этапы 1–3**: сенсор → drift-ветвление → AutoML → регистрация/Staging |
| `dags/ab_decision_dag.py` | **Этап 5**: анализ A/B → promote / reject / продолжить тест |
| `src/drift.py` | PSI, KS-тест, сдвиг среднего/медианы |
| `src/train_automl.py` | PyCaret: `setup → compare_models → save_model`, автолог в MLflow |
| `src/registry.py` | регистрация версии, gate по метрикам, `Staging` / `Production` / `Archived` |
| `app.py` | **Этап 4**: Flask A/B-роутер + логирование |
| `src/routing.py` | чистая логика маршрутизации (юнит-тесты) |
| `src/simulate_traffic.py` | генератор трафика (динамическая смена доли B) |
| `src/ab_analysis.py` | **Этап 5**: метрики, chi² / t-тест, бизнес-метрики, решение, графики |
| `src/cli.py` | единая точка входа `python -m src.cli <cmd>` (её вызывает Airflow) |
| `reports/` | `ab_report.md/json`, `drift_report.json`, `gate_result.json`, лидерборд AutoML, `registry_state.md`, графики |
| `logs/` | `requests.csv`, `feedback.csv`, `drift_history.csv`, `traffic_config.json` |
| `REPORT.md` | **краткий отчёт** с анализом результатов A/B |
| `.env.example` | все параметры (порог drift, доля трафика, бизнес-метрики…) |

## Быстрый старт (без Airflow, ~1 минута)

```bash
python3.11 -m venv .venv && source .venv/bin/activate     # PyCaret 3.3 → Python 3.9–3.11
pip install -r requirements.txt
cp .env.example .env
make test        # юнит-тесты
make demo        # весь пайплайн: данные → drift → AutoML → Staging → Flask A/B → анализ → Production
```

`make demo` = `scripts/run_demo.sh`: те же CLI-команды, что вызывают DAG'и. Пошагово: `make data-drift bootstrap drift train register serve simulate analyze promote`.
MLflow UI: `make mlflow-ui` → http://localhost:5001 (эксперимент `iris_automl`, модель `iris_classifier`).

## Запуск в Airflow

Airflow и PyCaret конфликтуют по зависимостям, поэтому **окружения раздельные**: DAG'и вызывают ML-код подпроцессом через `PIPELINE_PYTHON` (см. `dags/_common.py`).

```bash
python3.11 -m venv .venv-af && source .venv-af/bin/activate
pip install "apache-airflow==2.10.5" --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt

export AIRFLOW_HOME=$PWD/airflow_home AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_FOLDER=$PWD/dags
export PIPELINE_PYTHON=$PWD/.venv/bin/python        # окружение с PyCaret/MLflow

PYTHONPATH=. $PIPELINE_PYTHON -m src.cli make-data --drift   # подготовить данные
PYTHONPATH=. $PIPELINE_PYTHON -m src.cli bootstrap           # v1 → Production (один раз)
airflow standalone                                           # UI + scheduler, DAG'и появятся сами
airflow dags trigger iris_drift_retraining                   # или ждать @daily
airflow dags trigger iris_drift_retraining --conf '{"force_retrain": true}'   # переобучить без drift
airflow dags trigger iris_ab_decision                        # после окончания A/B
```

## Flask A/B-API

```bash
python app.py                                   # A = Production, B = Staging из реестра
curl -XPOST localhost:5000/predict -H 'Content-Type: application/json' \
  -d '{"user_id": 42, "features": {"sepal_length":6.1,"sepal_width":2.8,"petal_length":4.7,"petal_width":1.2}}'
curl -XPOST localhost:5000/feedback -d '{"request_id":"<id из ответа>","true_label":1}' -H 'Content-Type: application/json'
curl -XPOST localhost:5000/admin/traffic -H 'Content-Type: application/json' -d '{"b_percent": 50}'   # динамически
curl -XPOST localhost:5000/admin/reload         # после promote
```

* Правило `hash`: `user_id % 100 < b_percent → B` (sticky: пользователь всегда видит одну модель); `random` — независимо на каждый запрос.
* Лог запроса: время, `request_id`, `user_id`, **вариант, версия и стадия модели**, **входные фичи**, предсказание, вероятности, latency, текущая доля B.

## Неочевидные решения (то, что стоит знать)

1. **Hold-out для честного сравнения.** `test_data` в `setup()` и **без `finalize_model()`** — иначе PyCaret дообучит модель на hold-out и gate «кандидат vs Production» станет нечестным. Обе модели сравниваются на **одном и том же** hold-out свежих данных (метрики «как при обучении» при drift сравнивать нельзя).
2. **Эталон drift обновляется при promote.** Иначе после выкатки новой модели drift-DAG вечно сравнивал бы свежие данные со старым распределением и переобучал каждый день.
3. **Gate перед Staging** (`MIN_ACCURACY`, «не хуже Production»): Staging получает только прошедшая проверку метрик версия; Production — только после A/B (`iris_ab_decision`).
4. **Flask грузит модели по номеру версии**, а не по стадии: обслуживаемая модель не подменится посреди теста.
5. **Стадии + алиасы.** Стадии MLflow deprecated (2.9+) и удалены в 3.x, но требуются заданием → ставим `mlflow==2.16.2` и параллельно проставляем алиасы `staging`/`champion` (путь миграции).
6. **Версии**: `mlflow==2.16.2` (PyCaret 3.3.2 падает на `mlflow>=2.18`: `ThreadLocalVariable`), `sqlalchemy<2.1`, Python ≤ 3.11.
7. **chi² → Фишер**, если ожидаемые частоты < 5; решение требует достаточного объёма выборки (`MIN_SAMPLES_PER_VARIANT`).

## Соответствие чек-листу

| Пункт | Где / как проверено |
|---|---|
| Сенсор drift, retraining только при drift > threshold | `PythonSensor` + `BranchPythonOperator`; `airflow dags test`: на чистых данных PSI=0.159 → `skip_retraining`, на сдвинутых PSI=1.74 → `train_automl` |
| PyCaret без ручных шагов | `src/train_automl.py` |
| Эксперименты и параметры в MLflow | `log_experiment=True` (в прогоне — 32 запуска: PyCaret пишет каждую модель из `compare_models` + наши register-запуски), гиперпараметры `hp__*`, CV/hold-out метрики, лидерборд как артефакт |
| Registry: метрики и стадии | `reports/registry_state.md`, теги версии (`holdout_accuracy`, `cv_accuracy`, `gate`…) |
| Flask делит трафик и логирует версию | `tests/test_routing.py` (точность разбиения), `logs/requests.csv` |
| Единый отчёт, бизнес-метрики | `reports/ab_report.md`, `REPORT.md` |
| Конфиги через `.env` | `.env.example`, `src/config.py` |
| Презентация | 6 слайдов (создана в Claude, ссылка выдана в чате) — экспортируйте `Share → Export → PDF/PowerPoint` и положите в `docs/` |
| Доказательства запуска Airflow | `docs/airflow_runs/*.log` (`airflow dags test`: ветка без drift, ветка с drift, решение по A/B) |
| Публичный репозиторий | см. ниже |

## Публикация в GitHub

```bash
git remote add origin git@github.com:<you>/iris-ab-retraining-pipeline.git && git push -u origin main
```

## Ограничения (честно)

* Iris — крошечный датасет; drift **эмулируется** сдвигом признаков (`src/data.py`). Поток для A/B строится из тех же 150 строк Iris (бутстрэп + шум), поэтому абсолютные accuracy оптимистичны; сравнение A vs B — корректно, прогноз для реального продакшена — нет.
* Бизнес-метрики синтетические (выручка за верный ответ/штраф за ошибку из `.env`); «вовлечённость» заменена прокси (средняя уверенность модели, latency).
* DAG'и проверены через `airflow dags test` (Airflow 2.10.5), не в полноценном scheduler+webserver.
