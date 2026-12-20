"""Этап 2. AutoML на PyCaret: setup -> compare_models -> save_model, без ручных шагов.

Ключевые нюансы (неочевидные решения):
* setup(log_experiment=True) — PyCaret САМ пишет в MLflow каждую обученную модель
  (параметры, CV-метрики) в эксперимент EXPERIMENT_NAME.
* Hold-out (test_data) выделяем ДО setup и НЕ вызываем finalize_model(): finalize дообучает
  модель на train+test и «протекает» hold-out, а он нужен нам честным для gate-проверки
  и сравнения с Production.
* Эксперимент создаём сами (ensure_experiment) с абсолютным artifact_location, чтобы
  Airflow/Flask/CLI из разных cwd использовали одни и те же артефакты.
"""
from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .metrics import classification_metrics

warnings.filterwarnings("ignore")


def ensure_experiment() -> str:
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    os.environ["MLFLOW_TRACKING_URI"] = C.MLFLOW_TRACKING_URI  # PyCaret читает URI отсюда
    exp = mlflow.get_experiment_by_name(C.EXPERIMENT_NAME)
    if exp is None:
        mlflow.create_experiment(C.EXPERIMENT_NAME, artifact_location=f"file://{C.MLFLOW_ARTIFACT_ROOT}")
    mlflow.set_experiment(C.EXPERIMENT_NAME)
    return C.EXPERIMENT_NAME


def run_automl(data_path, prefix: str = "candidate") -> dict:
    """prefix: 'candidate' (переобучение по drift) или 'initial' (первая Production-модель)."""
    from pycaret.classification import compare_models, pull, save_model, setup

    df = pd.read_csv(data_path)
    train_df, hold_df = train_test_split(df, test_size=C.HOLDOUT_SIZE, stratify=df[C.TARGET],
                                         random_state=C.SESSION_SEED)
    train_path = C.DATA_DIR / f"{prefix}_train.csv"
    hold_path = C.DATA_DIR / f"{prefix}_holdout.csv"
    train_df.to_csv(train_path, index=False)
    hold_df.to_csv(hold_path, index=False)

    ensure_experiment()
    # Нюанс: PyCaret склеивает data и test_data (concat) и требует уникальный индекс -> сдвигаем индекс hold-out
    tr = train_df.reset_index(drop=True)
    ho = hold_df.reset_index(drop=True)
    ho.index = range(len(tr), len(tr) + len(ho))
    setup(data=tr, test_data=ho,
          target=C.TARGET, session_id=C.SESSION_SEED, fold=C.CV_FOLDS,
          log_experiment=True, experiment_name=C.EXPERIMENT_NAME,   # <- автологирование в MLflow
          log_plots=False, log_data=False, html=False, verbose=False, n_jobs=1,
          system_log=str(C.LOGS_DIR / "pycaret.log"))
    best = compare_models(sort=C.SORT_METRIC, n_select=1, verbose=False)
    # Нюанс: PyCaret оставляет активный MLflow-run после setup -> закрываем, иначе наш start_run упадёт
    while mlflow.active_run():
        mlflow.end_run()
    leaderboard = pull().reset_index().rename(columns={"index": "id"})
    lb_path = C.REPORTS_DIR / f"{prefix}_leaderboard.csv"
    leaderboard.to_csv(lb_path, index=False)

    model_base = C.MODELS_DIR / f"{prefix}_model"
    save_model(best, str(model_base), verbose=False)  # -> models/<prefix>_model.pkl

    X_h, y_h = hold_df[C.FEATURES], hold_df[C.TARGET]
    hold_metrics = classification_metrics(y_h, best.predict(X_h), best.predict_proba(X_h))
    top = leaderboard.iloc[0]
    result = {
        "prefix": prefix,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": str(top["Model"]), "best_model_id": str(top["id"]),
        "cv_metrics": {k: float(top[k]) for k in ("Accuracy", "AUC", "Recall", "Prec.", "F1", "Kappa", "MCC")
                       if k in top},
        "holdout_metrics": hold_metrics,
        "n_models_compared": int(len(leaderboard)),
        "model_path": f"{model_base}.pkl", "leaderboard_path": str(lb_path),
        "train_path": str(train_path), "holdout_path": str(hold_path), "source_data": str(data_path),
    }
    (C.REPORTS_DIR / f"{prefix}_train_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result
