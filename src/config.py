"""Единая точка конфигурации. Все параметры берутся из .env / переменных окружения.

Нюанс: путь к sqlite-БД MLflow и artifact root делаем АБСОЛЮТНЫМИ от корня репозитория,
иначе Airflow/Flask/CLI, запущенные из разных cwd, увидят разные реестры моделей.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _path(name: str, default: str) -> Path:
    p = Path(_env(name, default))
    return p if p.is_absolute() else ROOT / p


# --- каталоги ---
DATA_DIR = _path("DATA_DIR", "data")
MODELS_DIR = _path("MODELS_DIR", "models")
LOGS_DIR = _path("LOGS_DIR", "logs")
REPORTS_DIR = _path("REPORTS_DIR", "reports")
for _d in (DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- MLflow ---
_default_uri = f"sqlite:///{ROOT / 'mlflow.db'}"
_uri = _env("MLFLOW_TRACKING_URI", _default_uri)
if _uri.startswith("sqlite:///") and not _uri.startswith("sqlite:////"):
    _uri = f"sqlite:///{ROOT / _uri[len('sqlite:///'):]}"  # относительный -> абсолютный
MLFLOW_TRACKING_URI = _uri
MLFLOW_ARTIFACT_ROOT = str(ROOT / "mlruns")
EXPERIMENT_NAME = _env("MLFLOW_EXPERIMENT_NAME", "iris_automl")
MODEL_NAME = _env("REGISTERED_MODEL_NAME", "iris_classifier")

# --- drift ---
DRIFT_METHOD = _env("DRIFT_METHOD", "psi")
DRIFT_THRESHOLD = float(_env("DRIFT_THRESHOLD", "0.2"))
KS_ALPHA = float(_env("KS_ALPHA", "0.05"))
MEAN_SHIFT_THRESHOLD = float(_env("MEAN_SHIFT_THRESHOLD", "0.5"))
MIN_CURRENT_ROWS = int(_env("MIN_CURRENT_ROWS", "50"))

# --- AutoML ---
SESSION_SEED = int(_env("SESSION_SEED", "42"))
CV_FOLDS = int(_env("CV_FOLDS", "5"))
SORT_METRIC = _env("SORT_METRIC", "Accuracy")
HOLDOUT_SIZE = float(_env("HOLDOUT_SIZE", "0.25"))
MIN_ACCURACY = float(_env("MIN_ACCURACY", "0.90"))
MIN_IMPROVEMENT = float(_env("MIN_IMPROVEMENT", "0.0"))

# --- Flask ---
FLASK_HOST = _env("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(_env("FLASK_PORT", "5000"))
TRAFFIC_B_PERCENT = float(_env("TRAFFIC_B_PERCENT", "30"))
ROUTING_STRATEGY = _env("ROUTING_STRATEGY", "hash")
ADMIN_TOKEN = _env("ADMIN_TOKEN", "")

# --- бизнес-метрики ---
REVENUE_CORRECT = float(_env("REVENUE_CORRECT", "10.0"))
REVENUE_WRONG = float(_env("REVENUE_WRONG", "-3.0"))

# --- A/B ---
ALPHA = float(_env("ALPHA", "0.05"))
MIN_SAMPLES_PER_VARIANT = int(_env("MIN_SAMPLES_PER_VARIANT", "100"))

# --- данные ---
CURRENT_ROWS = int(_env("CURRENT_ROWS", "300"))
AB_STREAM_ROWS = int(_env("AB_STREAM_ROWS", "600"))

# --- файлы ---
REFERENCE_CSV = DATA_DIR / "reference.csv"        # данные, на которых обучена ТЕКУЩАЯ Production-модель
CURRENT_CSV = DATA_DIR / "current.csv"            # свежие «боевые» данные (то, что мониторим)
AB_STREAM_CSV = DATA_DIR / "ab_stream.csv"        # поток запросов для симуляции A/B
REQUESTS_LOG = LOGS_DIR / "requests.csv"
FEEDBACK_LOG = LOGS_DIR / "feedback.csv"
TRAFFIC_CONFIG = LOGS_DIR / "traffic_config.json"
DRIFT_HISTORY = LOGS_DIR / "drift_history.csv"

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"
CLASS_NAMES = ["setosa", "versicolor", "virginica"]
