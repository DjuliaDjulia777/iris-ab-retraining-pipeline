"""Этап 3. MLflow Model Registry: регистрация, gate по метрикам, стадии Staging/Production.

Нюансы:
* Стадии (Staging/Production) в MLflow 2.9+ помечены deprecated, но работают в 2.x и именно
  их требует задание. Дополнительно ставим алиасы (`staging`, `champion`) — это «современный» способ,
  поэтому пайплайн переживёт миграцию на MLflow 3.
* Хотим, чтобы в реестре у версии были ВСЕ метрики -> пишем их и как metrics запуска, и как
  tags версии модели (теги видны прямо в таблице версий в UI).
* Кандидат сравнивается с Production на ОДНОМ И ТОМ ЖЕ hold-out'е (свежие данные) — сравнение
  метрик «как они были при обучении» некорректно при drift.
"""
from __future__ import annotations

import json
import shutil
import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from . import config as C
from .metrics import classification_metrics
from .train_automl import ensure_experiment

warnings.filterwarnings("ignore")


def client() -> MlflowClient:
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    return MlflowClient()


def latest_version(stage: str):
    vs = client().get_latest_versions(C.MODEL_NAME, stages=[stage])
    return vs[0] if vs else None


def _load_pycaret_pipeline(path: str):
    from pycaret.classification import load_model
    return load_model(path.removesuffix(".pkl"), verbose=False)


def register_candidate(train_result: dict) -> dict:
    """Логирует модель + метрики в MLflow и создаёт новую версию в Registry (stage=None)."""
    ensure_experiment()
    model = _load_pycaret_pipeline(train_result["model_path"])
    hold = pd.read_csv(train_result["holdout_path"])
    X = hold[C.FEATURES]
    signature = infer_signature(X, model.predict(X))
    est = model[-1] if hasattr(model, "steps") else model

    with mlflow.start_run(run_name=f"register_{train_result['prefix']}") as run:
        for k, v in est.get_params().items():
            mlflow.log_param(f"hp__{k}"[:250], str(v)[:250])
        mlflow.set_tags({"best_model": train_result["best_model"], "stage_origin": train_result["prefix"],
                         "source_data": train_result["source_data"]})
        for k, v in train_result["cv_metrics"].items():
            mlflow.log_metric(f"cv_{k.lower().replace('.', '')}", v)
        hm = train_result["holdout_metrics"]
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"):
            if hm.get(k) is not None:
                mlflow.log_metric(f"holdout_{k}", hm[k])
        mlflow.log_artifact(train_result["leaderboard_path"], "automl")
        mlflow.log_artifact(train_result["model_path"], "pycaret_pkl")
        mlflow.sklearn.log_model(model, "model", signature=signature, input_example=X.head(3),
                                 registered_model_name=C.MODEL_NAME)
        run_id = run.info.run_id

    c = client()
    mv = [v for v in c.search_model_versions(f"name='{C.MODEL_NAME}'") if v.run_id == run_id][0]
    tags = {"best_model": train_result["best_model"], "holdout_accuracy": f"{hm['accuracy']:.4f}",
            "holdout_f1_macro": f"{hm['f1_macro']:.4f}", "cv_accuracy": f"{train_result['cv_metrics'].get('Accuracy', 0):.4f}",
            "train_path": train_result["train_path"], "holdout_path": train_result["holdout_path"]}
    for k, v in tags.items():
        c.set_model_version_tag(C.MODEL_NAME, mv.version, k, v)
    c.update_model_version(C.MODEL_NAME, mv.version,
                           description=f"PyCaret AutoML: {train_result['best_model']}; trained on {train_result['source_data']}")
    out = {"version": int(mv.version), "run_id": run_id, "stage": mv.current_stage}
    (C.REPORTS_DIR / f"{train_result['prefix']}_registry_result.json").write_text(json.dumps(out, indent=2))
    return out


def transition(version: int, stage: str, archive_existing: bool = False) -> None:
    c = client()
    c.transition_model_version_stage(C.MODEL_NAME, str(version), stage=stage,
                                     archive_existing_versions=archive_existing)
    alias = {"Staging": "staging", "Production": "champion"}.get(stage)
    if alias:
        c.set_registered_model_alias(C.MODEL_NAME, alias, str(version))
    if stage in ("Production", "Archived"):
        _drop_alias_if_points_to("staging", version)   # иначе алиас «staging» остаётся висеть на уже выкаченной версии


def _drop_alias_if_points_to(alias: str, version) -> None:
    c = client()
    try:
        if str(c.get_model_version_by_alias(C.MODEL_NAME, alias).version) == str(version):
            c.delete_registered_model_alias(C.MODEL_NAME, alias)
    except Exception:  # noqa: BLE001  (алиаса нет — ок)
        pass


def _predict(version, df: pd.DataFrame):
    m = mlflow.sklearn.load_model(f"models:/{C.MODEL_NAME}/{version}")
    X = df[C.FEATURES]
    return m.predict(X), m.predict_proba(X)


def gate_and_stage(version: int, holdout_path: str) -> dict:
    """Проверка метрик на hold-out свежих данных. Прошёл -> Staging, нет -> остаётся без стадии."""
    hold = pd.read_csv(holdout_path)
    pred, proba = _predict(version, hold)
    cand = classification_metrics(hold[C.TARGET], pred, proba)

    prod = latest_version("Production")
    prod_m = None
    if prod is not None:
        p_pred, p_proba = _predict(prod.version, hold)
        prod_m = classification_metrics(hold[C.TARGET], p_pred, p_proba)

    ok_abs = cand["accuracy"] >= C.MIN_ACCURACY
    ok_rel = prod_m is None or cand["accuracy"] >= prod_m["accuracy"] + C.MIN_IMPROVEMENT
    passed = bool(ok_abs and ok_rel)
    result = {"version": version, "passed": passed, "candidate_holdout": cand,
              "production_holdout": prod_m, "production_version": int(prod.version) if prod else None,
              "checks": {"accuracy>=MIN_ACCURACY": ok_abs, "not_worse_than_production": ok_rel}}
    c = client()
    c.set_model_version_tag(C.MODEL_NAME, str(version), "gate", "passed" if passed else "failed")
    if passed:
        transition(version, "Staging", archive_existing=True)
        result["stage"] = "Staging"
    else:
        result["stage"] = "None"
    (C.REPORTS_DIR / "gate_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def promote_staging_to_production() -> dict:
    stg = latest_version("Staging")
    if stg is None:
        return {"promoted": False, "reason": "no Staging version"}
    transition(int(stg.version), "Production", archive_existing=True)  # старая Production -> Archived
    # Нюанс: эталон drift'а должен соответствовать данным ТЕКУЩЕЙ Production-модели.
    train_path = client().get_model_version(C.MODEL_NAME, stg.version).tags.get("train_path")
    if train_path:
        shutil.copy(train_path, C.REFERENCE_CSV)
    return {"promoted": True, "version": int(stg.version), "reference_updated": bool(train_path)}


def reject_staging() -> dict:
    stg = latest_version("Staging")
    if stg is None:
        return {"rejected": False}
    transition(int(stg.version), "Archived")
    return {"rejected": True, "version": int(stg.version)}


def bootstrap_initial(train_result: dict) -> dict:
    """Самая первая модель: Production сразу (A/B не с чем сравнивать)."""
    reg = register_candidate(train_result)
    transition(reg["version"], "Production", archive_existing=True)
    shutil.copy(train_result["train_path"], C.REFERENCE_CSV)  # эталон drift = train-данные модели
    return {**reg, "stage": "Production"}
