"""Печатает состояние MLflow Registry и эксперимента (для отчёта / скриншота). Пишет reports/registry_state.md"""
from __future__ import annotations

import warnings

import mlflow
from mlflow.tracking import MlflowClient

from . import config as C

warnings.filterwarnings("ignore")


def main() -> None:
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    c = MlflowClient()
    lines = [f"# MLflow Registry: `{C.MODEL_NAME}`", "", "| Версия | Стадия | Алгоритм | holdout acc | cv acc | gate |", "|---|---|---|---|---|---|"]
    for v in sorted(c.search_model_versions(f"name='{C.MODEL_NAME}'"), key=lambda x: int(x.version)):
        t = v.tags
        lines.append(f"| v{v.version} | {v.current_stage} | {t.get('best_model', '')} | {t.get('holdout_accuracy', '')} | {t.get('cv_accuracy', '')} | {t.get('gate', '—')} |")
    exp = c.get_experiment_by_name(C.EXPERIMENT_NAME)
    runs = c.search_runs([exp.experiment_id], max_results=1000)
    lines += ["", f"Эксперимент `{C.EXPERIMENT_NAME}`: **{len(runs)} запусков** (PyCaret логирует каждую модель из compare_models + наши register-запуски).", "",
              "Алиасы: " + ", ".join(f"{a}→v{c.get_model_version_by_alias(C.MODEL_NAME, a).version}" for a in ("staging", "champion")
                                      if _has_alias(c, a))]
    out = "\n".join(lines)
    (C.REPORTS_DIR / "registry_state.md").write_text(out, encoding="utf-8")
    print(out)


def _has_alias(c, a) -> bool:
    try:
        c.get_model_version_by_alias(C.MODEL_NAME, a)
        return True
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    main()
