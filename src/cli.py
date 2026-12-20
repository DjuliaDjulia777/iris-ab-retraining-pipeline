"""Единая CLI-точка входа: `python -m src.cli <команда>`.

Airflow вызывает эти команды как подпроцессы (см. dags/). Последняя строка stdout — JSON-результат,
её Airflow кладёт в XCom. Так окружение Airflow не обязано содержать PyCaret (изоляция зависимостей).
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="src.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make-data", help="сгенерировать reference/current/ab_stream")
    s.add_argument("--drift", action="store_true"); s.add_argument("--strength", type=float, default=1.0)
    s = sub.add_parser("drift", help="проверка data drift")
    s.add_argument("--threshold", type=float); s.add_argument("--method")
    sub.add_parser("bootstrap", help="обучить и сразу вывести в Production первую модель на reference.csv")
    sub.add_parser("train", help="PyCaret AutoML на current.csv")
    sub.add_parser("register", help="зарегистрировать кандидата, gate, Staging")
    sub.add_parser("analyze", help="анализ A/B по логам")
    sub.add_parser("promote", help="Staging -> Production")
    sub.add_parser("reject", help="Staging -> Archived")
    a = p.parse_args(argv)

    if a.cmd == "make-data":
        from .data import write_datasets
        out = write_datasets(a.drift, a.strength)
    elif a.cmd == "drift":
        from .drift import run_drift_check
        out = run_drift_check(a.threshold, a.method)
        out = {k: v for k, v in out.items() if k != "features"} | {"max_psi": max(v["psi"] for v in out["features"].values())}
    elif a.cmd == "bootstrap":
        from . import config as C, registry
        from .train_automl import run_automl
        tr = run_automl(C.REFERENCE_CSV, prefix="initial")
        out = registry.bootstrap_initial(tr) | {"best_model": tr["best_model"]}
    elif a.cmd == "train":
        from . import config as C
        from .train_automl import run_automl
        tr = run_automl(C.CURRENT_CSV, prefix="candidate")
        out = {k: tr[k] for k in ("best_model", "cv_metrics", "model_path", "n_models_compared")}
        out["holdout_accuracy"] = tr["holdout_metrics"]["accuracy"]
    elif a.cmd == "register":
        from . import config as C, registry
        tr = json.loads((C.REPORTS_DIR / "candidate_train_result.json").read_text())
        reg = registry.register_candidate(tr)
        gate = registry.gate_and_stage(reg["version"], tr["holdout_path"])
        out = {"version": reg["version"], "gate_passed": gate["passed"], "stage": gate["stage"],
               "candidate_acc": gate["candidate_holdout"]["accuracy"],
               "production_acc": (gate["production_holdout"] or {}).get("accuracy")}
    elif a.cmd == "analyze":
        from .ab_analysis import analyze
        r = analyze()
        out = {k: r[k] for k in ("n_A", "n_B", "decision", "reason")}
        if "stats" in r:
            out["p_value"] = r["stats"]["p_value_correctness"]
    elif a.cmd == "promote":
        from .registry import promote_staging_to_production
        out = promote_staging_to_production()
    elif a.cmd == "reject":
        from .registry import reject_staging
        out = reject_staging()
    print(json.dumps(out, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
