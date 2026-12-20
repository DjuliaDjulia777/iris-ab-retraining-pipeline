"""Этап 4. Flask A/B-роутер.

A = Production-модель, B = Staging-модель из MLflow Registry.
Эндпоинты:
  POST /predict           {"user_id": 123, "features": {sepal_length:..,sepal_width:..,petal_length:..,petal_width:..}}
  POST /feedback          {"request_id": "...", "true_label": 1}      (истина приходит позже предсказания)
  GET  /admin/traffic     текущая доля трафика
  POST /admin/traffic     {"b_percent": 50, "strategy": "hash"|"random"}   (меняется на лету, без рестарта)
  POST /admin/reload      перечитать Production/Staging из реестра (после promote)
  GET  /health
Каждый запрос пишется в logs/requests.csv: версия модели, фичи, предсказание, вероятности, latency, доля трафика.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import threading
import time
import uuid
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import pandas as pd
from flask import Flask, jsonify, request

from src import config as C
from src.registry import latest_version
from src.routing import choose_variant

app = Flask(__name__)
logging.basicConfig(filename=str(C.LOGS_DIR / "app.log"), level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ab-router")

_lock = threading.Lock()          # защита записи в CSV и смены конфигурации
_variants: dict = {"A": None, "B": None}
N_CLASSES = len(C.CLASS_NAMES)
REQ_COLS = (["timestamp", "request_id", "user_id", "variant", "model_name", "model_version", "model_stage",
             "traffic_b_percent", "strategy"] + C.FEATURES + ["prediction"]
            + [f"proba_{i}" for i in range(N_CLASSES)] + ["latency_ms"])


def _load_variants() -> dict:
    """A <- Production, B <- Staging. Грузим по ЯВНОЙ версии (models:/name/<N>), а не по стадии:
    так обслуживаемая модель не «подменится» посреди теста, если кто-то переведёт стадию."""
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    loaded = {}
    for name, stage in (("A", "Production"), ("B", "Staging")):
        mv = latest_version(stage)
        if mv is None:
            loaded[name] = None
            continue
        model = mlflow.sklearn.load_model(f"models:/{C.MODEL_NAME}/{mv.version}")
        loaded[name] = {"model": model, "version": int(mv.version), "stage": stage}
    return loaded


def _read_traffic() -> dict:
    if C.TRAFFIC_CONFIG.exists():
        return json.loads(C.TRAFFIC_CONFIG.read_text())
    return {"b_percent": C.TRAFFIC_B_PERCENT, "strategy": C.ROUTING_STRATEGY}


def _write_traffic(cfg: dict) -> None:
    C.TRAFFIC_CONFIG.write_text(json.dumps(cfg))  # переживает рестарт сервиса


def _append_csv(path, cols, row: dict) -> None:
    with _lock:
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(row)


def _check_admin():
    if C.ADMIN_TOKEN and request.headers.get("X-Admin-Token") != C.ADMIN_TOKEN:
        return jsonify(error="forbidden"), 403
    return None


@app.get("/health")
def health():
    return jsonify(status="ok", **{k: (v["version"] if v else None) for k, v in _variants.items()},
                   traffic=_read_traffic())


@app.post("/predict")
def predict():
    t0 = time.perf_counter()
    body = request.get_json(silent=True) or {}
    feats = body.get("features") or {}
    missing = [f for f in C.FEATURES if f not in feats]
    if missing:
        return jsonify(error=f"missing features: {missing}"), 400
    try:
        x = pd.DataFrame([{f: float(feats[f]) for f in C.FEATURES}])
    except (TypeError, ValueError):
        return jsonify(error="features must be numeric"), 400
    if _variants["A"] is None:
        return jsonify(error="no Production model in registry"), 503

    cfg = _read_traffic()
    user_id = body.get("user_id")
    variant = choose_variant(user_id, cfg["b_percent"], cfg["strategy"], random, _variants["B"] is not None)
    v = _variants[variant]
    pred = int(v["model"].predict(x)[0])
    proba = v["model"].predict_proba(x)[0].tolist()
    latency = (time.perf_counter() - t0) * 1000
    rid = uuid.uuid4().hex

    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "request_id": rid,
           "user_id": user_id, "variant": variant, "model_name": C.MODEL_NAME, "model_version": v["version"],
           "model_stage": v["stage"], "traffic_b_percent": cfg["b_percent"], "strategy": cfg["strategy"],
           **{f: x.iloc[0][f] for f in C.FEATURES}, "prediction": pred,
           **{f"proba_{i}": round(p, 6) for i, p in enumerate(proba)}, "latency_ms": round(latency, 3)}
    _append_csv(C.REQUESTS_LOG, REQ_COLS, row)
    log.info("predict user=%s variant=%s v%s pred=%s", user_id, variant, v["version"], pred)
    return jsonify(request_id=rid, variant=variant, model_version=v["version"], model_stage=v["stage"],
                   prediction=pred, class_name=C.CLASS_NAMES[pred], probabilities=proba)


@app.post("/feedback")
def feedback():
    body = request.get_json(silent=True) or {}
    if "request_id" not in body or "true_label" not in body:
        return jsonify(error="request_id and true_label required"), 400
    _append_csv(C.FEEDBACK_LOG, ["timestamp", "request_id", "true_label"],
                {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "request_id": body["request_id"], "true_label": int(body["true_label"])})
    return jsonify(status="logged")


@app.route("/admin/traffic", methods=["GET", "POST"])
def traffic():
    if (err := _check_admin()):
        return err
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        cfg = _read_traffic()
        if "b_percent" in body:
            bp = float(body["b_percent"])
            if not 0 <= bp <= 100:
                return jsonify(error="b_percent must be in [0, 100]"), 400
            cfg["b_percent"] = bp
        if body.get("strategy") in ("hash", "random"):
            cfg["strategy"] = body["strategy"]
        with _lock:
            _write_traffic(cfg)
        log.info("traffic changed: %s", cfg)
    return jsonify(_read_traffic())


@app.post("/admin/reload")
def reload_models():
    if (err := _check_admin()):
        return err
    new = _load_variants()
    _variants.update(new)
    return jsonify({k: (v["version"] if v else None) for k, v in _variants.items()})


_variants.update(_load_variants())
if not C.TRAFFIC_CONFIG.exists():
    _write_traffic({"b_percent": C.TRAFFIC_B_PERCENT, "strategy": C.ROUTING_STRATEGY})

if __name__ == "__main__":
    app.run(host=C.FLASK_HOST, port=C.FLASK_PORT, threaded=True)
