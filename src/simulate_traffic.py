"""Имитация боевого трафика к Flask-роутеру.

Пример: `python -m src.simulate_traffic --phases 30:300,50:300`
значит: первые 300 запросов при 30% трафика на B, затем долю меняем на 50% (динамически!) ещё на 300.
Истинные метки шлём в /feedback сразу после предсказания (в реальности — с задержкой).
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import requests

from . import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=f"http://{C.FLASK_HOST}:{C.FLASK_PORT}")
    ap.add_argument("--phases", default=f"{int(C.TRAFFIC_B_PERCENT)}:{C.AB_STREAM_ROWS}")
    a = ap.parse_args()
    headers = {"X-Admin-Token": C.ADMIN_TOKEN} if C.ADMIN_TOKEN else {}
    stream = pd.read_csv(C.AB_STREAM_CSV)
    i, counts = 0, {"A": 0, "B": 0}
    for phase in a.phases.split(","):
        pct, n = phase.split(":")
        requests.post(f"{a.url}/admin/traffic", json={"b_percent": float(pct)}, headers=headers).raise_for_status()
        for _ in range(int(n)):
            if i >= len(stream):
                break
            row = stream.iloc[i]
            r = requests.post(f"{a.url}/predict", json={"user_id": 10_000 + i,
                              "features": {f: float(row[f]) for f in C.FEATURES}}).json()
            requests.post(f"{a.url}/feedback", json={"request_id": r["request_id"], "true_label": int(row[C.TARGET])})
            counts[r["variant"]] += 1
            i += 1
        print(f"фаза B={pct}%: отправлено до {i} запросов, счётчик {counts}")
    print(json.dumps({"total": i, **counts}))


if __name__ == "__main__":
    main()
