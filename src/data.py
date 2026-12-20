"""Данные: Iris + генератор «боевых» данных с управляемым drift'ом.

Iris статичен, поэтому drift мы эмулируем: берём бутстрэп-выборку Iris, добавляем шум и
(в режиме drift) сдвигаем признаки — как будто изменился измерительный прибор / популяция.
Метки классов остаются «истинными» — это covariate shift, на котором старая модель
деградирует, а переобученная на новых данных — восстанавливается.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from . import config as C

# Сдвиг средних в режиме drift (в сантиметрах)
DRIFT_SHIFT = {"sepal_length": 0.5, "sepal_width": -0.2, "petal_length": 0.7, "petal_width": 0.3}


def load_iris_df() -> pd.DataFrame:
    raw = load_iris(as_frame=True).frame
    raw.columns = C.FEATURES + [C.TARGET]
    return raw


def generate_current(n: int, seed: int, drift: bool, strength: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = load_iris_df()
    sample = base.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)
    std = base[C.FEATURES].std()
    for f in C.FEATURES:
        sample[f] = sample[f] + rng.normal(0, 0.08 * std[f], size=n)  # небольшой шум
        if drift:
            sample[f] = sample[f] + DRIFT_SHIFT[f] * strength
    sample[C.FEATURES] = sample[C.FEATURES].round(2)
    return sample


def write_datasets(drift: bool, strength: float = 1.0) -> dict:
    """reference.csv создаётся ТОЛЬКО если его ещё нет (это «обучающие данные Production»)."""
    if not C.REFERENCE_CSV.exists():
        load_iris_df().to_csv(C.REFERENCE_CSV, index=False)
    cur = generate_current(C.CURRENT_ROWS, seed=1, drift=drift, strength=strength)
    cur.to_csv(C.CURRENT_CSV, index=False)
    stream = generate_current(C.AB_STREAM_ROWS, seed=2, drift=drift, strength=strength)
    stream.to_csv(C.AB_STREAM_CSV, index=False)
    return {"reference": str(C.REFERENCE_CSV), "current": str(C.CURRENT_CSV),
            "ab_stream": str(C.AB_STREAM_CSV), "drift": drift, "strength": strength}
