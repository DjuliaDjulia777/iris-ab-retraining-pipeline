"""Чистая логика маршрутизации A/B (без Flask) — чтобы её можно было юнит-тестировать."""
from __future__ import annotations

import hashlib
import random


def user_bucket(user_id) -> int:
    """0..99. Для целых id — просто user_id % 100 (как в задании), для строк — md5."""
    try:
        return int(user_id) % 100
    except (TypeError, ValueError):
        return int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 100


def choose_variant(user_id, b_percent: float, strategy: str = "hash",
                   rng: random.Random | None = None, b_available: bool = True) -> str:
    """'A' (Production) или 'B' (Staging).

    hash   — детерминированно: один и тот же пользователь ВСЕГДА видит одну модель
             (sticky-сессии, чище анализ), доля B = b_percent %.
    random — каждый запрос независимо, с вероятностью b_percent %.
    """
    if not b_available or b_percent <= 0:
        return "A"
    if b_percent >= 100:
        return "B"
    if strategy == "hash" and user_id is not None:
        return "B" if user_bucket(user_id) < b_percent else "A"
    r = (rng or random).random() * 100
    return "B" if r < b_percent else "A"
