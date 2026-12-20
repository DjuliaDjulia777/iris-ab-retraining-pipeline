# Краткий отчёт: ML-процесс от мониторинга до A/B-теста (Iris)

## 1. Что сделано

| Этап | Реализация | Результат прогона |
|---|---|---|
| 1. Drift | `iris_drift_retraining`: сенсор → `check_drift` (PSI, порог 0.2) → ветвление | Чистые данные: max PSI **0.159** → переобучение пропущено. Сдвинутые данные: max PSI **1.74** (все 4 признака) → запущено |
| 2. AutoML | PyCaret `setup(log_experiment=True) → compare_models → save_model`, 5-fold CV, hold-out 25% | 14 алгоритмов; победитель **Random Forest** (CV accuracy 0.987, hold-out 0.960) |
| 3. Registry | Версия + метрики + теги в MLflow; gate; `Staging` | v1 (LDA) — Production; v2 (RF) прошла gate (0.960 ≥ 0.90 и ≥ Production 0.853) → **Staging** |
| 4. A/B | Flask: A = Production (v1), B = Staging (v2), `user_id % 100 < B%` | Доля B менялась на лету 30% → 50%: 210/90 и 150/150 запросов (ровно по правилу) |
| 5. Анализ | `src/ab_analysis.py`, DAG `iris_ab_decision` | **PROMOTE**: v2 → Production, v1 → Archived, роутер перезагружен |

## 2. Результаты A/B-теста (600 запросов, у всех есть ground truth)

| Метрика | A: v1 (LDA, Production) | B: v2 (Random Forest, Staging) |
|---|---|---|
| Запросов | 360 | 240 |
| Accuracy / Conversion rate | 0.842 | **0.975** |
| Precision (macro) | 0.896 | **0.976** |
| Recall (macro) | 0.836 | **0.976** |
| F1 (macro) | 0.830 | **0.976** |
| ROC-AUC (OvR) | 0.995 | 0.998 |
| Revenue / запрос (условн.) | 7.94 | **9.68** |

Confusion matrix (`reports/ab_confusion.png`): модель A почти идеальна на setosa и virginica, но **57 из 116 versicolor принимает за virginica** — типичный эффект covariate shift (у сдвинутых versicolor стали «длиннее лепестки»). У B ошибок 6 из 240.

**Статистическая значимость** (α = 0.05):
* χ² (верно/неверно): χ² = 27.24, **p = 1.8·10⁻⁷**
* Welch t-test по correctness: t = 6.13, p = 1.7·10⁻⁹; по revenue — тот же t (выручка линейно зависит от correctness)
* Δaccuracy (B − A) = **+13.3 п.п.**, 95% ДИ [+9.1; +17.6]

## 3. Вывод

Новую модель **можно переводить в Production**: она значимо (p ≪ 0.05) лучше по accuracy, не хуже по recall и выручке на запрос, объём выборки (360/240) выше порога 100 на вариант. Выигрыш объясним: Production-модель обучена на распределении до сдвига, AutoML-кандидат — на свежих данных. Оговорки: метрика ROC-AUC различается слабо (обе модели хорошо ранжируют, ошибаются на границе versicolor/virginica); latency B выше (≈7 мс против ≈3.5 мс — Random Forest тяжелее LDA), для реального сервиса это отдельный критерий; «Revenue всего» не сравнивается напрямую из-за разной доли трафика.

**Ограничения**: Iris крошечный, drift эмулирован, поток A/B строится из тех же 150 исходных строк (бутстрэп + шум), бизнес-метрики синтетические — поэтому абсолютные значения оптимистичны, а сам механизм (drift → retrain → Staging → A/B → Production) проверен end-to-end.

Воспроизведение: `make demo` (≈1 мин) — все цифры выше получаются детерминированно (фиксированные seed'ы).
