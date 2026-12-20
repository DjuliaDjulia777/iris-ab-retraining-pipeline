# MLflow Registry: `iris_classifier`

| Версия | Стадия | Алгоритм | holdout acc | cv acc | gate |
|---|---|---|---|---|---|
| v1 | Archived | Linear Discriminant Analysis | 1.0000 | 0.9731 | — |
| v2 | Production | Random Forest Classifier | 0.9600 | 0.9867 | passed |

Эксперимент `iris_automl`: **32 запусков** (PyCaret логирует каждую модель из compare_models + наши register-запуски).

Алиасы: champion→v2