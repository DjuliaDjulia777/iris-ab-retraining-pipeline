# Отчёт A/B-теста

| Метрика | A (Production) | B (Staging) |
|---|---|---|
| Запросов с feedback | 360 | 240 |
| Версия модели | 1 | 2 |
| Accuracy | 0.8417 | 0.9750 |
| Precision (macro) | 0.8962 | 0.9763 |
| Recall (macro) | 0.8362 | 0.9763 |
| F1 (macro) | 0.8299 | 0.9762 |
| ROC-AUC (OvR) | 0.9949 | 0.9984 |
| Conversion rate | 0.8417 | 0.9750 |
| Revenue / запрос | 7.9417 | 9.6750 |
| Revenue всего | 2859.0000 | 2322.0000 |
| Ср. уверенность | 0.9639 | 0.9703 |
| Ср. latency, мс | 3.4686 | 7.2854 |

## Статистическая значимость

- chi-square (верно/неверно): chi2=27.241, **p=1.796e-07**
- Welch t-test по correctness: t=6.129, p=1.736e-09
- Welch t-test по revenue: t=6.129, p=1.736e-09
- Δaccuracy (B−A) = +0.1333, 95% ДИ [+0.0907; +0.1760]
- alpha = 0.05

## Решение: **PROMOTE**

B значимо лучше A по accuracy, не хуже по recall и выручке

![confusion](ab_confusion.png)

![metrics](ab_metrics.png)