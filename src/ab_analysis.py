"""Этап 5. Анализ A/B: ML-метрики, статистическая значимость, бизнес-метрики, решение.

Join логов: requests.csv (предсказания) + feedback.csv (истинные метки приходят позже —
как в реальности, где ground truth доезжает с задержкой).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .metrics import classification_metrics


def load_joined() -> pd.DataFrame:
    req = pd.read_csv(C.REQUESTS_LOG)
    fb = pd.read_csv(C.FEEDBACK_LOG).drop_duplicates("request_id", keep="last")
    df = req.merge(fb[["request_id", "true_label"]], on="request_id", how="inner")
    df["correct"] = (df["prediction"] == df["true_label"]).astype(int)
    df["revenue"] = np.where(df["correct"] == 1, C.REVENUE_CORRECT, C.REVENUE_WRONG)
    return df


def _variant_metrics(d: pd.DataFrame) -> dict:
    proba = d[[c for c in d.columns if c.startswith("proba_")]].to_numpy()
    m = classification_metrics(d["true_label"], d["prediction"], proba)
    m.update({
        "conversion_rate": float(d["correct"].mean()),
        "revenue_total": float(d["revenue"].sum()),
        "revenue_per_request": float(d["revenue"].mean()),
        "avg_confidence": float(proba.max(axis=1).mean()),
        "avg_latency_ms": float(d["latency_ms"].mean()),
        "model_versions": sorted(d["model_version"].astype(str).unique().tolist()),
    })
    return m


def analyze() -> dict:
    df = load_joined()
    a, b = df[df.variant == "A"], df[df.variant == "B"]
    res = {"n_requests_with_feedback": int(len(df)), "n_A": int(len(a)), "n_B": int(len(b))}
    if len(a) == 0 or len(b) == 0:
        res["decision"] = "INCONCLUSIVE"
        res["reason"] = "нет данных по одному из вариантов"
        return res
    res["A"], res["B"] = _variant_metrics(a), _variant_metrics(b)

    # --- статистика ---
    table = np.array([[a.correct.sum(), len(a) - a.correct.sum()],
                      [b.correct.sum(), len(b) - b.correct.sum()]])
    chi2, p_chi, _, expected = stats.chi2_contingency(table, correction=False)
    test_name = "chi-square"
    if (expected < 5).any():  # условия применимости chi² нарушены -> точный тест Фишера
        _, p_chi = stats.fisher_exact(table)
        test_name = "fisher-exact (ожидаемые частоты < 5)"
    t_acc = stats.ttest_ind(b.correct, a.correct, equal_var=False)
    t_rev = stats.ttest_ind(b.revenue, a.revenue, equal_var=False)
    diff = b.correct.mean() - a.correct.mean()
    se = np.sqrt(a.correct.var(ddof=1) / len(a) + b.correct.var(ddof=1) / len(b))
    res["stats"] = {
        "categorical_test": test_name, "chi2": float(chi2), "p_value_correctness": float(p_chi),
        "t_test_correctness": {"t": float(t_acc.statistic), "p_value": float(t_acc.pvalue)},
        "t_test_revenue": {"t": float(t_rev.statistic), "p_value": float(t_rev.pvalue)},
        "accuracy_diff_B_minus_A": float(diff),
        "accuracy_diff_95ci": [float(diff - 1.96 * se), float(diff + 1.96 * se)],
        "alpha": C.ALPHA,
    }

    # --- решение ---
    enough = len(a) >= C.MIN_SAMPLES_PER_VARIANT and len(b) >= C.MIN_SAMPLES_PER_VARIANT
    significant = p_chi < C.ALPHA
    better = (res["B"]["accuracy"] > res["A"]["accuracy"] and res["B"]["recall_macro"] >= res["A"]["recall_macro"]
              and res["B"]["revenue_per_request"] >= res["A"]["revenue_per_request"])
    if not enough:
        decision, reason = "INCONCLUSIVE", f"мало данных (< {C.MIN_SAMPLES_PER_VARIANT} на вариант) — продолжить тест"
    elif significant and better:
        decision, reason = "PROMOTE", "B значимо лучше A по accuracy, не хуже по recall и выручке"
    elif significant and res["B"]["accuracy"] < res["A"]["accuracy"]:
        decision, reason = "REJECT", "B значимо хуже A"
    else:
        decision, reason = "INCONCLUSIVE", "различие не значимо (p >= alpha) — продолжить тест"
    res["decision"], res["reason"] = decision, reason

    (C.REPORTS_DIR / "ab_report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    _plots(res)
    _markdown(res)
    return res


def _plots(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, v in zip(axes, ("A", "B")):
        cm = np.array(res[v]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, int(val), ha="center", va="center", color="white" if val > cm.max() / 2 else "black")
        ax.set_xticks(range(3), C.CLASS_NAMES, rotation=30)
        ax.set_yticks(range(3), C.CLASS_NAMES)
        ax.set_title(f"{v}: acc={res[v]['accuracy']:.3f} (n={res[v]['n']})")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.tight_layout(); plt.savefig(C.REPORTS_DIR / "ab_confusion.png", dpi=130); plt.close()

    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"]
    x = np.arange(len(keys))
    plt.figure(figsize=(7.5, 3.8))
    plt.bar(x - 0.2, [res["A"][k] or 0 for k in keys], 0.4, label="A (Production)")
    plt.bar(x + 0.2, [res["B"][k] or 0 for k in keys], 0.4, label="B (Staging)")
    plt.xticks(x, keys, rotation=20); plt.ylim(0, 1.05); plt.legend(); plt.title("A vs B")
    plt.tight_layout(); plt.savefig(C.REPORTS_DIR / "ab_metrics.png", dpi=130); plt.close()


def _markdown(res: dict) -> None:
    A, B, S = res["A"], res["B"], res["stats"]
    f = lambda x: "—" if x is None else f"{x:.4f}"
    rows = [("Запросов с feedback", A["n"], B["n"]), ("Версия модели", ",".join(A["model_versions"]), ",".join(B["model_versions"]))]
    for k, n in [("accuracy", "Accuracy"), ("precision_macro", "Precision (macro)"), ("recall_macro", "Recall (macro)"),
                 ("f1_macro", "F1 (macro)"), ("roc_auc_ovr", "ROC-AUC (OvR)"), ("conversion_rate", "Conversion rate"),
                 ("revenue_per_request", "Revenue / запрос"), ("revenue_total", "Revenue всего"),
                 ("avg_confidence", "Ср. уверенность"), ("avg_latency_ms", "Ср. latency, мс")]:
        rows.append((n, f(A[k]), f(B[k])))
    md = ["# Отчёт A/B-теста", "", "| Метрика | A (Production) | B (Staging) |", "|---|---|---|"]
    md += [f"| {n} | {a} | {b} |" for n, a, b in rows]
    md += ["", "## Статистическая значимость", "",
           f"- {S['categorical_test']} (верно/неверно): chi2={S['chi2']:.3f}, **p={S['p_value_correctness']:.4g}**",
           f"- Welch t-test по correctness: t={S['t_test_correctness']['t']:.3f}, p={S['t_test_correctness']['p_value']:.4g}",
           f"- Welch t-test по revenue: t={S['t_test_revenue']['t']:.3f}, p={S['t_test_revenue']['p_value']:.4g}",
           f"- Δaccuracy (B−A) = {S['accuracy_diff_B_minus_A']:+.4f}, 95% ДИ [{S['accuracy_diff_95ci'][0]:+.4f}; {S['accuracy_diff_95ci'][1]:+.4f}]",
           f"- alpha = {S['alpha']}", "", f"## Решение: **{res['decision']}**", "", res["reason"], "",
           "![confusion](ab_confusion.png)", "", "![metrics](ab_metrics.png)"]
    (C.REPORTS_DIR / "ab_report.md").write_text("\n".join(md), encoding="utf-8")
