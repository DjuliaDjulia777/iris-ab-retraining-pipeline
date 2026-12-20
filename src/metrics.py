"""Общие функции метрик классификации (используются в gate, регистрации и A/B-анализе)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def classification_metrics(y_true, y_pred, proba=None, labels=(0, 1, 2)) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0, labels=list(labels))),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0, labels=list(labels))),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=list(labels))),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(labels)).tolist(),
        "roc_auc_ovr": None,
    }
    if proba is not None and len(np.unique(y_true)) == len(labels):
        try:
            out["roc_auc_ovr"] = float(roc_auc_score(y_true, np.asarray(proba), multi_class="ovr",
                                                     average="macro", labels=list(labels)))
        except ValueError:
            pass
    return out
