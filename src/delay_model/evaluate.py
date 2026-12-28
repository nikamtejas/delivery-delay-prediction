from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # the last precision/recall pair has no threshold
    return float(thresholds[int(np.argmax(f1[:-1]))]) if len(thresholds) else 0.5


def classification_metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    single_class = len(np.unique(y_true)) < 2
    return {
        "roc_auc": float("nan") if single_class else round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "flagged_share": round(float(pred.mean()), 4),
    }


def bootstrap_ci(y_true, proba, metric=roc_auc_score, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95 % bootstrap interval for a ranking metric on the test set."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        scores.append(metric(y_true[idx], proba[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def bootstrap_diff_ci(
    y_true, proba_a, proba_b, metric=average_precision_score, n: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Point estimate and 95 % paired bootstrap interval of metric(a) - metric(b)."""
    rng = np.random.default_rng(seed)
    y_true, a, b = np.asarray(y_true), np.asarray(proba_a), np.asarray(proba_b)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        diffs.append(metric(y_true[idx], a[idx]) - metric(y_true[idx], b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = metric(y_true, a) - metric(y_true, b)
    return round(float(point), 4), round(float(lo), 4), round(float(hi), 4)
