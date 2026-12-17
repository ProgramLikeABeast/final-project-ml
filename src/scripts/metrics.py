"""Classification evaluation metrics matching the CS 6140 proposal."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Accuracy, Balanced Accuracy, Brier Score, Log Loss, ROC-AUC, and Confusion Matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    yhat = np.asarray(y_pred, dtype=np.int64) if y_pred is not None else (yp >= threshold).astype(np.int64)

    cm = confusion_matrix(yt, yhat, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    eps_prob = np.clip(yp, 1e-7, 1.0 - 1e-7)
    roc_auc: float | None = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else None

    return {
        "num_samples": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yhat)),
        "brier_score": float(brier_score_loss(yt, yp)),
        "log_loss": float(log_loss(yt, eps_prob, labels=[0, 1])),
        "roc_auc": roc_auc,
        "true_up_rate": float(yt.mean()) if len(yt) > 0 else 0.0,
        "pred_up_rate": float(yhat.mean()) if len(yhat) > 0 else 0.0,
        "mean_pred_prob": float(yp.mean()) if len(yp) > 0 else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def compute_yearly_metrics(
    years: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Compute classification metrics grouped by calendar year."""
    years_arr = np.asarray(years, dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    yhat = np.asarray(y_pred, dtype=np.int64) if y_pred is not None else None

    out: dict[str, dict[str, Any]] = {}
    for year in sorted(np.unique(years_arr).tolist()):
        mask = years_arr == year
        out[str(int(year))] = compute_classification_metrics(
            y_true=yt[mask],
            y_prob=yp[mask],
            y_pred=yhat[mask] if yhat is not None else None,
            threshold=threshold,
        )
    return out
