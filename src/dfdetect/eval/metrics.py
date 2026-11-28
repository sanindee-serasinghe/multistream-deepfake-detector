"""Binary metrics. Threshold 0.5, positive class fake (1).

Same definitions as ``legacy/src/metrics.py``. Video-level callers leave
``cm_labels`` at ``(0, 1)`` and ``count_key`` at ``num_videos``. Frame-level
callers pass ``count_key="num_samples"`` and ``cm_labels=None``.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    count_key: str = "num_videos",
    cm_labels: tuple[int, int] | None = (0, 1),
) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC, and the confusion matrix."""
    preds = (probs >= 0.5).astype(int)
    if cm_labels is None:
        cm = confusion_matrix(labels, preds)
    else:
        cm = confusion_matrix(labels, preds, labels=list(cm_labels))
    roc_auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        count_key: int(len(labels)),
    }
