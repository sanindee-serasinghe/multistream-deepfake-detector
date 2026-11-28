"""Shared binary metrics and the confusion-matrix / ROC figures.

Threshold is 0.5 and the positive class is fake (1), as in the eval scripts.
Plot titles stay per script so the saved figures keep their original headings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    count_key: str = "num_videos",
    cm_labels: tuple[int, int] | None = (0, 1),
) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC, and the confusion matrix.

    Video-level callers leave ``cm_labels`` at ``(0, 1)`` and ``count_key``
    at ``num_videos``. Frame-level callers pass ``count_key="num_samples"``
    and ``cm_labels=None``, which is ``confusion_matrix`` with no fixed
    label list.
    """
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


def save_confusion_matrix(cm: np.ndarray, out_path: Path, title: str) -> None:
    """Write the 2-class confusion matrix figure used by every eval script."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=["real", "fake"],
        yticklabels=["real", "fake"],
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_roc_curve(labels: np.ndarray, probs: np.ndarray, out_path: Path, title: str) -> float:
    """Write the ROC figure and return its AUC, matching the eval scripts."""
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return float(roc_auc)
