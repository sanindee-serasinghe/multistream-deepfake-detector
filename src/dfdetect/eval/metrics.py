"""Binary metrics. Threshold 0.5, positive class fake (1).

Same definitions as ``legacy/src/metrics.py``. Video-level callers leave
``cm_labels`` at ``(0, 1)`` and ``count_key`` at ``num_videos``. Frame-level
callers pass ``count_key="num_samples"`` and ``cm_labels=None``.

``wilson_interval`` is the 95% interval used in ``docs/results.md`` for the
reported 58/60 test accuracy. It is computed here. It is not a notebook output.
"""

from __future__ import annotations

import math
from statistics import NormalDist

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


def wilson_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    No continuity correction. For ``successes`` out of ``trials`` and central
    confidence ``confidence``, let ``p = successes / trials`` and let ``z`` be
    the standard-normal quantile at ``(1 + confidence) / 2``
    (``statistics.NormalDist().inv_cdf``). Then

        denom = 1 + z**2 / trials
        centre = (p + z**2 / (2 * trials)) / denom
        half = z * sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom

    and the interval is ``(centre - half, centre + half)``.
    """
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise TypeError("successes and trials must be integers, not bool.")
    if not isinstance(successes, int) or not isinstance(trials, int):
        raise TypeError("successes and trials must be integers.")
    if trials <= 0:
        raise ValueError("trials must be positive.")
    if not 0 <= successes <= trials:
        raise ValueError("successes must lie between 0 and trials.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError("confidence must be a float in (0, 1).")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1.")

    z = NormalDist().inv_cdf(0.5 + float(confidence) / 2.0)
    proportion = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    centre = (proportion + z2 / (2.0 * trials)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / trials + z2 / (4.0 * trials * trials))
        / denominator
    )
    return centre - half, centre + half
