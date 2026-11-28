"""Metric helpers against sklearn, on tiny arrays. No dataset."""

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

from metrics import compute_metrics


def _assert_matches_sklearn(labels: list[int], probs: list[float]) -> None:
    label_arr = np.asarray(labels)
    prob_arr = np.asarray(probs, dtype=float)
    got = compute_metrics(label_arr, prob_arr)
    preds = (prob_arr >= 0.5).astype(int)

    assert got["accuracy"] == accuracy_score(label_arr, preds)
    assert got["precision"] == precision_score(label_arr, preds, zero_division=0)
    assert got["recall"] == recall_score(label_arr, preds, zero_division=0)
    assert got["f1"] == f1_score(label_arr, preds, zero_division=0)
    if len(np.unique(label_arr)) > 1:
        assert got["roc_auc"] == roc_auc_score(label_arr, prob_arr)
    else:
        assert got["roc_auc"] == 0.0
    expected_cm = confusion_matrix(label_arr, preds, labels=[0, 1])
    assert got["confusion_matrix"] == expected_cm.tolist()
    assert got["num_videos"] == len(labels)


def test_mixed_predictions() -> None:
    _assert_matches_sklearn([0, 0, 1, 1, 1, 0], [0.1, 0.6, 0.7, 0.2, 0.9, 0.4])


def test_perfect_and_threshold_boundary() -> None:
    # 0.5 is predicted fake, matching ``probs >= 0.5``.
    _assert_matches_sklearn([0, 1, 0, 1], [0.1, 0.5, 0.49, 1.0])


def test_zero_division_when_nothing_is_predicted_fake() -> None:
    _assert_matches_sklearn([0, 1, 1], [0.1, 0.2, 0.4])


def test_single_class_auc_is_zero() -> None:
    _assert_matches_sklearn([1, 1, 1], [0.2, 0.8, 0.6])


def test_frame_level_count_key_and_unfixed_confusion_matrix() -> None:
    labels = np.array([0, 0])
    probs = np.array([0.2, 0.8])
    got = compute_metrics(labels, probs, count_key="num_samples", cm_labels=None)
    preds = (probs >= 0.5).astype(int)

    assert "num_samples" in got
    assert "num_videos" not in got
    assert got["num_samples"] == 2
    assert got["confusion_matrix"] == confusion_matrix(labels, preds).tolist()
    assert got["accuracy"] == accuracy_score(labels, preds)
