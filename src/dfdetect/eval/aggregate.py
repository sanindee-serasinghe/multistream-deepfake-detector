"""Video-level scores: the mean of per-frame probabilities.

This is the aggregation in ``legacy/src/eval_fusion_triple.py``. The first
label seen for a video is kept. Frames are grouped with
``normalize_video_id``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class VideoScore:
    prob: float
    label: int


@torch.no_grad()
def infer_video_scores(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, VideoScore]:
    """Mean sigmoid probability per video. ``loader`` yields video ids."""
    accum: dict[str, list[float]] = {}
    labels: dict[str, int] = {}
    model.eval()
    for images, batch_labels, video_ids in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()
        batch_labels_np = batch_labels.long().cpu().numpy()
        for prob, label, video_id in zip(probs, batch_labels_np, video_ids):
            if video_id not in accum:
                accum[video_id] = []
                labels[video_id] = int(label)
            accum[video_id].append(float(prob))
    return {
        video_id: VideoScore(prob=float(np.mean(prob_list)), label=labels[video_id])
        for video_id, prob_list in accum.items()
    }


@torch.no_grad()
def infer_frame_scores(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Frame labels and sigmoid probabilities, in loader order."""
    all_labels: list[int] = []
    all_probs: list[float] = []
    model.eval()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.long().cpu().numpy().tolist())
    return np.array(all_labels), np.array(all_probs)
