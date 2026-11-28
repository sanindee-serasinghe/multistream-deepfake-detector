"""Late-fusion evaluation for spatial + temporal models (no retraining)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from checkpoint import load_checkpoint
from config import (
    MODELS_DIR,
    OUT_DATA_DIR,
    OUT_TEMPORAL_DIR,
    SEED,
    output_dir,
    set_seed,
)
from data_utils import ImageFolderDataset, eval_transforms, select_device
from metrics import compute_metrics, save_confusion_matrix, save_roc_curve

BASELINE_CKPT = MODELS_DIR / "baseline_best.pt"
TEMPORAL_CKPT = MODELS_DIR / "temporal_best.pt"
OUTPUTS_DIR = output_dir("outputs_fusion")


@dataclass
class VideoScore:
    prob: float
    label: int


def build_loader(split_root: Path, image_subdir: str, batch_size: int = 32) -> DataLoader:
    dataset = ImageFolderDataset(
        split_root,
        eval_transforms(),
        subdir=image_subdir,
        empty_message=f"No JPG files found in {split_root} under '{image_subdir}' folders.",
        with_video_id=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    return loader


def load_baseline_model(device: torch.device) -> nn.Module:
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    checkpoint = load_checkpoint(BASELINE_CKPT, device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


def load_temporal_model(device: torch.device) -> nn.Module:
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 1)

    checkpoint = load_checkpoint(TEMPORAL_CKPT, device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def infer_video_scores(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, VideoScore]:
    accum: Dict[str, List[float]] = {}
    labels: Dict[str, int] = {}

    for images, batch_labels, video_ids in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()
        batch_labels_np = batch_labels.long().cpu().numpy()

        for p, y, vid in zip(probs, batch_labels_np, video_ids):
            if vid not in accum:
                accum[vid] = []
                labels[vid] = int(y)
            accum[vid].append(float(p))

    video_scores: Dict[str, VideoScore] = {}
    for vid, probs_list in accum.items():
        video_scores[vid] = VideoScore(prob=float(np.mean(probs_list)), label=labels[vid])
    return video_scores


def fuse_streams(
    spatial_scores: Dict[str, VideoScore],
    temporal_scores: Dict[str, VideoScore],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, List[str]]:
    common_video_ids = sorted(set(spatial_scores.keys()).intersection(temporal_scores.keys()))
    if len(common_video_ids) == 0:
        raise RuntimeError("No overlapping video IDs found between spatial and temporal streams.")

    labels: List[int] = []
    fused_probs: List[float] = []
    for vid in common_video_ids:
        s = spatial_scores[vid]
        t = temporal_scores[vid]
        if s.label != t.label:
            continue
        fused_prob = alpha * s.prob + (1.0 - alpha) * t.prob
        labels.append(s.label)
        fused_probs.append(float(fused_prob))

    return np.array(labels), np.array(fused_probs), common_video_ids


def tune_alpha(
    spatial_val: Dict[str, VideoScore],
    temporal_val: Dict[str, VideoScore],
) -> tuple[float, dict]:
    best_alpha = 0.0
    best_metrics: dict | None = None
    best_f1 = -1.0

    for alpha in np.arange(0.0, 1.01, 0.1):
        labels, probs, _ = fuse_streams(spatial_val, temporal_val, alpha=float(alpha))
        metrics = compute_metrics(labels, probs)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_alpha = float(alpha)
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError("Alpha tuning failed due to empty validation fusion set.")
    return best_alpha, best_metrics


def main() -> None:
    set_seed(SEED)
    if not BASELINE_CKPT.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {BASELINE_CKPT}")
    if not TEMPORAL_CKPT.exists():
        raise FileNotFoundError(f"Temporal checkpoint not found: {TEMPORAL_CKPT}")

    device = select_device()

    baseline_val_root = Path(OUT_DATA_DIR) / "val"
    baseline_test_root = Path(OUT_DATA_DIR) / "test"
    temporal_val_root = Path(OUT_TEMPORAL_DIR) / "val"
    temporal_test_root = Path(OUT_TEMPORAL_DIR) / "test"

    baseline_val_loader = build_loader(baseline_val_root, image_subdir="faces")
    baseline_test_loader = build_loader(baseline_test_root, image_subdir="faces")
    temporal_val_loader = build_loader(temporal_val_root, image_subdir="diffs")
    temporal_test_loader = build_loader(temporal_test_root, image_subdir="diffs")

    print(
        "Loaded test samples from disk | "
        f"baseline={len(baseline_test_loader.dataset)} images, "
        f"temporal={len(temporal_test_loader.dataset)} images"
    )

    baseline_model = load_baseline_model(device)
    temporal_model = load_temporal_model(device)

    spatial_val = infer_video_scores(baseline_model, baseline_val_loader, device)
    temporal_val = infer_video_scores(temporal_model, temporal_val_loader, device)
    spatial_test = infer_video_scores(baseline_model, baseline_test_loader, device)
    temporal_test = infer_video_scores(temporal_model, temporal_test_loader, device)

    spatial_val_ids = set(spatial_val.keys())
    temporal_val_ids = set(temporal_val.keys())
    spatial_test_ids = set(spatial_test.keys())
    temporal_test_ids = set(temporal_test.keys())
    print(
        f"Unique spatial video IDs | val={len(spatial_val_ids)} test={len(spatial_test_ids)}"
    )
    print(
        f"Unique temporal video IDs | val={len(temporal_val_ids)} test={len(temporal_test_ids)}"
    )
    print(
        f"Overlap video IDs | val={len(spatial_val_ids.intersection(temporal_val_ids))} "
        f"test={len(spatial_test_ids.intersection(temporal_test_ids))}"
    )

    best_alpha, val_metrics = tune_alpha(spatial_val, temporal_val)

    test_labels, test_probs, fused_video_ids = fuse_streams(spatial_test, temporal_test, alpha=best_alpha)
    test_metrics = compute_metrics(test_labels, test_probs)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    roc_path = OUTPUTS_DIR / "roc_curve.png"
    metrics_path = OUTPUTS_DIR / "metrics.json"

    cm = np.array(test_metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix(cm, cm_path, title="Late Fusion Confusion Matrix")
    roc_auc_plot = save_roc_curve(test_labels, test_probs, roc_path, title="Late Fusion ROC Curve")
    test_metrics["roc_auc_plot"] = float(roc_auc_plot)

    payload = {
        "best_alpha": best_alpha,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "num_videos_fused": int(len(test_labels)),
        "num_common_video_ids_test": int(len(fused_video_ids)),
        "checkpoints": {
            "baseline": str(BASELINE_CKPT),
            "temporal": str(TEMPORAL_CKPT),
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== Late Fusion (Video-level) ===")
    print(f"Best alpha (val F1): {best_alpha:.1f}")
    print(
        "Val metrics | "
        f"acc={val_metrics['accuracy']:.4f} "
        f"prec={val_metrics['precision']:.4f} "
        f"rec={val_metrics['recall']:.4f} "
        f"f1={val_metrics['f1']:.4f} "
        f"auc={val_metrics['roc_auc']:.4f} "
        f"videos={val_metrics['num_videos']}"
    )
    print(
        "Test metrics | "
        f"acc={test_metrics['accuracy']:.4f} "
        f"prec={test_metrics['precision']:.4f} "
        f"rec={test_metrics['recall']:.4f} "
        f"f1={test_metrics['f1']:.4f} "
        f"auc={test_metrics['roc_auc']:.4f} "
        f"videos={test_metrics['num_videos']}"
    )
    print(f"Number of videos fused (test): {len(test_labels)}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {roc_path}")
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
