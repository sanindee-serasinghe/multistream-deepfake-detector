"""Triple late-fusion evaluation: spatial + temporal + bg-ring (no retraining)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from checkpoint import load_checkpoint
from config import (
    MODELS_DIR,
    OUT_BG_DIR,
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
BG_RING_CKPT = MODELS_DIR / "bg_ring_best.pt"
OUTPUTS_DIR = output_dir("outputs_fusion_triple")

WEIGHT_STEP = 0.1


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
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def _load_checkpoint(model: nn.Module, ckpt_path: Path, device: torch.device) -> nn.Module:
    checkpoint = load_checkpoint(ckpt_path, device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


def load_baseline_model(device: torch.device) -> nn.Module:
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    return _load_checkpoint(model, BASELINE_CKPT, device)


def _resnet18_1logit() -> nn.Module:
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def load_temporal_model(device: torch.device) -> nn.Module:
    return _load_checkpoint(_resnet18_1logit(), TEMPORAL_CKPT, device)


def load_bg_ring_model(device: torch.device) -> nn.Module:
    return _load_checkpoint(_resnet18_1logit(), BG_RING_CKPT, device)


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

    return {vid: VideoScore(prob=float(np.mean(ps)), label=labels[vid]) for vid, ps in accum.items()}


def fuse_three_streams(
    spatial: Dict[str, VideoScore],
    temporal: Dict[str, VideoScore],
    bg_ring: Dict[str, VideoScore],
    w1: float,
    w2: float,
    w3: float,
) -> tuple[np.ndarray, np.ndarray, List[str]]:
    common = sorted(set(spatial.keys()) & set(temporal.keys()) & set(bg_ring.keys()))
    if len(common) == 0:
        raise RuntimeError("No overlapping video IDs across all three streams.")

    labels: List[int] = []
    fused: List[float] = []
    used_ids: List[str] = []
    for vid in common:
        s, t, b = spatial[vid], temporal[vid], bg_ring[vid]
        if not (s.label == t.label == b.label):
            continue
        fused_prob = w1 * s.prob + w2 * t.prob + w3 * b.prob
        labels.append(s.label)
        fused.append(float(fused_prob))
        used_ids.append(vid)

    return np.array(labels), np.array(fused), used_ids


def _weight_grid(step: float = 0.1) -> List[Tuple[float, float, float]]:
    ticks = np.arange(0.0, 1.0 + step / 2, step)
    combos: List[Tuple[float, float, float]] = []
    for w1, w2 in product(ticks, repeat=2):
        w3 = round(1.0 - w1 - w2, 4)
        if w3 < -1e-9:
            continue
        w3 = max(w3, 0.0)
        combos.append((round(w1, 2), round(w2, 2), round(w3, 2)))
    return combos


def tune_weights(
    spatial_val: Dict[str, VideoScore],
    temporal_val: Dict[str, VideoScore],
    bg_ring_val: Dict[str, VideoScore],
) -> tuple[Tuple[float, float, float], dict]:
    best_weights: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    best_f1 = -1.0
    best_metrics: dict | None = None

    for w1, w2, w3 in _weight_grid(WEIGHT_STEP):
        labels, probs, _ = fuse_three_streams(spatial_val, temporal_val, bg_ring_val, w1, w2, w3)
        if len(labels) == 0:
            continue
        metrics = compute_metrics(labels, probs)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_weights = (w1, w2, w3)
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError("Weight tuning failed — no valid fusion combinations found.")
    return best_weights, best_metrics


def main() -> None:
    set_seed(SEED)
    for ckpt in (BASELINE_CKPT, TEMPORAL_CKPT, BG_RING_CKPT):
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    device = select_device()

    baseline_val_loader = build_loader(Path(OUT_DATA_DIR) / "val", "faces")
    baseline_test_loader = build_loader(Path(OUT_DATA_DIR) / "test", "faces")
    temporal_val_loader = build_loader(Path(OUT_TEMPORAL_DIR) / "val", "diffs")
    temporal_test_loader = build_loader(Path(OUT_TEMPORAL_DIR) / "test", "diffs")
    bg_ring_val_loader = build_loader(Path(OUT_BG_DIR) / "val", "rings")
    bg_ring_test_loader = build_loader(Path(OUT_BG_DIR) / "test", "rings")

    print(
        "Loaded images | "
        f"baseline_test={len(baseline_test_loader.dataset)}, "
        f"temporal_test={len(temporal_test_loader.dataset)}, "
        f"bg_ring_test={len(bg_ring_test_loader.dataset)}"
    )

    baseline_model = load_baseline_model(device)
    temporal_model = load_temporal_model(device)
    bg_ring_model = load_bg_ring_model(device)

    spatial_val = infer_video_scores(baseline_model, baseline_val_loader, device)
    temporal_val = infer_video_scores(temporal_model, temporal_val_loader, device)
    bg_ring_val = infer_video_scores(bg_ring_model, bg_ring_val_loader, device)

    spatial_test = infer_video_scores(baseline_model, baseline_test_loader, device)
    temporal_test = infer_video_scores(temporal_model, temporal_test_loader, device)
    bg_ring_test = infer_video_scores(bg_ring_model, bg_ring_test_loader, device)

    s_val_ids = set(spatial_val.keys())
    t_val_ids = set(temporal_val.keys())
    b_val_ids = set(bg_ring_val.keys())
    s_test_ids = set(spatial_test.keys())
    t_test_ids = set(temporal_test.keys())
    b_test_ids = set(bg_ring_test.keys())

    print(f"Unique video IDs (val)  | spatial={len(s_val_ids)} temporal={len(t_val_ids)} bg_ring={len(b_val_ids)}")
    print(f"Unique video IDs (test) | spatial={len(s_test_ids)} temporal={len(t_test_ids)} bg_ring={len(b_test_ids)}")
    print(f"3-way overlap (val) : {len(s_val_ids & t_val_ids & b_val_ids)}")
    print(f"3-way overlap (test): {len(s_test_ids & t_test_ids & b_test_ids)}")

    print("Tuning weights on val split (grid step=0.1) ...")
    best_weights, val_metrics = tune_weights(spatial_val, temporal_val, bg_ring_val)
    w1, w2, w3 = best_weights

    test_labels, test_probs, fused_ids = fuse_three_streams(spatial_test, temporal_test, bg_ring_test, w1, w2, w3)
    test_metrics = compute_metrics(test_labels, test_probs)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    roc_path = OUTPUTS_DIR / "roc_curve.png"
    metrics_path = OUTPUTS_DIR / "metrics.json"

    cm = np.array(test_metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix(cm, cm_path, title="Triple Fusion Confusion Matrix")
    roc_auc_plot = save_roc_curve(test_labels, test_probs, roc_path, title="Triple Fusion ROC Curve")
    test_metrics["roc_auc_plot"] = float(roc_auc_plot)

    payload = {
        "best_weights": {"spatial": w1, "temporal": w2, "bg_ring": w3},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "num_videos_fused_test": int(len(test_labels)),
        "checkpoints": {
            "baseline": str(BASELINE_CKPT),
            "temporal": str(TEMPORAL_CKPT),
            "bg_ring": str(BG_RING_CKPT),
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== Triple Late Fusion (Video-level) ===")
    print(f"Best weights (val F1): spatial={w1:.2f}  temporal={w2:.2f}  bg_ring={w3:.2f}")
    print(
        "Val metrics  | "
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
    print(f"Videos fused (test): {len(test_labels)}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {roc_path}")
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
