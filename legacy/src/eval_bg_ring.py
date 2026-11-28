"""Evaluate background-ring detector on test split."""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from checkpoint import load_checkpoint
from config import (
    BG_BATCH_SIZE,
    BG_TEST_DIR,
    MODELS_DIR,
    SEED,
    output_dir,
    set_seed,
)
from data_utils import ImageFolderDataset, eval_transforms, select_device
from metrics import compute_metrics, save_confusion_matrix, save_roc_curve

MODEL_PATH = MODELS_DIR / "bg_ring_best.pt"
OUTPUTS_DIR = output_dir("outputs_bg_ring")


def build_loader() -> DataLoader:
    dataset = ImageFolderDataset(
        BG_TEST_DIR,
        eval_transforms(),
        subdir="rings",
        empty_message=f"No background-ring test images found under: {BG_TEST_DIR}",
    )
    return DataLoader(
        dataset,
        batch_size=BG_BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def build_model(device: torch.device) -> nn.Module:
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 1)

    checkpoint = load_checkpoint(MODEL_PATH, device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def infer(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    all_labels: list[int] = []
    all_probs: list[float] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_probs.extend(probs.tolist())
        all_labels.extend(labels.long().cpu().numpy().tolist())

    return np.array(all_labels), np.array(all_probs)


def main() -> None:
    set_seed(SEED)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    device = select_device()
    loader = build_loader()
    print(f"Loaded BG ring test samples: {len(loader.dataset)} from {BG_TEST_DIR}")
    model = build_model(device)

    labels, probs = infer(model, loader, device)
    scored = compute_metrics(labels, probs, count_key="num_samples", cm_labels=None)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    roc_path = OUTPUTS_DIR / "roc_curve.png"
    metrics_path = OUTPUTS_DIR / "metrics.json"

    cm = np.array(scored["confusion_matrix"])
    save_confusion_matrix(cm, cm_path, title="BG Ring Confusion Matrix")
    roc_auc_plot = save_roc_curve(labels, probs, roc_path, title="BG Ring ROC Curve")
    metrics = {
        "accuracy": scored["accuracy"],
        "precision": scored["precision"],
        "recall": scored["recall"],
        "f1": scored["f1"],
        "roc_auc": scored["roc_auc"],
        "roc_auc_plot": float(roc_auc_plot),
        "confusion_matrix": scored["confusion_matrix"],
        "num_samples": scored["num_samples"],
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== BG Ring Test Metrics ===")
    print(f"Samples   : {len(labels)}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1        : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {roc_path}")
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
