"""Evaluate temporal inconsistency detector on test diff images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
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
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from checkpoint import load_checkpoint
from config import (
    IMG_SIZE,
    MODELS_DIR,
    SEED,
    TEMPORAL_BATCH_SIZE,
    TEMPORAL_TEST_DIR,
    output_dir,
    set_seed,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_PATH = MODELS_DIR / "temporal_best.pt"
OUTPUTS_DIR = output_dir("outputs_temporal")


class TemporalDiffDataset(Dataset):
    """Dataset for folder structure: {split}/{real|fake}/diffs/*.jpg."""

    def __init__(self, split_dir: str, transform: transforms.Compose) -> None:
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        for class_name, label in [("real", 0), ("fake", 1)]:
            class_dir = Path(split_dir) / class_name / "diffs"
            if not class_dir.exists():
                continue
            image_paths = sorted([p for p in class_dir.rglob("*.jpg")])
            self.samples.extend([(p, label) for p in image_paths])

        if len(self.samples) == 0:
            raise RuntimeError(f"No temporal diff images found under: {split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, torch.tensor(float(label), dtype=torch.float32)


def build_loader() -> DataLoader:
    tfms = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    ds = TemporalDiffDataset(TEMPORAL_TEST_DIR, tfms)
    return DataLoader(
        ds,
        batch_size=TEMPORAL_BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def count_test_samples(split_dir: str) -> tuple[int, int, int]:
    root = Path(split_dir)
    real_count = sum(1 for _ in (root / "real" / "diffs").rglob("*.jpg"))
    fake_count = sum(1 for _ in (root / "fake" / "diffs").rglob("*.jpg"))
    return real_count + fake_count, real_count, fake_count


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


def save_confusion_matrix(cm: np.ndarray, path: Path) -> None:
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
        title="Temporal Confusion Matrix",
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
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_roc_curve(labels: np.ndarray, probs: np.ndarray, path: Path) -> float:
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Temporal ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return float(roc_auc)


def main() -> None:
    set_seed(SEED)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Temporal checkpoint not found: {MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_loader()
    total_samples, real_samples, fake_samples = count_test_samples(TEMPORAL_TEST_DIR)
    print(
        f"Loaded temporal test samples from disk: total={total_samples}, "
        f"real={real_samples}, fake={fake_samples}, root={TEMPORAL_TEST_DIR}"
    )
    model = build_model(device)

    labels, probs = infer(model, loader, device)
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    roc_auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0
    cm = confusion_matrix(labels, preds)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    roc_path = OUTPUTS_DIR / "roc_curve.png"
    metrics_path = OUTPUTS_DIR / "metrics.json"

    save_confusion_matrix(cm, cm_path)
    roc_auc_plot = save_roc_curve(labels, probs, roc_path)

    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "roc_auc_plot": float(roc_auc_plot),
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(labels)),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== Temporal Test Metrics ===")
    print(f"Samples   : {len(labels)}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1        : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {roc_path}")
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
