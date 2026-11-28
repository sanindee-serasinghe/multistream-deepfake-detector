"""Train temporal inconsistency detector on frame-difference images."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import (
    IMG_SIZE,
    MODELS_DIR,
    SEED,
    TEMPORAL_BATCH_SIZE,
    TEMPORAL_EPOCHS,
    TEMPORAL_LR,
    TEMPORAL_TRAIN_DIR,
    TEMPORAL_VAL_DIR,
    output_dir,
    set_seed,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_PATH = MODELS_DIR / "temporal_best.pt"
OUTPUTS_DIR = output_dir("outputs_temporal")
CURVES_PATH = OUTPUTS_DIR / "train_curves.png"


class TemporalDiffDataset(Dataset):
    """Dataset for folder structure: {split}/{real|fake}/diffs/*.jpg."""

    def __init__(self, split_dir: str, transform: transforms.Compose) -> None:
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        for class_name, label in [("real", 0), ("fake", 1)]:
            class_dir = Path(split_dir) / class_name / "diffs"
            if not class_dir.exists():
                continue
            image_paths = sorted(
                [p for p in class_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            )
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


def build_loaders() -> tuple[DataLoader, DataLoader]:
    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_tfms = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    train_ds = TemporalDiffDataset(TEMPORAL_TRAIN_DIR, train_tfms)
    val_ds = TemporalDiffDataset(TEMPORAL_VAL_DIR, val_tfms)

    loader_kwargs = {
        "batch_size": TEMPORAL_BATCH_SIZE,
        "num_workers": 2,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def build_model(device: torch.device) -> nn.Module:
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    except AttributeError:
        model = models.resnet18(pretrained=True)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    model.to(device)
    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.long().cpu().numpy().tolist())

    loss_epoch = running_loss / len(loader.dataset)
    acc_epoch = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    return loss_epoch, acc_epoch


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.long().cpu().numpy().tolist())

    loss_epoch = running_loss / len(loader.dataset)
    acc_epoch = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    f1_epoch = f1_score(all_labels, all_preds, zero_division=0)
    return loss_epoch, acc_epoch, float(f1_epoch)


def save_curves(
    train_losses: list[float],
    val_losses: list[float],
    train_accs: list[float],
    val_accs: list[float],
) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_losses, label="train_loss")
    axes[0].plot(epochs, val_losses, label="val_loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Temporal Training Loss")
    axes[0].legend()

    axes[1].plot(epochs, train_accs, label="train_acc")
    axes[1].plot(epochs, val_accs, label="val_acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Temporal Training Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(CURVES_PATH, dpi=200)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = build_loaders()
    print(f"Train temporal samples: {len(train_loader.dataset)}")
    print(f"Val temporal samples: {len(val_loader.dataset)}")

    model = build_model(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TEMPORAL_LR)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []

    for epoch in range(1, TEMPORAL_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, va_f1 = validate(model, val_loader, criterion, device)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        print(
            f"Epoch {epoch:02d}/{TEMPORAL_EPOCHS} | "
            f"train_loss: {tr_loss:.4f} train_acc: {tr_acc:.4f} | "
            f"val_loss: {va_loss:.4f} val_acc: {va_acc:.4f} val_f1: {va_f1:.4f}"
        )

        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_f1": best_f1,
                    "epoch": epoch,
                    "arch": "resnet18",
                },
                MODEL_PATH,
            )
            print(f"Saved best temporal checkpoint: {MODEL_PATH} (val_f1={best_f1:.4f})")

    save_curves(train_losses, val_losses, train_accs, val_accs)
    print(f"Saved training curves: {CURVES_PATH}")
    print(f"Training complete. Best val_f1={best_f1:.4f}")


if __name__ == "__main__":
    main()
