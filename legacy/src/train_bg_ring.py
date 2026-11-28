"""Train background-ring detector on face-masked context images."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import models

from config import (
    BG_BATCH_SIZE,
    BG_EPOCHS,
    BG_LR,
    BG_TRAIN_DIR,
    BG_VAL_DIR,
    MODELS_DIR,
    SEED,
    output_dir,
    set_seed,
)
from data_utils import ImageFolderDataset, eval_transforms, select_device, train_transforms

MODEL_PATH = MODELS_DIR / "bg_ring_best.pt"
OUTPUTS_DIR = output_dir("outputs_bg_ring")
CURVES_PATH = OUTPUTS_DIR / "train_curves.png"


def build_loaders() -> tuple[DataLoader, DataLoader]:
    train_ds = ImageFolderDataset(
        BG_TRAIN_DIR,
        train_transforms(),
        subdir="rings",
        empty_message=f"No background-ring images found under: {BG_TRAIN_DIR}",
    )
    val_ds = ImageFolderDataset(
        BG_VAL_DIR,
        eval_transforms(),
        subdir="rings",
        empty_message=f"No background-ring images found under: {BG_VAL_DIR}",
    )

    kwargs = {
        "batch_size": BG_BATCH_SIZE,
        "num_workers": 2,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=True, **kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **kwargs)
    return train_loader, val_loader


def build_model(device: torch.device) -> nn.Module:
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    except AttributeError:
        model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 1)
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
        preds = (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.long().cpu().numpy().tolist())

    return running_loss / len(loader.dataset), float(np.mean(np.array(all_preds) == np.array(all_labels)))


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
        preds = (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.long().cpu().numpy().tolist())

    val_loss = running_loss / len(loader.dataset)
    val_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    val_f1 = f1_score(all_labels, all_preds, zero_division=0)
    return val_loss, val_acc, float(val_f1)


def save_curves(train_losses: list[float], val_losses: list[float], train_accs: list[float], val_accs: list[float]) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_losses, label="train_loss")
    axes[0].plot(epochs, val_losses, label="val_loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("BG Ring Training Loss")
    axes[0].legend()

    axes[1].plot(epochs, train_accs, label="train_acc")
    axes[1].plot(epochs, val_accs, label="val_acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("BG Ring Training Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(CURVES_PATH, dpi=200)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    device = select_device()
    print(f"Device: {device}")

    train_loader, val_loader = build_loaders()
    print(f"Train bg-ring samples: {len(train_loader.dataset)}")
    print(f"Val bg-ring samples: {len(val_loader.dataset)}")

    model = build_model(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=BG_LR)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []

    for epoch in range(1, BG_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, va_f1 = validate(model, val_loader, criterion, device)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        print(
            f"Epoch {epoch:02d}/{BG_EPOCHS} | "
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
            print(f"Saved best checkpoint: {MODEL_PATH} (val_f1={best_f1:.4f})")

    save_curves(train_losses, val_losses, train_accs, val_accs)
    print(f"Saved training curves: {CURVES_PATH}")
    print(f"Training complete. Best val_f1={best_f1:.4f}")


if __name__ == "__main__":
    main()
