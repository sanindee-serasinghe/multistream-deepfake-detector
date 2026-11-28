"""Train EfficientNet-B0 baseline on extracted face crops."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import (
    BATCH_SIZE,
    EPOCHS,
    IMG_SIZE,
    LR,
    MODELS_DIR,
    SEED,
    TRAIN_DIR,
    VAL_DIR,
    set_seed,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_PATH = MODELS_DIR / "baseline_best.pt"


class FaceCropsDataset(Dataset):
    """Dataset for folder structure: {split}/{real|fake}/faces/*.jpg."""

    def __init__(self, split_dir: str, transform: transforms.Compose) -> None:
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        mapping = [("real", 0), ("fake", 1)]
        for class_name, label in mapping:
            class_dir = Path(split_dir) / class_name / "faces"
            if not class_dir.exists():
                continue
            image_paths = sorted(
                [
                    p
                    for p in class_dir.rglob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
            self.samples.extend([(p, label) for p in image_paths])

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under: {split_dir}")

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

    train_ds = FaceCropsDataset(TRAIN_DIR, train_tfms)
    val_ds = FaceCropsDataset(VAL_DIR, val_tfms)

    num_workers = 2
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def build_model(device: torch.device) -> torch.nn.Module:
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1)
    model.to(device)
    return model


def train_one_epoch(
    model: torch.nn.Module,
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

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(
    model: torch.nn.Module,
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

    val_loss = running_loss / len(loader.dataset)
    val_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    val_f1 = f1_score(all_labels, all_preds, zero_division=0)
    return val_loss, val_acc, float(val_f1)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = build_loaders()
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    model = build_model(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} | "
            f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f} val_f1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_f1": best_f1,
                    "epoch": epoch,
                    "backbone": "efficientnet_b0",
                },
                MODEL_PATH,
            )
            print(f"Saved best checkpoint to {MODEL_PATH} (val_f1={best_f1:.4f})")

    print(f"Training complete. Best val_f1={best_f1:.4f}")


if __name__ == "__main__":
    main()
