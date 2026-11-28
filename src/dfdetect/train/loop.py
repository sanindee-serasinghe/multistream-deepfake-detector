"""One train and validate loop for the spatial, temporal, and ring streams.

Loss is ``BCEWithLogitsLoss``. The optimiser is AdamW at ``cfg.lr``
(1e-4 in the evaluated run). A checkpoint is written when validation F1
is strictly greater than the best so far, starting from -1, which is the
rule in all three legacy trainers. Temporal and ring also write the
training-curve figure those scripts wrote. Spatial did not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from dfdetect.config import Config, select_device, set_seed
from dfdetect.data.dataset import ImageFolderDataset
from dfdetect.data.transforms import eval_transforms, train_transforms
from dfdetect.models.factory import build_model
from dfdetect.streams import Stream, get_stream


def train_stream(cfg: Config, stream: str) -> Path:
    """Train one stream and return the best-checkpoint path."""
    spec = get_stream(stream)
    if spec.name != stream:
        raise ValueError(
            f"Train {stream!r} by its model name. Expected spatial, temporal, or ring."
        )
    set_seed(cfg.seed)
    device = select_device()
    print(f"Device: {device}")

    train_loader, val_loader = _loaders(cfg, spec)
    print(f"Train samples ({spec.name}): {len(train_loader.dataset)}")
    print(f"Val samples ({spec.name}): {len(val_loader.dataset)}")

    model = build_model(spec, pretrained=cfg.pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    ckpt_path = cfg.checkpoint_path(spec)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = _validate(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | "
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
                    spec.arch_field: spec.arch_value,
                },
                ckpt_path,
            )
            print(f"Saved best checkpoint to {ckpt_path} (val_f1={best_f1:.4f})")

    if spec.loss_title is not None and spec.acc_title is not None:
        curves = cfg.output_dir(spec.output_dirname) / "train_curves.png"
        _save_curves(train_losses, val_losses, train_accs, val_accs, curves, spec)
        print(f"Saved training curves: {curves}")
    print(f"Training complete. Best val_f1={best_f1:.4f}")
    return ckpt_path


def _loaders(cfg: Config, spec: Stream) -> tuple[DataLoader, DataLoader]:
    train_dir = _require_split(cfg, spec, "train")
    val_dir = _require_split(cfg, spec, "val")
    train_ds = ImageFolderDataset(
        train_dir,
        train_transforms(cfg.img_size),
        spec,
        for_training=True,
        empty_message=_empty(spec, train_dir, "train"),
    )
    val_ds = ImageFolderDataset(
        val_dir,
        eval_transforms(cfg.img_size, cfg.resize_size),
        spec,
        for_training=False,
        empty_message=_empty(spec, val_dir, "val"),
    )
    loader_kwargs = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def _train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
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
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    return epoch_loss, epoch_acc


@torch.no_grad()
def _validate(model, loader, criterion, device) -> tuple[float, float, float]:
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
    val_f1 = float(f1_score(all_labels, all_preds, zero_division=0))
    return val_loss, val_acc, val_f1


def _save_curves(train_losses, val_losses, train_accs, val_accs, path: Path, spec: Stream) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(train_losses) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_losses, label="train_loss")
    axes[0].plot(epochs, val_losses, label="val_loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(spec.loss_title)
    axes[0].legend()
    axes[1].plot(epochs, train_accs, label="train_acc")
    axes[1].plot(epochs, val_accs, label="val_acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(spec.acc_title)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _require_split(cfg: Config, spec: Stream, split: str) -> Path:
    path = cfg.split_dir(spec, split)
    if not path.is_dir():
        raise FileNotFoundError(
            f"{spec.name} {split} folder not found: {path}. "
            f"Run `dfdetect extract {spec.extract}` first, or set the data path "
            "with --data-root, --temporal-dir, --bg-dir, or the DFD_* variables."
        )
    return path


def _empty(spec: Stream, path: Path, split: str) -> str:
    return (
        f"No {spec.name} images found under {path}. "
        f"Expected {split}/real/{spec.subdir} and {split}/fake/{spec.subdir}. "
        f"Run `dfdetect extract {spec.extract}` first."
    )
