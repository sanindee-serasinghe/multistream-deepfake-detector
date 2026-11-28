"""Video-level evaluation for temporal model using aggregated frame probabilities."""

from __future__ import annotations

import json
import re
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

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
    OUT_TEMPORAL_DIR,
    SEED,
    TEMPORAL_BATCH_SIZE,
    output_dir,
    set_seed,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TEMPORAL_CKPT = MODELS_DIR / "temporal_best.pt"
OUTPUTS_DIR = output_dir("outputs_temporal_video_level")


@dataclass
class VideoFeatures:
    video_id: str
    mean_prob: float
    std_prob: float
    max_prob: float
    label: int


@dataclass
class VideoScoreRow:
    split: str
    video_id: str
    label: int
    mean_prob: float
    std_prob: float
    max_prob: float
    temporal_prob: float


class TemporalDiffDataset(Dataset):
    """Loads temporal JPGs from {split}/{real|fake}/diffs and keeps video IDs."""

    def __init__(self, split_root: Path, transform: transforms.Compose) -> None:
        self.transform = transform
        self.samples: List[Tuple[Path, int, str]] = []

        for class_name, label in [("real", 0), ("fake", 1)]:
            class_dir = split_root / class_name / "diffs"
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.rglob("*.jpg")):
                video_id = normalize_video_id(img_path.stem)
                self.samples.append((img_path, label, video_id))

        if len(self.samples) == 0:
            raise RuntimeError(f"No temporal JPG files found under {split_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path, label, video_id = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, torch.tensor(float(label), dtype=torch.float32), video_id


class VideoLevelClassifier(nn.Module):
    """Tiny logistic classifier for 3-D video-level features."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(1)


def normalize_video_id(stem: str) -> str:
    """Remove trailing frame suffix: _f000123 or _000123."""
    out = re.sub(r"_f\d+$", "", stem)
    out = re.sub(r"_\d+$", "", out)
    return out


def build_transforms() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_loader(split_name: str) -> DataLoader:
    split_root = Path(OUT_TEMPORAL_DIR) / split_name
    dataset = TemporalDiffDataset(split_root, build_transforms())
    return DataLoader(
        dataset,
        batch_size=TEMPORAL_BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def build_temporal_backbone(device: torch.device) -> nn.Module:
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
def infer_frame_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[Dict[str, List[float]], Dict[str, int]]:
    probs_by_video: Dict[str, List[float]] = {}
    labels_by_video: Dict[str, int] = {}

    for images, labels, video_ids in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()
        labels_np = labels.long().cpu().numpy()

        for p, y, vid in zip(probs, labels_np, video_ids):
            probs_by_video.setdefault(vid, []).append(float(p))
            if vid not in labels_by_video:
                labels_by_video[vid] = int(y)
            elif labels_by_video[vid] != int(y):
                raise RuntimeError(f"Inconsistent labels for video_id={vid}")

    return probs_by_video, labels_by_video


def build_video_feature_rows(
    probs_by_video: Dict[str, List[float]],
    labels_by_video: Dict[str, int],
) -> List[VideoFeatures]:
    rows: List[VideoFeatures] = []
    for vid in sorted(probs_by_video.keys()):
        probs = np.array(probs_by_video[vid], dtype=np.float32)
        rows.append(
            VideoFeatures(
                video_id=vid,
                mean_prob=float(np.mean(probs)),
                std_prob=float(np.std(probs)),
                max_prob=float(np.max(probs)),
                label=labels_by_video[vid],
            )
        )
    return rows


def rows_to_tensors(rows: List[VideoFeatures], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.array([[r.mean_prob, r.std_prob, r.max_prob] for r in rows], dtype=np.float32)
    y = np.array([r.label for r in rows], dtype=np.float32)
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


def build_video_score_rows(
    split_name: str,
    rows: List[VideoFeatures],
    probs: np.ndarray,
) -> List[VideoScoreRow]:
    out: List[VideoScoreRow] = []
    for feature_row, temporal_prob in zip(rows, probs.tolist()):
        out.append(
            VideoScoreRow(
                split=split_name,
                video_id=feature_row.video_id,
                label=feature_row.label,
                mean_prob=feature_row.mean_prob,
                std_prob=feature_row.std_prob,
                max_prob=feature_row.max_prob,
                temporal_prob=float(temporal_prob),
            )
        )
    return out


def save_per_video_outputs(
    val_rows: List[VideoScoreRow],
    test_rows: List[VideoScoreRow],
    csv_path: Path,
    json_path: Path,
) -> None:
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "video_id",
                "label",
                "mean_prob",
                "std_prob",
                "max_prob",
                "temporal_prob",
            ],
        )
        writer.writeheader()
        for row in val_rows + test_rows:
            writer.writerow(
                {
                    "split": row.split,
                    "video_id": row.video_id,
                    "label": row.label,
                    "mean_prob": row.mean_prob,
                    "std_prob": row.std_prob,
                    "max_prob": row.max_prob,
                    "temporal_prob": row.temporal_prob,
                }
            )

    payload = {
        "val": [
            {"video_id": r.video_id, "label": r.label, "temporal_prob": r.temporal_prob}
            for r in val_rows
        ],
        "test": [
            {"video_id": r.video_id, "label": r.label, "temporal_prob": r.temporal_prob}
            for r in test_rows
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def train_video_level_classifier(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 50,
) -> VideoLevelClassifier:
    clf = VideoLevelClassifier().to(x_train.device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(clf.parameters(), lr=1e-2)

    clf.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = clf(x_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
    return clf


@torch.no_grad()
def predict_video_probs(clf: VideoLevelClassifier, x: torch.Tensor) -> np.ndarray:
    clf.eval()
    logits = clf(x)
    return torch.sigmoid(logits).cpu().numpy()


def compute_metrics(labels: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0,
        "confusion_matrix": cm.tolist(),
        "num_videos": int(len(labels)),
    }


def save_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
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
        title="Temporal Video-level Confusion Matrix",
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
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_roc_curve(labels: np.ndarray, probs: np.ndarray, out_path: Path) -> float:
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Temporal Video-level ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return float(roc_auc)


def main() -> None:
    set_seed(SEED)
    if not TEMPORAL_CKPT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {TEMPORAL_CKPT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    val_loader = build_loader("val")
    test_loader = build_loader("test")
    print(f"Loaded diff images | val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

    temporal_model = build_temporal_backbone(device)

    val_probs_by_video, val_labels_by_video = infer_frame_probs(temporal_model, val_loader, device)
    test_probs_by_video, test_labels_by_video = infer_frame_probs(temporal_model, test_loader, device)

    val_rows = build_video_feature_rows(val_probs_by_video, val_labels_by_video)
    test_rows = build_video_feature_rows(test_probs_by_video, test_labels_by_video)

    print(f"Number of videos | val={len(val_rows)} test={len(test_rows)}")
    print("Example feature rows:")
    for row in val_rows[:3]:
        print(
            f"  video_id={row.video_id}, mean_prob={row.mean_prob:.4f}, "
            f"std_prob={row.std_prob:.4f}, max_prob={row.max_prob:.4f}, label={row.label}"
        )

    x_val, y_val = rows_to_tensors(val_rows, device)
    x_test, y_test = rows_to_tensors(test_rows, device)

    clf = train_video_level_classifier(x_val, y_val, epochs=50)
    val_probs = predict_video_probs(clf, x_val)
    test_probs = predict_video_probs(clf, x_test)
    test_labels = y_test.cpu().numpy().astype(int)

    metrics = compute_metrics(test_labels, test_probs)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    roc_path = OUTPUTS_DIR / "roc_curve.png"
    metrics_path = OUTPUTS_DIR / "metrics.json"
    per_video_csv_path = OUTPUTS_DIR / "per_video_scores.csv"
    per_video_json_path = OUTPUTS_DIR / "per_video_scores.json"

    cm = np.array(metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix(cm, cm_path)
    roc_auc_plot = save_roc_curve(test_labels, test_probs, roc_path)
    metrics["roc_auc_plot"] = float(roc_auc_plot)

    val_score_rows = build_video_score_rows("val", val_rows, val_probs)
    test_score_rows = build_video_score_rows("test", test_rows, test_probs)
    save_per_video_outputs(
        val_rows=val_score_rows,
        test_rows=test_score_rows,
        csv_path=per_video_csv_path,
        json_path=per_video_json_path,
    )

    payload = {
        "num_videos_val": len(val_rows),
        "num_videos_test": len(test_rows),
        "example_rows": [
            {
                "video_id": r.video_id,
                "mean_prob": r.mean_prob,
                "std_prob": r.std_prob,
                "max_prob": r.max_prob,
                "label": r.label,
            }
            for r in val_rows[:5]
        ],
        "metrics": metrics,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== Temporal Video-level Metrics ===")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1        : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {roc_path}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {per_video_csv_path}")
    print(f"Saved: {per_video_json_path}")


if __name__ == "__main__":
    main()
