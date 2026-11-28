"""Triple late fusion at video level: spatial + temporal(JSON) + bg-ring."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import timm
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
    OUT_BG_DIR,
    OUT_DATA_DIR,
    OUT_TEMPORAL_DIR,
    SEED,
    output_dir,
    set_seed,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BASELINE_CKPT = MODELS_DIR / "baseline_best.pt"
BG_RING_CKPT = MODELS_DIR / "bg_ring_best.pt"
TEMPORAL_JSON = output_dir("outputs_temporal_video_level") / "per_video_scores.json"
OUTPUTS_DIR = output_dir("outputs_fusion_triple_video_temporal")

GRID_STEP = 0.1


@dataclass
class VideoScore:
    prob: float
    label: int


class ImageVideoDataset(Dataset):
    """Load per-image samples and normalized video IDs."""

    def __init__(self, split_root: Path, image_subdir: str, transform: transforms.Compose) -> None:
        self.transform = transform
        self.samples: List[Tuple[Path, int, str]] = []

        for class_name, label in [("real", 0), ("fake", 1)]:
            class_dir = split_root / class_name / image_subdir
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.rglob("*.jpg")):
                video_id = normalize_video_id(img_path.stem)
                self.samples.append((img_path, label, video_id))

        if len(self.samples) == 0:
            raise RuntimeError(f"No JPG images found in {split_root} under '{image_subdir}'")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path, label, video_id = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, torch.tensor(float(label), dtype=torch.float32), video_id


def normalize_video_id(stem: str) -> str:
    """Normalize ID by stripping terminal frame suffix."""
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


def build_loader(split_root: Path, image_subdir: str, batch_size: int = 32) -> DataLoader:
    dataset = ImageVideoDataset(split_root, image_subdir, build_transforms())
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def _build_resnet18_1logit() -> nn.Module:
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def _extract_state_dict(checkpoint: object) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise RuntimeError("Checkpoint does not contain a valid state_dict.")
    # Handle DataParallel-style prefixes if present.
    if any(str(k).startswith("module.") for k in state_dict.keys()):
        state_dict = {str(k).replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def _state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> set[str]:
    return {str(k) for k in state_dict.keys()}


def load_binary_cnn_checkpoint(ckpt_path: str, device: str) -> torch.nn.Module:
    checkpoint = load_checkpoint(ckpt_path, device)
    state_dict = _extract_state_dict(checkpoint)
    keys = _state_dict_keys(state_dict)

    is_resnet = ("conv1.weight" in keys) or any("layer1." in k for k in keys)
    is_efficientnet = ("conv_stem.weight" in keys) and any("blocks." in k for k in keys) and any(
        "classifier." in k for k in keys
    )

    if is_resnet:
        model = _build_resnet18_1logit()
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        print(f"Loaded checkpoint as: torchvision resnet18 | {ckpt_path}")
        return model

    if is_efficientnet:
        effnet_candidates = ["efficientnet_b0", "tf_efficientnet_b0", "efficientnetv2_s"]
        for name in effnet_candidates:
            model = timm.create_model(name, pretrained=False, num_classes=1, in_chans=3)
            try:
                model.load_state_dict(state_dict, strict=True)
                model.to(device)
                model.eval()
                print(f"Loaded checkpoint as: timm {name} | {ckpt_path}")
                return model
            except RuntimeError:
                continue
        raise RuntimeError(
            "Detected EfficientNet-style checkpoint but no candidate architecture matched with strict=True."
        )

    raise RuntimeError("Unable to detect checkpoint architecture from state_dict keys.")


@torch.no_grad()
def infer_video_scores(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, VideoScore]:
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

    return {
        vid: VideoScore(prob=float(np.mean(prob_list)), label=labels_by_video[vid])
        for vid, prob_list in probs_by_video.items()
    }


def load_temporal_video_probs(path: Path) -> Dict[str, Dict[str, VideoScore]]:
    """
    Load temporal per-video scores.
    Expected keys:
      {
        "val": [{"video_id": ..., "label": ..., "temporal_prob": ...}, ...],
        "test": [...]
      }
    """
    if not path.exists():
        raise FileNotFoundError(f"Temporal per-video JSON not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    out: Dict[str, Dict[str, VideoScore]] = {"val": {}, "test": {}}
    for split in ("val", "test"):
        entries = payload.get(split, [])
        split_map: Dict[str, VideoScore] = {}
        for row in entries:
            vid = normalize_video_id(str(row["video_id"]))
            split_map[vid] = VideoScore(prob=float(row["temporal_prob"]), label=int(row["label"]))
        out[split] = split_map
    return out


def fuse_three(
    spatial: Dict[str, VideoScore],
    temporal: Dict[str, VideoScore],
    bg: Dict[str, VideoScore],
    w_spatial: float,
    w_temporal: float,
    w_bg: float,
) -> tuple[np.ndarray, np.ndarray, List[str]]:
    common_ids = sorted(set(spatial.keys()) & set(temporal.keys()) & set(bg.keys()))
    if len(common_ids) == 0:
        raise RuntimeError("No overlapping video IDs across all three streams.")

    labels: List[int] = []
    probs: List[float] = []
    used_ids: List[str] = []
    for vid in common_ids:
        s = spatial[vid]
        t = temporal[vid]
        b = bg[vid]
        if not (s.label == t.label == b.label):
            continue
        p = w_spatial * s.prob + w_temporal * t.prob + w_bg * b.prob
        labels.append(s.label)
        probs.append(float(p))
        used_ids.append(vid)

    return np.array(labels), np.array(probs), used_ids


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
        title="Triple Fusion (Video+Temporal) Confusion Matrix",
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
    ax.set_title("Triple Fusion (Video+Temporal) ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return float(roc_auc)


def weight_grid(step: float = 0.1) -> List[Tuple[float, float, float]]:
    ticks = np.arange(0.0, 1.0 + step / 2, step)
    combos: List[Tuple[float, float, float]] = []
    for w1, w2 in product(ticks, repeat=2):
        w3 = round(1.0 - w1 - w2, 4)
        if w3 < -1e-9:
            continue
        w3 = max(0.0, w3)
        combos.append((round(float(w1), 2), round(float(w2), 2), round(float(w3), 2)))
    return combos


def tune_weights(
    spatial_val: Dict[str, VideoScore],
    temporal_val: Dict[str, VideoScore],
    bg_val: Dict[str, VideoScore],
) -> tuple[Tuple[float, float, float], dict]:
    best_weights = (1.0, 0.0, 0.0)
    best_f1 = -1.0
    best_metrics: dict | None = None

    for w_sp, w_tm, w_bg in weight_grid(GRID_STEP):
        labels, probs, _ = fuse_three(spatial_val, temporal_val, bg_val, w_sp, w_tm, w_bg)
        if len(labels) == 0:
            continue
        metrics = compute_metrics(labels, probs)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_weights = (w_sp, w_tm, w_bg)
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError("Weight tuning failed: no valid val fusion set.")
    return best_weights, best_metrics


def main() -> None:
    set_seed(SEED)
    for ckpt in (BASELINE_CKPT, BG_RING_CKPT):
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Using temporal per-video JSON from: {TEMPORAL_JSON}")
    print(f"Temporal dataset root (from config): {OUT_TEMPORAL_DIR}")

    spatial_val_loader = build_loader(Path(OUT_DATA_DIR) / "val", "faces")
    spatial_test_loader = build_loader(Path(OUT_DATA_DIR) / "test", "faces")
    bg_val_loader = build_loader(Path(OUT_BG_DIR) / "val", "rings")
    bg_test_loader = build_loader(Path(OUT_BG_DIR) / "test", "rings")

    print(
        "Loaded image samples | "
        f"spatial_val={len(spatial_val_loader.dataset)} "
        f"spatial_test={len(spatial_test_loader.dataset)} "
        f"bg_val={len(bg_val_loader.dataset)} "
        f"bg_test={len(bg_test_loader.dataset)}"
    )

    spatial_model = load_binary_cnn_checkpoint(str(BASELINE_CKPT), str(device))
    bg_model = load_binary_cnn_checkpoint(str(BG_RING_CKPT), str(device))

    spatial_val = infer_video_scores(spatial_model, spatial_val_loader, device)
    spatial_test = infer_video_scores(spatial_model, spatial_test_loader, device)
    bg_val = infer_video_scores(bg_model, bg_val_loader, device)
    bg_test = infer_video_scores(bg_model, bg_test_loader, device)

    temporal = load_temporal_video_probs(TEMPORAL_JSON)
    temporal_val = temporal["val"]
    temporal_test = temporal["test"]

    print(
        "Unique video IDs | "
        f"spatial(val/test)={len(spatial_val)}/{len(spatial_test)} "
        f"temporal(val/test)={len(temporal_val)}/{len(temporal_test)} "
        f"bg(val/test)={len(bg_val)}/{len(bg_test)}"
    )
    print(
        "3-way overlap | "
        f"val={len(set(spatial_val) & set(temporal_val) & set(bg_val))} "
        f"test={len(set(spatial_test) & set(temporal_test) & set(bg_test))}"
    )

    best_weights, val_metrics = tune_weights(spatial_val, temporal_val, bg_val)
    w_sp, w_tm, w_bg = best_weights

    test_labels, test_probs, used_test_ids = fuse_three(spatial_test, temporal_test, bg_test, w_sp, w_tm, w_bg)
    test_metrics = compute_metrics(test_labels, test_probs)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    roc_path = OUTPUTS_DIR / "roc_curve.png"
    metrics_path = OUTPUTS_DIR / "metrics.json"

    cm = np.array(test_metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix(cm, cm_path)
    roc_auc_plot = save_roc_curve(test_labels, test_probs, roc_path)
    test_metrics["roc_auc_plot"] = float(roc_auc_plot)

    payload = {
        "best_weights": {
            "spatial": w_sp,
            "temporal": w_tm,
            "bg_ring": w_bg,
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "num_videos_fused_test": int(len(used_test_ids)),
        "sources": {
            "spatial_checkpoint": str(BASELINE_CKPT),
            "bg_checkpoint": str(BG_RING_CKPT),
            "temporal_json": str(TEMPORAL_JSON),
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== Triple Late Fusion (Video Temporal + Spatial + BG) ===")
    print(f"Best weights (val F1): spatial={w_sp:.2f}, temporal={w_tm:.2f}, bg_ring={w_bg:.2f}")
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
    print(f"Saved: {cm_path}")
    print(f"Saved: {roc_path}")
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
