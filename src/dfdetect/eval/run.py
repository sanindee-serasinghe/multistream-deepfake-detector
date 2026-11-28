"""Frame-level evaluation of one stream, matching the legacy eval scripts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dfdetect.config import Config, select_device, set_seed
from dfdetect.data.dataset import ImageFolderDataset
from dfdetect.data.transforms import eval_transforms
from dfdetect.eval.aggregate import infer_frame_scores
from dfdetect.eval.metrics import compute_metrics
from dfdetect.eval.plots import save_confusion_matrix, save_roc_curve
from dfdetect.models.checkpoint import load_weights
from dfdetect.models.factory import build_model
from dfdetect.streams import Stream, get_stream


def evaluate_stream(cfg: Config, stream: str) -> dict:
    """Load the best checkpoint, score the test split, and write metrics."""
    spec = get_stream(stream)
    if spec.name != stream:
        raise ValueError(
            f"Evaluate {stream!r} by its model name. Expected spatial, temporal, or ring."
        )
    set_seed(cfg.seed)
    ckpt = cfg.checkpoint_path(spec)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}. Train this stream with `dfdetect train {spec.name}`."
        )
    test_dir = cfg.split_dir(spec, "test")
    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"{spec.name} test folder not found: {test_dir}. "
            f"Run `dfdetect extract {spec.extract}` first."
        )

    device = select_device()
    dataset = ImageFolderDataset(
        test_dir,
        eval_transforms(cfg.img_size, cfg.resize_size),
        spec,
        for_training=False,
        empty_message=(
            f"No {spec.name} test images found under {test_dir}. "
            f"Expected test/real/{spec.subdir} and test/fake/{spec.subdir}."
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    model = build_model(spec, pretrained=False).to(device)
    load_weights(model, ckpt, device)
    labels, probs = infer_frame_scores(model, loader, device)
    scored = compute_metrics(labels, probs, count_key="num_samples", cm_labels=None)

    out_dir = cfg.output_dir(spec.output_dirname)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = out_dir / "confusion_matrix.png"
    roc_path = out_dir / "roc_curve.png"
    metrics_path = out_dir / "metrics.json"
    cm = np.array(scored["confusion_matrix"])
    save_confusion_matrix(cm, cm_path, title=spec.cm_title)
    roc_auc_plot = save_roc_curve(labels, probs, roc_path, title=spec.roc_title)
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
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"=== {spec.name} test metrics ===")
    print(f"Samples   : {len(labels)}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1        : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"Saved: {metrics_path}")
    return metrics


def metrics_path(cfg: Config, spec: Stream) -> Path:
    return cfg.output_dir(spec.output_dirname) / "metrics.json"
