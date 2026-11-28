"""Triple late fusion, video-level, as in ``legacy/src/eval_fusion_triple.py``.

Each stream contributes the mean of its frame probabilities. Weights are a
0.1 grid on the validation set, chosen by F1, with ties kept at the first
winner (the search starts at spatial=1, temporal=0, ring=0). The same
weights score the test set.

Not implemented as commands, and documented as superseded:

* ``eval_fusion_late.py``, two-stream spatial + temporal fusion.
* ``eval_fusion_triple_video_temporal.py``, which reads temporal scores from
  the logistic head in ``eval_temporal_video_level.py`` instead of the mean
  frame probability. The legacy notes call that script the final Colab
  evaluation. The reported 58/60 video-level result is from that Colab run.
  ``docs/results.md`` records it. This package does not recompute it.
"""

from __future__ import annotations

import json
from itertools import product

import numpy as np
import torch
from torch.utils.data import DataLoader

from dfdetect.config import Config, select_device, set_seed
from dfdetect.data.dataset import ImageFolderDataset
from dfdetect.data.transforms import eval_transforms
from dfdetect.eval.aggregate import VideoScore, infer_video_scores
from dfdetect.eval.metrics import compute_metrics
from dfdetect.eval.plots import save_confusion_matrix, save_roc_curve
from dfdetect.models.checkpoint import load_weights
from dfdetect.models.factory import build_model
from dfdetect.streams import STREAMS, Stream

GRID_STEP = 0.1
FUSION_DIRNAME = "outputs_fusion_triple"


def weight_grid(step: float = GRID_STEP) -> list[tuple[float, float, float]]:
    """``(spatial, temporal, ring)`` weights that sum to 1, on ``step`` ticks."""
    ticks = np.arange(0.0, 1.0 + step / 2, step)
    combos: list[tuple[float, float, float]] = []
    for weight_spatial, weight_temporal in product(ticks, repeat=2):
        weight_ring = round(1.0 - weight_spatial - weight_temporal, 4)
        if weight_ring < -1e-9:
            continue
        weight_ring = max(weight_ring, 0.0)
        combos.append(
            (round(weight_spatial, 2), round(weight_temporal, 2), round(weight_ring, 2))
        )
    return combos


def fuse_three(
    spatial: dict[str, VideoScore],
    temporal: dict[str, VideoScore],
    ring: dict[str, VideoScore],
    weight_spatial: float,
    weight_temporal: float,
    weight_ring: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Weighted sum of video probabilities on the intersection of the three ids.

    A video whose three labels disagree is skipped, matching the legacy
    function. Ids are visited in sorted order.
    """
    common = sorted(set(spatial) & set(temporal) & set(ring))
    if len(common) == 0:
        raise RuntimeError("No overlapping video IDs across all three streams.")
    labels: list[int] = []
    fused: list[float] = []
    used_ids: list[str] = []
    for video_id in common:
        spatial_score = spatial[video_id]
        temporal_score = temporal[video_id]
        ring_score = ring[video_id]
        if not (spatial_score.label == temporal_score.label == ring_score.label):
            continue
        fused_prob = (
            weight_spatial * spatial_score.prob
            + weight_temporal * temporal_score.prob
            + weight_ring * ring_score.prob
        )
        labels.append(spatial_score.label)
        fused.append(float(fused_prob))
        used_ids.append(video_id)
    return np.array(labels), np.array(fused), used_ids


def tune_weights(
    spatial_val: dict[str, VideoScore],
    temporal_val: dict[str, VideoScore],
    ring_val: dict[str, VideoScore],
) -> tuple[tuple[float, float, float], dict]:
    """Pick the validation-F1 weights. The first tied F1 wins."""
    best_weights = (1.0, 0.0, 0.0)
    best_f1 = -1.0
    best_metrics: dict | None = None
    for weights in weight_grid(GRID_STEP):
        labels, probs, _ = fuse_three(spatial_val, temporal_val, ring_val, *weights)
        if len(labels) == 0:
            continue
        metrics = compute_metrics(labels, probs)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_weights = weights
            best_metrics = metrics
    if best_metrics is None:
        raise RuntimeError("Weight tuning failed — no valid fusion combinations found.")
    return best_weights, best_metrics


def fuse(cfg: Config) -> dict:
    """Score val and test, tune weights on val, and write the fusion report."""
    set_seed(cfg.seed)
    _require_fusion_inputs(cfg)
    device = select_device()
    print(f"Device: {device}")

    scores: dict[str, dict[str, dict[str, VideoScore]]] = {}
    for name in ("spatial", "temporal", "ring"):
        spec = STREAMS[name]
        model = build_model(spec, pretrained=False).to(device)
        load_weights(model, cfg.checkpoint_path(spec), device)
        scores[name] = {}
        for split in ("val", "test"):
            loader = _loader(cfg, spec, split)
            scores[name][split] = infer_video_scores(model, loader, device)
            print(f"{name} {split} videos: {len(scores[name][split])}")

    best_weights, val_metrics = tune_weights(
        scores["spatial"]["val"],
        scores["temporal"]["val"],
        scores["ring"]["val"],
    )
    weight_spatial, weight_temporal, weight_ring = best_weights
    test_labels, test_probs, _used = fuse_three(
        scores["spatial"]["test"],
        scores["temporal"]["test"],
        scores["ring"]["test"],
        weight_spatial,
        weight_temporal,
        weight_ring,
    )
    test_metrics = compute_metrics(test_labels, test_probs)

    out_dir = cfg.output_dir(FUSION_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = out_dir / "confusion_matrix.png"
    roc_path = out_dir / "roc_curve.png"
    metrics_path = out_dir / "metrics.json"
    cm = np.array(test_metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix(cm, cm_path, title="Triple Fusion Confusion Matrix")
    test_metrics["roc_auc_plot"] = float(
        save_roc_curve(test_labels, test_probs, roc_path, title="Triple Fusion ROC Curve")
    )
    payload = {
        "best_weights": {
            "spatial": weight_spatial,
            "temporal": weight_temporal,
            "bg_ring": weight_ring,
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "num_videos_fused_test": int(len(test_labels)),
        "checkpoints": {
            "baseline": str(cfg.checkpoint_path("spatial")),
            "temporal": str(cfg.checkpoint_path("temporal")),
            "bg_ring": str(cfg.checkpoint_path("ring")),
        },
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("=== Triple Late Fusion (Video-level) ===")
    print(
        "Best weights (val F1): "
        f"spatial={weight_spatial:.2f}  temporal={weight_temporal:.2f}  "
        f"bg_ring={weight_ring:.2f}"
    )
    print(f"Saved: {metrics_path}")
    return payload


def _loader(cfg: Config, spec: Stream, split: str) -> DataLoader:
    root = cfg.split_dir(spec, split)
    dataset = ImageFolderDataset(
        root,
        eval_transforms(cfg.img_size, cfg.resize_size),
        spec,
        for_training=False,
        with_video_id=True,
        extensions=None,
        empty_message=(
            f"No JPG images found in {root} under '{spec.subdir}'. "
            f"Run `dfdetect extract {spec.extract}` first."
        ),
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _require_fusion_inputs(cfg: Config) -> None:
    missing: list[str] = []
    for name in ("spatial", "temporal", "ring"):
        spec = STREAMS[name]
        ckpt = cfg.checkpoint_path(spec)
        if not ckpt.is_file():
            missing.append(
                f"checkpoint for {name} ({ckpt}). Train it with `dfdetect train {name}`."
            )
        for split in ("val", "test"):
            folder = cfg.split_dir(spec, split)
            if not folder.is_dir():
                missing.append(f"{name} {split} images ({folder})")
    if missing:
        raise FileNotFoundError(
            "Fusion needs all three streams. Missing:\n- " + "\n- ".join(missing)
        )
