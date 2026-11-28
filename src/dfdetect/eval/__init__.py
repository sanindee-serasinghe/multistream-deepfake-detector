"""Frame-level metrics, plots, video-level scores, and triple fusion."""

from dfdetect.eval.aggregate import VideoScore, infer_video_scores
from dfdetect.eval.fusion import fuse_three, tune_weights, weight_grid
from dfdetect.eval.metrics import compute_metrics, wilson_interval

__all__ = [
    "VideoScore",
    "compute_metrics",
    "fuse_three",
    "infer_video_scores",
    "tune_weights",
    "weight_grid",
    "wilson_interval",
]
