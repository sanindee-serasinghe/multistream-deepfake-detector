"""Video listing and the per-class train/val/test split.

``split_videos`` matches ``legacy/src/data_utils.py``: one class at a time,
shuffle with NumPy's default generator, cap after the shuffle, then
``int(n * ratio)`` cuts. The same seed and the same ordered list produce
the same split. ``normalize_video_id`` matches that module too, so frames
group into the videos the eval scripts grouped.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

_IMAGE_EXT = re.compile(r"\.(?:jpe?g|png)$", re.IGNORECASE)
_FRAME_SUFFIX_F = re.compile(r"_f\d+$")
_FRAME_SUFFIX_INDEX = re.compile(r"_\d{6}$")


def normalize_video_id(name: str) -> str:
    """Video id from a frame filename, stem, or bare id.

    Strips one image extension (``.jpg``, ``.jpeg``, or ``.png``), then one
    trailing frame suffix: ``_f`` plus digits, or ``_`` plus exactly six
    digits. A shorter ``_<digits>`` tail is part of the video name.
    """
    stem = _IMAGE_EXT.sub("", Path(name).name)
    stem = _FRAME_SUFFIX_F.sub("", stem)
    stem = _FRAME_SUFFIX_INDEX.sub("", stem)
    return stem


def list_videos(root_dir: str | Path) -> list[Path]:
    """Sorted video files sitting directly in ``root_dir`` (not in subfolders)."""
    root = Path(root_dir)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def split_videos(
    videos: list[Path],
    *,
    seed: int = 42,
    max_videos: int | None = 200,
    split_ratio: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, list[Path]]:
    """Shuffle one class into train, val, and test.

    Called once for the real videos and once for the fake videos. The cap
    applies after the shuffle and only to the list it is given. The input
    list is not modified.
    """
    rng = np.random.default_rng(seed)
    shuffled = videos.copy()
    rng.shuffle(shuffled)

    if max_videos is not None:
        shuffled = shuffled[: int(max_videos)]

    train_ratio, val_ratio, _ = split_ratio
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val : n_train + n_val + n_test],
    }
