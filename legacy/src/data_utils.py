"""Shared loading, video ids, and the train/val/test split.

The extract and eval scripts import these helpers so frame names, video
grouping, and the split stay the same in every stream.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import IMG_SIZE, MAX_VIDEOS_PER_CLASS, SEED, SPLIT_RATIO

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
# Face-crop training accepts these. Several eval loaders use ``*.jpg`` only;
# pass ``extensions=None`` for that glob.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

_IMAGE_EXT = re.compile(r"\.(?:jpe?g|png)$", re.IGNORECASE)
# Face crops are ``<video>_f<digits>``. Temporal and background frames are
# ``<video>_<index>`` with ``index`` formatted as six digits (``:06d``).
_FRAME_SUFFIX_F = re.compile(r"_f\d+$")
_FRAME_SUFFIX_INDEX = re.compile(r"_\d{6}$")


def normalize_video_id(name: str) -> str:
    """Return the video id from a frame filename, stem, or bare id.

    Strips one image extension (``.jpg``, ``.jpeg``, or ``.png``), then one
    trailing frame suffix: ``_f`` plus digits, or ``_`` plus exactly six
    digits. A shorter ``_<digits>`` tail is part of the video name, so
    ``vid_2024_f000001`` stays ``vid_2024``. Applying this to an id that
    already has no frame suffix leaves it unchanged.
    """
    stem = _IMAGE_EXT.sub("", Path(name).name)
    stem = _FRAME_SUFFIX_F.sub("", stem)
    stem = _FRAME_SUFFIX_INDEX.sub("", stem)
    return stem


def select_device() -> torch.device:
    """CUDA when this process can see a GPU, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def list_videos(root_dir: str) -> list[Path]:
    """Sorted video files sitting directly in ``root_dir``."""
    root = Path(root_dir)
    if not root.exists():
        return []
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def split_videos(
    videos: list[Path],
    *,
    seed: int = SEED,
    max_videos: int | None = MAX_VIDEOS_PER_CLASS,
    split_ratio: tuple[float, float, float] = SPLIT_RATIO,
) -> dict[str, list[Path]]:
    """Shuffle one class of videos into train, val, and test.

    The extract scripts call this once for the real videos and once for the
    fake videos, with the same seed and ratio. That is the class-balance
    step: each class keeps its own 70/15/15 cut, and ``max_videos`` caps that
    class only. The cap is applied after the shuffle, matching the original
    scripts. The input list is not modified.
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


def train_transforms(image_size: int | None = None):
    """Random crop and flip used by every training loader."""
    from torchvision import transforms

    size = IMG_SIZE if image_size is None else image_size
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transforms(image_size: int | None = None):
    """Resize and centre crop used by every validation and test loader."""
    from torchvision import transforms

    size = IMG_SIZE if image_size is None else image_size
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ImageFolderDataset(Dataset):
    """Images laid out as ``{split}/{real|fake}/{subdir}/*``.

    ``extensions=None`` keeps the historical ``*.jpg`` glob (case-sensitive).
    Pass ``IMAGE_EXTENSIONS`` to also take ``.jpeg`` and ``.png``. Set
    ``with_video_id`` when the loader has to group frames by video.
    ``empty_message`` is raised unchanged so each script keeps its own text.
    """

    def __init__(
        self,
        split_dir: str | Path,
        transform,
        *,
        subdir: str,
        extensions: set[str] | None = None,
        empty_message: str,
        with_video_id: bool = False,
    ) -> None:
        self.transform = transform
        self.with_video_id = with_video_id
        self.samples: list[tuple] = []

        for class_name, label in [("real", 0), ("fake", 1)]:
            class_dir = Path(split_dir) / class_name / subdir
            if not class_dir.exists():
                continue
            if extensions is None:
                image_paths = sorted(class_dir.rglob("*.jpg"))
            else:
                image_paths = sorted(
                    p for p in class_dir.rglob("*") if p.suffix.lower() in extensions
                )
            for path in image_paths:
                if with_video_id:
                    video_id = normalize_video_id(path.name)
                    self.samples.append((path, label, video_id))
                else:
                    self.samples.append((path, label))

        if len(self.samples) == 0:
            raise RuntimeError(empty_message)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        sample = self.samples[idx]
        path, label = sample[0], sample[1]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        tensor_label = torch.tensor(float(label), dtype=torch.float32)
        if self.with_video_id:
            return image, tensor_label, sample[2]
        return image, tensor_label
