"""Configuration for DFD baseline (face-crop pipeline)."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def _env_path(name: str, default: str) -> Path:
    """Path from the environment, or a relative default when unset or blank."""
    value = os.environ.get(name, "").strip()
    return Path(value or default).expanduser()


def _env_int(name: str, default: int) -> int:
    """Integer from the environment, or ``default`` when unset or blank."""
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    return int(value)


# Roots. Relative to the working directory unless the env var is absolute.
# See legacy/.env.example.
DATA_ROOT = _env_path("DFD_DATA_ROOT", "./data")
OUTPUT_ROOT = _env_path("DFD_OUTPUT_ROOT", "./outputs")
MODELS_DIR = _env_path("DFD_MODELS_DIR", "./models")


def output_dir(legacy_name: str) -> Path:
    """Directory for one script's metrics and plots.

    ``outputs`` is ``DFD_OUTPUT_ROOT`` (default ``./outputs``). Every other
    historical folder name (``outputs_temporal``, and so on) stays a relative
    path of that name when ``DFD_OUTPUT_ROOT`` is left at the default, so
    existing layouts keep working. Set ``DFD_OUTPUT_ROOT`` and those folders
    become subdirectories of it.
    """
    if legacy_name == "outputs":
        return OUTPUT_ROOT
    # normpath so "./outputs" and "outputs" match on Python 3.11 and 3.12.
    if os.path.normpath(OUTPUT_ROOT) == os.path.normpath("./outputs"):
        return Path(legacy_name)
    return OUTPUT_ROOT / legacy_name


# Dataset/video source paths. Kept outside DATA_ROOT so raw videos do not
# sit inside the processed train/val/test tree.
REAL_DIR = os.fspath(_env_path("DFD_REAL_DIR", "./raw/DFD_original_sequences"))
FAKE_DIR = os.fspath(
    _env_path(
        "DFD_FAKE_DIR",
        "./raw/DFD_manipulated_sequences/DFD_manipulated_sequences",
    )
)

# Processed image datasets. Face crops use DFD_DATA_ROOT.
OUT_DATA_DIR = os.fspath(DATA_ROOT)
OUT_TEMPORAL_DIR = os.fspath(_env_path("DFD_TEMPORAL_DIR", "./data_temporal"))
OUT_BG_DIR = os.fspath(_env_path("DFD_BG_DIR", "./data_bg_ring"))

# Preprocessing parameters
FPS_SAMPLE = 1
IMG_SIZE = 224

# Split policy (by video)
SPLIT_RATIO = (0.70, 0.15, 0.15)
SEED = 42
MAX_VIDEOS_PER_CLASS = 200

# Training parameters.
# 5 matches the run behind the reported results (the notebook patched this
# before training). Override with the DFD_EPOCHS environment variable.
EPOCHS = _env_int("DFD_EPOCHS", 5)
BATCH_SIZE = 32
LR = 1e-4
TEMPORAL_EPOCHS = 5
TEMPORAL_BATCH_SIZE = 32
TEMPORAL_LR = 1e-4
BG_EPOCHS = 5
BG_BATCH_SIZE = 32
BG_LR = 1e-4
BG_RING_SCALE = 1.6
BG_FACE_MASK_SCALE = 1.05
FORCE_REEXTRACT_BG = False

# Derived split directories
TRAIN_DIR = f"{OUT_DATA_DIR}/train"
VAL_DIR = f"{OUT_DATA_DIR}/val"
TEST_DIR = f"{OUT_DATA_DIR}/test"
TEMPORAL_TRAIN_DIR = f"{OUT_TEMPORAL_DIR}/train"
TEMPORAL_VAL_DIR = f"{OUT_TEMPORAL_DIR}/val"
TEMPORAL_TEST_DIR = f"{OUT_TEMPORAL_DIR}/test"
BG_TRAIN_DIR = f"{OUT_BG_DIR}/train"
BG_VAL_DIR = f"{OUT_BG_DIR}/val"
BG_TEST_DIR = f"{OUT_BG_DIR}/test"


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
