"""Configuration for DFD baseline (face-crop pipeline)."""

from __future__ import annotations

import random

import numpy as np
import torch

# Dataset/video source paths
REAL_DIR = "/content/drive/MyDrive/datasets/DFD_unzipped/DFD_original_sequences"
FAKE_DIR = "/content/drive/MyDrive/datasets/DFD_unzipped/DFD_manipulated_sequences/DFD_manipulated_sequences"

# Processed face-crop dataset root
OUT_DATA_DIR = "/content/deepfake_fyp/data"
OUT_TEMPORAL_DIR = "/content/drive/MyDrive/deepfake_fyp/data_temporal"
OUT_BG_DIR = "/content/drive/MyDrive/deepfake_fyp/data_bg_ring"

# Preprocessing parameters
FPS_SAMPLE = 1
IMG_SIZE = 224

# Split policy (by video)
SPLIT_RATIO = (0.70, 0.15, 0.15)
SEED = 42
MAX_VIDEOS_PER_CLASS = 200

# Training parameters
EPOCHS = 10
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
