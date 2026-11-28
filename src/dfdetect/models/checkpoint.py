"""Load training checkpoints without executing untrusted pickle code.

The train loop stores ``model_state_dict`` plus an int epoch, a float
validation F1, and a string architecture name. ``weights_only=True`` allows
that shape and rejects arbitrary objects. Weights are applied with
``strict=True``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def load_checkpoint(path: str | Path, device: str | torch.device) -> Any:
    """Load a checkpoint saved by the train loop onto ``device``."""
    return torch.load(Path(path), map_location=device, weights_only=True)


def state_dict_from_checkpoint(checkpoint: object) -> dict[str, torch.Tensor]:
    """Return the tensor dict, whether or not it is wrapped in metadata."""
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        kind = type(checkpoint).__name__
        raise RuntimeError(f"Checkpoint does not contain a state_dict (got {kind}).")
    return state_dict


def load_weights(model: nn.Module, path: str | Path, device: str | torch.device) -> nn.Module:
    """Load ``path`` into ``model`` with ``strict=True`` and set eval mode."""
    checkpoint = load_checkpoint(path, device)
    model.load_state_dict(state_dict_from_checkpoint(checkpoint), strict=True)
    model.to(device)
    model.eval()
    return model
