"""Load training checkpoints without executing untrusted pickle code."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def load_checkpoint(path: str | Path, device: str | torch.device) -> Any:
    """Load a checkpoint saved by the train scripts onto ``device``.

    Those scripts store a dict of ``model_state_dict`` plus plain metadata:
    an int epoch, a float validation score, and a string architecture name.
    ``weights_only=True`` allows that shape and rejects arbitrary objects,
    so a malicious weight file cannot run code when it is loaded.
    """
    return torch.load(Path(path), map_location=device, weights_only=True)
