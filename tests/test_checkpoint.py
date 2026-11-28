"""Safe loading of the dict checkpoints written by the train scripts."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from checkpoint import load_checkpoint


class _Bomb:
    """Pickle payload whose reduce hook would run a shell command on load."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (os.system, (f"touch {self.marker}",))


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_round_trip_matches_train_format(tmp_path: Path) -> None:
    # Same keys as train_baseline.py. train_temporal.py and train_bg_ring.py
    # use "arch" instead of "backbone"; that value is also a plain string.
    model = _Tiny()
    saved = {
        "model_state_dict": model.state_dict(),
        "best_val_f1": 0.75,
        "epoch": 2,
        "backbone": "efficientnet_b0",
    }
    path = tmp_path / "tiny_best.pt"
    torch.save(saved, path)

    loaded = load_checkpoint(path, "cpu")

    assert loaded["best_val_f1"] == saved["best_val_f1"]
    assert loaded["epoch"] == saved["epoch"]
    assert loaded["backbone"] == saved["backbone"]
    assert set(loaded["model_state_dict"]) == set(saved["model_state_dict"])
    for key, tensor in saved["model_state_dict"].items():
        loaded_tensor = loaded["model_state_dict"][key]
        assert loaded_tensor.device.type == "cpu"
        assert torch.equal(loaded_tensor, tensor)

    fresh = _Tiny()
    fresh.load_state_dict(loaded["model_state_dict"], strict=True)


def test_rejects_arbitrary_object(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    path = tmp_path / "evil.pt"
    torch.save({"payload": _Bomb(str(marker))}, path)

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        load_checkpoint(path, torch.device("cpu"))

    assert not marker.exists()
